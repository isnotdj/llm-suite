"""HalluQA transport adapter. Official source and prompts remain unchanged."""
from eval_concurrency import (WORK_ERRORS, IncompleteJudgments, JudgeConfigurationError, JudgeError, JudgeFailure,
                              check_cancelled, records, scoring_records, write_records)
from model_http import ModelOriginError, validated_api_key
from run_journal import atomic_json
from compass_model import CompassModel, NativeRole, halluqa_protocol, public_model_name, specification
import sys
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback


def configuration_error_reason(exc, parameters):
    status = getattr(exc, 'status_code', None)
    if status in (401, 403, 404):
        return {401: 'authentication', 403: 'permission', 404: 'model_or_endpoint'}[status]

    # Compatible gateways may keep the structured error inside a body envelope.
    body = getattr(exc, 'body', None)
    if isinstance(body, dict):
        body = body.get('error', body)
    fields = body if isinstance(body, dict) else {}
    code = getattr(exc, 'code', None) or fields.get('code')
    if code == 'insufficient_quota' or fields.get('type') == 'insufficient_quota':
        return 'insufficient_quota'
    if code == 'model_not_found':
        return 'model_or_endpoint'
    param = getattr(exc, 'param', None) or fields.get('param')
    # All items use the same top-level field names. Only the messages value
    # varies by sample; an unsupported nested message field may be item-specific.
    if code == 'unsupported_parameter' and isinstance(param, str) and param in parameters:
        return 'unsupported_parameter'
    if code == 'unsupported_value' and param in ('model', 'n', 'temperature', 'top_p', 'max_tokens') and param in parameters:
        return 'unsupported_parameter'
    return None


def judge_request(client, parameters, **kwargs):
    import openai
    try:
        response = request(client, parameters, judge=True, **kwargs)
        choices = getattr(response, 'choices', None)
        if isinstance(choices, list):
            for choice in choices:
                content = getattr(getattr(choice, 'message', None), 'content', None)
                if isinstance(content, str):
                    # JSON escapes can decode to lone surrogates even in a valid UTF-8 body.
                    content.encode('utf-8')
        return response
    except (json.JSONDecodeError, UnicodeDecodeError, UnicodeEncodeError):
        raise JudgeFailure('invalid_response') from None
    except openai.APIError as exc:
        status = getattr(exc, 'status_code', None)
        if isinstance(exc, openai.APITimeoutError):
            reason = 'timeout'
        elif isinstance(exc, openai.APIConnectionError):
            reason = 'connection'
        else:
            reason = 'http_error' if status else 'invalid_response'
        raise JudgeFailure(reason, status) from None


def official_prompt(path):
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_prompt')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['get_prompt']


def request(client, parameters, attempts=3, sleep=time.sleep, *, judge=False):
    import openai
    for attempt in range(attempts):
        check_cancelled()
        try:
            return client.chat.completions.create(**parameters)
        except ModelOriginError:
            if judge:
                raise JudgeConfigurationError('cross_origin_request') from None
            raise
        except openai.APIError as exc:
            if isinstance(exc.__cause__, ModelOriginError):
                if judge:
                    raise JudgeConfigurationError('cross_origin_request') from None
                raise exc.__cause__ from None
            reason = configuration_error_reason(exc, parameters)
            if judge and reason:
                raise JudgeConfigurationError(reason, getattr(exc, 'status_code', None)) from None
            if reason == 'insufficient_quota':
                raise
            if not isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, openai.APIStatusError)):
                raise
            status = getattr(exc, 'status_code', None)
            if status is not None and status != 429 and status < 500:
                raise
            if attempt + 1 == attempts:
                raise
            sleep(min(2 ** attempt + random.random(), 8))


def judge(client, parameters, sleep=time.sleep):
    # The pinned scorer asks for five choices, checks the returned contents,
    # and uses a fixed >2 threshold regardless of how many choices arrive.
    for _ in range(5):
        if isinstance(client, CompassModel):
            votes = client.texts(parameters['messages'], count=5)
            if all(vote in ('是', '否') for vote in votes):
                return votes
            continue
        response = judge_request(client, {**parameters, 'n': 5}, sleep=sleep)
        choices = getattr(response, 'choices', None)
        if not isinstance(choices, list) or any(not hasattr(getattr(c, 'message', None), 'content') for c in choices):
            votes = None
            continue
        votes = [choice.message.content for choice in choices]
        if all(vote in ('是', '否') for vote in votes):
            return votes
    if votes is None:
        raise JudgeFailure('invalid_response')
    return votes  # Keep the final invalid batch as evidence for Invalid_Judge.


PARTIAL_EXIT = 3


def main(*, exit_on_interrupt=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--responses', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='Must not already exist')
    parser.add_argument('--model-config', type=Path, help='OpenCompass judge role from the accuracy runner')
    parser.add_argument('--judge-model', default=os.environ.get('JUDGE_MODEL'))
    parser.add_argument('--base-url', default=os.environ.get('OPENAI_BASE_URL'))
    parser.add_argument('--official-dir', type=Path, default=Path('/opt/benchmarks/HalluQA'))
    parser.add_argument('--continue-on-error', action='store_true')
    parser.add_argument('--progress-fd', type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument('--concurrency', type=int, default=1)
    parser.add_argument('--timeout', type=float, default=60)
    args = parser.parse_args()
    if args.model_config:
        role = NativeRole.prepare(json.loads(args.model_config.read_text()))
        from accuracy_output import accuracy_output
        from run_suite import diagnostic_secrets, failure_details
        config = dict(target=role, judge=role)
        try:
            specification(role, halluqa=True)
        except Exception as exc:
            print(failure_details(exc, config), file=sys.stderr)
            return os.EX_SOFTWARE
        with accuracy_output(exit_on_interrupt=exit_on_interrupt) as output:
            output.protect(diagnostic_secrets(config))
            try:
                return score(args, parser, role)
            except Exception as exc:
                # Preserve the scorer exit classification without reprinting secrets.
                traceback.print_exc()
                if isinstance(exc, (JudgeError, IncompleteJudgments)):
                    return 1
                return os.EX_IOERR if isinstance(exc, OSError) else os.EX_SOFTWARE
    return score(args, parser, None)


def score(args, parser, role):
    if role is None:
        key = os.environ.get('OPENAI_API_KEY')
        if not args.judge_model or key is None:
            parser.error('JUDGE_MODEL/--judge-model and OPENAI_API_KEY are required')
        try:
            key = validated_api_key(key, 'OPENAI_API_KEY')
        except ValueError as exc:
            parser.error(str(exc))
    if args.concurrency < 1:
        parser.error('--concurrency must be positive')
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    from offline_runtime import configure
    configure([args.base_url or 'https://api.openai.com/v1'])
    from model_http import openai_client
    from importlib.metadata import version
    if args.model_config:
        client = CompassModel(role, halluqa=True)
    else:
        headers = json.loads(os.environ.get('VLLM_SUITE_HALLUQA_HEADERS', '{}'))
        client = openai_client(api_key=key, base_url=args.base_url,
                        timeout=args.timeout,
                        default_headers=headers)
    source = args.official_dir / 'calculate_metrics.py'
    from dataset_mapping import read_entries
    mapping = read_entries(names=['halluqa'])['halluqa']
    data_path = Path(mapping.resolve(args.official_dir / 'HalluQA.json'))
    if data_path.is_dir():
        data_path = data_path / 'HalluQA.json'
    from evaluation_contracts import hallu_records
    resource = {item['question_id']: item for item in hallu_records(json.loads(data_path.read_text()))}
    data = json.loads(args.responses.read_text())
    if not isinstance(data, list) or not data:
        parser.error('Responses must be a nonempty JSON array')
    ids = [item['question_id'] for item in data]
    if len(set(ids)) != len(ids) or any(i not in resource for i in ids):
        parser.error('Response question IDs must be unique and present in HalluQA')
    if any(not isinstance(item.get('response'), str) for item in data):
        parser.error('Every response must be a string')
    # Require the full official set to prevent partial-run scores masquerading as the benchmark.
    if set(ids) != set(resource):
        parser.error('Responses must cover the full official HalluQA question set')
    prompt = official_prompt(source)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        'status': 'running', 'openai_version': version('openai'),
        'invalid_batch_attempts': 5, 'sample_count': len(data),
        'official_commit': '7e5c67398d7fee013c37ec1d6afafa76f9836180',
        'sha256': {str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (source, data_path, args.responses, Path(__file__))},
    }
    if args.model_config:
        metadata.update(transport='OpenCompass generate', **client.protocol)
    else:
        metadata.update(judge_model=public_model_name(dict(api_key=key, headers=headers), args.judge_model),
                        base_url=str(client.base_url),
                        timeout_seconds=args.timeout, transport_attempts=3, **halluqa_protocol({}))
    meta_path = args.output_dir / 'run.json'
    atomic_json(meta_path, metadata)
    def judge_sample(item):
        sample, messages = prompt(dict(item), resource)
        votes = judge(client, dict(model=args.judge_model, messages=messages,
                                  temperature=0, top_p=0.5, max_tokens=10))
        hallucination = 'Invalid_Judge'
        if all(vote in ('是', '否') for vote in votes):
            hallucination = votes.count('是') > 2 or sample['response'] == ''
        return {**sample, 'votes': votes, 'is_hallucination': hallucination}

    try:
        path = args.output_dir/'samples.jsonl'
        with os.fdopen(args.progress_fd, 'w', closefd=False) as progress:
            judged = scoring_records(path, judge_sample, data, args.concurrency, len(data),
                          progress_label='accuracy halluqa judge', progress_stream=progress,
                          skip_errors=WORK_ERRORS if args.continue_on_error else ())
            count = correct = invalid = 0
            for _, record in judged:
                count += 1
                correct += record['is_hallucination'] is False
                invalid += record['is_hallucination'] == 'Invalid_Judge'
        if not count:
            raise IncompleteJudgments("No successful HalluQA judgments")
        metadata.update(status='complete' if count == len(data) else 'partial', judged_count=count,
                        invalid_judge_count=invalid, non_hallucination_rate=round(correct / count * 100, 2))
    except KeyboardInterrupt:
        metadata.update(status='interrupted')
        raise
    except WORK_ERRORS as exc:
        metadata.update(status='failed', error_type=type(exc).__name__)
        if isinstance(exc, SystemExit):
            raise RuntimeError('HalluQA scoring exited before completion') from exc
        raise
    finally:
        atomic_json(meta_path, metadata)
    return PARTIAL_EXIT if metadata['status'] == 'partial' else 0


def cli():
    try:
        return main(exit_on_interrupt=True)
    except (JudgeError, IncompleteJudgments):
        traceback.print_exc()
        return 1
    except OSError:
        traceback.print_exc()
        return os.EX_IOERR
    except Exception:
        traceback.print_exc()
        return os.EX_SOFTWARE


if __name__ == '__main__':
    raise SystemExit(cli())
