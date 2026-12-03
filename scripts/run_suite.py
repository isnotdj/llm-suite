#!/opt/venv/bin/python
"""Sequential remote-only evaluation suite with a JSON result and setup snapshot."""
from eval_concurrency import WORK_ERRORS, JudgeFailure, SkippedRecords, ordered_records, write_records
import argparse
import csv
import json
import os
from uuid import UUID
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess
import sys
import math
import traceback
import signal
import shutil
import hashlib
import platform
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError, distributions
from model_http import REDACTED_VALUE, parse_base_url, require_original_value, validate_header_name, validated_api_key
from dataset_mapping import read_entries, resolve
from halluqa_eval import PARTIAL_EXIT, judge_request, request
from run_journal import JournalWriteError, atomic_json
from run_inputs import diagnostic
from accuracy_output import accuracy_output, SuiteInterrupted, interrupt_code

SCRIPTS = Path(__file__).resolve().parent
ACTIVE_RUN = None
ACTIVE_CONFIG = {}


save = atomic_json


from compass_model import CompassModel, NativeRole, halluqa_protocol, longbench_protocol, model_identity, public_model_name, public_options, specification, tokenizer_inputs
from compass_runner import JUDGE_PROTOCOLS, MATH_PROTOCOLS, SUPPORTED, selected as selected_stages
STAGE_ORDER = SUPPORTED


def api_key(config, role=None):
    inline = 'api_key' in config
    field = 'api_key' if inline else 'api_key_env'
    if role:
        field = f'{role}.{field}'
    if inline:
        if 'api_key_env' in config:
            raise ValueError(f'{field}: Choose one of api_key and api_key_env')
        key = config['api_key']
    else:
        variable = config.get('api_key_env', 'OPENAI_API_KEY')
        if not isinstance(variable, str) or not variable or '\0' in variable or '=' in variable:
            raise ValueError(f'{field} requires an environment variable name')
        key = os.environ.get(variable)
        if key is None:
            return None
    return validated_api_key(key, field)


def accuracy_headers(config, *, resolve_values=True, overridden=()):
    headers = {}
    seen = set()
    for field in ('headers', 'headers_env'):
        mapping = config.get(field, {})
        if not isinstance(mapping, dict):
            raise ValueError(f'{field} requires a mapping')
        for name, value in mapping.items():
            validate_header_name(name, field)
            if name.lower() in seen:
                raise ValueError(f'Duplicate HTTP header name: {name}')
            seen.add(name.lower())
            if name.lower() in overridden:
                continue
            if field == 'headers_env':
                if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value):
                    raise ValueError(f'{name} requires an environment variable name')
                if not resolve_values:
                    continue
                value = os.environ.get(value)
            if not isinstance(value, str) or not value or not value.isascii() or not value.isprintable() or value != value.strip():
                raise ValueError(f'{name} requires a nonempty printable ASCII header value without surrounding whitespace')
            require_original_value(value, f'{field}.{name}')
            headers[name] = value
    return headers


def public_role(item):
    safe = dict(item)
    for field in ('model', 'name'):
        if field in safe:
            safe[field] = public_model_name(item, item[field])
    for key in ('opencompass', 'opencompass_generate'):
        if key in safe:
            safe[key] = public_options(safe[key])
    if 'api_key' in safe:
        safe['api_key'] = REDACTED_VALUE
    if 'headers' in safe:
        safe['headers'] = dict.fromkeys(safe['headers'], REDACTED_VALUE)
    return safe


def validate_config(config):
    for key in ('concurrency', 'judge_concurrency'):
        value = config.get(key, 1)
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    for role in ('target', 'judge'):
        item = config[role]
        require_original_value(item.get('model', item.get('name')), f'{role}.model')
        if 'opencompass' in item:
            try:
                specification(item)
            except (ValueError, TypeError) as exc:
                raise type(exc)(f'{role}.opencompass: {exc}') from None
        elif 'opencompass_generate' in item:
            raise ValueError('opencompass_generate requires opencompass.type')
        else:
            api_key(item, role)
            accuracy_headers(item, resolve_values=False)
        parse_base_url(item['base_url'], f'{role}.base_url')
        for key, default in [('timeout',60),('max_tokens',2048)]:
            value = item.get(key,default)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError(f'{role}.{key} must be positive and finite')
        temp = item.get('temperature',0)
        if isinstance(temp,bool) or not isinstance(temp,(int,float)) or not math.isfinite(temp) or temp < 0:
            raise ValueError('temperature must be nonnegative and finite')
        if not isinstance(item.get('max_tokens',2048),int): raise ValueError('max_tokens must be integer')
    if not isinstance(config.get('continue_on_error', True), bool):
        raise ValueError('continue_on_error must be boolean')
    options = config.get('options', {})
    if not isinstance(options,dict) or set(options)-set(SUPPORTED):
        raise ValueError('Unknown dataset in options')


def validated_accuracy(config):
    """Only validated options enter worker payloads and shared run artifacts."""
    from compass_runner import DatasetOptionError, validate_options
    config = dict(config)
    for name in ('target', 'judge'):
        config[name] = NativeRole.prepare(config[name])
    validate_config(config)
    selected = selected_stages(config)
    options = config.get('options', {})
    clean = dict(config, options={})
    errors = {}
    for name in dict.fromkeys([*selected, *options, 'followbench']):
        item = options.get(name, {})
        try:
            if name == 'halluqa' and name in selected and 'opencompass' in config['judge']:
                try:
                    specification(config['judge'], halluqa=True)
                except (TypeError, ValueError) as exc:
                    raise DatasetOptionError(name, 'judge.opencompass', str(exc)) from exc
            if name == 'followbench':
                follow = config.get('followbench', {})
                clean.pop('followbench', None)
                if not isinstance(follow, dict) or set(follow) - {'language'}:
                    raise DatasetOptionError(name, 'followbench', 'expected a mapping with optional language')
                validate_options(name, follow)
                if 'followbench' in config:
                    clean['followbench'] = follow
                if isinstance(item, dict) and 'language' in item:
                    raise DatasetOptionError(name, 'language', 'set language in top-level followbench')
            validate_options(name, item)
        except DatasetOptionError as exc:
            if name in selected:
                errors[name] = dict(type='ValueError', field=exc.field, reason=exc.reason, detail=str(exc))
        else:
            if name in options:
                clean['options'][name] = item
    return clean, errors


def input_plan(config, mapping_file, option_errors=None):
    language = config.get('followbench', {}).get('language', 'en')
    keys = {name: 'followbench_' + language if name == 'followbench' else name
            for name in selected_stages(config)}
    entries = read_entries(mapping_file, names=keys.values())
    plan = {}
    for name, key in keys.items():
        mapping = entries[key]
        configured = mapping.path
        entry = plan[name] = dict(key=key, protected=[])
        try:
            if configured is not None:
                entry['protected'].append(os.path.abspath(configured))
            physical = mapping.resolve()
            if physical not in entry['protected']:
                entry['protected'].append(physical)
            entry['path'] = physical
        except (ValueError, OSError, RuntimeError) as exc:
            if configured is not None:
                try:
                    physical = os.path.realpath(configured)
                except (OSError, ValueError):
                    pass
                else:
                    if physical not in entry['protected']:
                        entry['protected'].append(physical)
            entry['error'] = dict(type=type(exc).__name__, detail=failure_details(exc, config, traceback_detail=False))
        if option_errors and name in option_errors:
            entry['error'] = option_errors[name]
    return plan


def archived_accuracy(config, plan, mapping_file):
    """Keep the initial selection in the plan; replay only eligible datasets."""
    datasets = [name for name in config['datasets'] if 'error' not in plan[name]]
    return dict(config, datasets=datasets, dataset_map=str(mapping_file))


def path_failure(error):
    # Preserve ordinary filesystem exceptions for strict CLI callers.
    kind = {'FileNotFoundError': FileNotFoundError, 'PermissionError': PermissionError,
            'OSError': OSError, 'NotADirectoryError': NotADirectoryError}.get(error['type'], ValueError)
    return kind(error['detail'])


def diagnostic_secrets(config):
    secrets = []
    for role in ('target', 'judge'):
        item = config.get(role, {})
        bound = isinstance(item, NativeRole) and bool(item.bindings)
        if bound:
            secrets.extend(item.secrets)
        else:
            for key in ('opencompass', 'opencompass_generate'):
                public_options(item.get(key, {}), secrets)
        secrets.append(item.get('api_key'))
        if isinstance(item.get('headers'), dict):
            secrets.extend(item['headers'].values())
        variables = [item.get('api_key_env', 'OPENAI_API_KEY')]
        if 'opencompass' in item and not bound:
            # Also cover startup errors before a binding is available.
            variables.append('OPENAI_API_KEY')
        if isinstance(item.get('headers_env'), dict):
            variables.extend(item['headers_env'].values())
        for variable in variables:
            secret = os.environ.get(variable) if isinstance(variable, str) and '\0' not in variable else None
            secrets.append(secret)
            if variable == 'OPENAI_API_KEY' and secret:
                secrets.extend(secret.split(','))
    return {v for v in secrets if isinstance(v, str) and v}


def failure_details(exc, config, *, traceback_detail=True):
    detail = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if traceback_detail else str(exc)
    from accuracy_output import secret_spellings
    for secret in secret_spellings(diagnostic_secrets(config)):
        detail = detail.replace(secret, '[REDACTED]')
    return detail.encode("utf-8", errors="backslashreplace").decode("utf-8")


def client(config):
    if 'opencompass' in config:
        return CompassModel(config)
    from model_http import openai_client
    return openai_client(base_url=config['base_url'], api_key=api_key(config) or 'unused',
                  timeout=config.get('timeout', 60), default_headers=accuracy_headers(config))


def generate(api, config, prompt):
    return generate_messages(api, config, [{'role':'user','content':prompt}])


def generate_messages(api, config, messages):
    return generate_choice(api, config, messages, judge=True).message.content


def generate_choice(api, config, messages, *, judge=False):
    if isinstance(api, CompassModel):
        from types import SimpleNamespace
        text, = api.texts(messages)
        return SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=None)
    send = judge_request if judge else request
    response = send(api, dict(model=config['model'], messages=messages,
                              temperature=config.get('temperature', 0),
                              max_tokens=config.get('max_tokens', 2048)))
    choices = getattr(response, 'choices', None)
    choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
    if (getattr(choice, 'finish_reason', None) not in ('stop', 'length')
            or not isinstance(getattr(getattr(choice, 'message', None), 'content', None), str)):
        if judge:
            raise JudgeFailure('invalid_response')
        raise ValueError('Generation incomplete or missing generated text')
    return choice


def stop_helper(process):
    # Helpers own a process group; descendants can outlive its leader.
    try:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run(cmd, folder, env=None, *, cwd=None, score_report=None, pass_fds=(), accepted_codes=(0,)):
    with (folder / 'commands.log').open('a') as log:
        process = subprocess.Popen(cmd, cwd=folder if cwd is None else cwd, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, pass_fds=pass_fds)
        try:
            code = process.wait()
        except BaseException as exc:
            stop_helper(process)
            if score_report is not None and isinstance(exc, KeyboardInterrupt):
                try:
                    if score_report.exists():
                        report = json.loads(score_report.read_text())
                        if report['status'] == 'running':
                            report['status'] = 'interrupted'
                            atomic_json(score_report, report)
                except (OSError, ValueError, KeyError) as report_error:
                    # Preserve the interruption so continue_on_error cannot start more work.
                    detail = f'Could not finalize {score_report}: {report_error}'
                    exc.add_note(detail)
                    diagnostic(detail)
            raise
        if code in accepted_codes:
            return code
        if code == 1:
            raise subprocess.CalledProcessError(code, cmd)
        if code == os.EX_IOERR:
            raise OSError(f'Scorer I/O failure; see {folder / "commands.log"}')
        if code:
            raise OSError(f'Scorer exited with {code}; see {folder / "commands.log"}')


def follow_category_rows(directory, files, language, folder, results):
    from evaluation_contracts import validate_metrics
    rows = []
    for filename in sorted(files):
        path = directory/filename
        with path.open() as source:
            reader = csv.DictReader(source)
            records = list(reader)
            columns = {'CSL'} if path.stem.endswith('_csl') else {f'level {i}' for i in range(1,6)}
            expected_columns = columns | {'model_name'}
            if (len(records) != 1 or len(reader.fieldnames or []) != len(expected_columns)
                    or set(records[0]) != expected_columns or records[0]['model_name'] != 'target'):
                raise ValueError(f'Invalid FollowBench CSV schema or row count: {filename}')
            series = language+'/'+path.stem
            values = {series+'/'+key: float(value.removesuffix('%')) for key, value in records[0].items()
                      if key != 'model_name'}
            validate_metrics('followbench', values)
            source = str((results/filename).relative_to(folder.parent))
            rows.extend(['FollowBench', series, key.rsplit('/', 1)[1], value, source] for key, value in values.items())
    return rows


def follow(config, folder, mappings, predictions):
    language = config.get('followbench', {}).get('language', 'en')
    if language not in ('en','zh'):
        raise ValueError('FollowBench language must be en or zh')
    code = Path('/opt/benchmarks/FollowBench') / ('code' if language == 'en' else 'code_zh')
    data = Path(resolve('followbench_' + language, mappings))
    from followbench_score import official_judge
    official = official_judge(code)
    judge = client(config['judge'])
    responses = folder / 'responses'
    (responses / 'target').mkdir(parents=True)
    categories = ['content','situation','style','format','mixed','example']
    def relative_file(category):
        return Path('target') / f'{category}_constraint.jsonl' if language == 'en' else Path(f'target_{category}_constraint.jsonl')
    provided = iter(predictions)
    eligible = {}
    for category in categories:
        samples = json.loads((data / f'{category}_constraints.json').read_text())
        eligible[category] = sum(row['level'] > 0 for row in samples)
        with (responses / relative_file(category)).open('w') as out:
            for sample in samples:
                if sample['level'] == 0:
                    continue
                text = next(provided)
                out.write(json.dumps({('prompt' if language == 'en' else 'prompt_new'):sample['instruction'],'choices':[{'message':{'content':text}}]}, ensure_ascii=False)+'\n')
                out.flush()
    metadata, inputs, outputs = folder / 'judge_metadata', folder / 'judge_inputs', folder / 'judge_outputs'
    (outputs / 'target').mkdir(parents=True)
    def judge_line(line):
        item = json.loads(line)
        for _ in range(3):
            text = generate(judge, {'max_tokens': 1024, **config['judge']}, item['prompt_new'])
            if official.paring_discriminative_generation(text, item['level']) != (-1, -1):
                return {'prompt_new':item['prompt_new'],'choices':[{'message':{'content':text}}]}
        raise JudgeFailure('invalid_votes')

    skip_errors = WORK_ERRORS if config.get('continue_on_error', True) else ()
    results = folder / 'evaluation_result'
    staged = folder/'.evaluation_result.pending'
    staged.mkdir()
    published_files = set()
    rows = []
    group_counts = {}
    for category, count in eligible.items():
        if not count:
            continue
        score_data, score_responses = data, responses
        score_metadata, score_outputs = metadata, outputs
        try:
            if category != 'example':
                official.acquire_discriminative_eval_input(str(data), str(responses), category, 'target', str(metadata), str(inputs))
                relative = relative_file(category)
                lines = (metadata / relative).read_text().splitlines()
                try:
                    write_records(outputs / relative, judge_line, lines,
                                         config.get('judge_concurrency', 1), len(lines), skip_errors=skip_errors,
                                         progress_label=f'accuracy followbench/{language}/{category} judge')
                except SkippedRecords as skipped:
                    success = skipped.offsets
                    meta = [json.loads(line) for line in lines]
                    excluded = {item['example_id'] for i, item in enumerate(meta) if i not in success}
                    kept_meta = [i for i, item in enumerate(meta) if item['example_id'] not in excluded]
                    raw = json.loads((data / f'{category}_constraints.json').read_text())
                    kept = [item for item in raw if item['example_id'] not in excluded]
                    count = sum(item['level'] > 0 for item in kept)
                    if not count:
                        continue
                    base = folder/'partial-score-inputs'/category
                    score_data, score_responses = base/'data', base/'responses'
                    score_metadata, score_outputs = base/'metadata', base/'judgments'
                    score_data.mkdir(parents=True)
                    save(score_data/f'{category}_constraints.json', kept)
                    answers = (responses/relative).read_text().splitlines()
                    kept_answers = [line for row, line in zip((r for r in raw if r['level']), answers)
                                    if row['example_id'] not in excluded]
                    for dest, entries in ((score_responses, kept_answers), (score_metadata, [lines[i] for i in kept_meta])):
                        path = dest/relative
                        path.parent.mkdir(parents=True)
                        path.write_text(''.join(line+'\n' for line in entries))
                    path = score_outputs/relative
                    path.parent.mkdir(parents=True)
                    kept_offsets = {i: success[i] for i in kept_meta}
                    with (outputs/relative).with_suffix('.partial.jsonl').open('rb') as source, path.open('x') as out:
                        for _, record in ordered_records(source, kept_offsets):
                            out.write(json.dumps(record, ensure_ascii=False)+'\n')
            category_results = folder/'category-results'/category
            category_results.mkdir(parents=True)
            run([sys.executable, str(SCRIPTS/'followbench_score.py'), str(code/'eval.py'), '--category', category,
                 str(score_data), str(score_responses), str(score_metadata), str(score_outputs), str(category_results)], folder)
            files = ({'example_rule_based.csv','example_csl.csv'} if category == 'example' else
                     {f'{category}_{metric}.csv' for metric in ('hsr','ssr','csl')})
            category_rows = follow_category_rows(category_results, files, language, folder, results)
            try:
                for file in sorted(files):
                    shutil.copyfile(category_results/file, staged/file)
            except OSError:
                for file in files:
                    (staged/file).unlink(missing_ok=True)
                raise
            published_files.update(files)
            rows.extend(category_rows)
            group_counts[category] = count // 5
        except WORK_ERRORS as exc:
            if not skip_errors:
                raise
            detail = failure_details(exc, config)
            error_path = folder/(category+'-error.txt')
            try:
                error_path.write_text(detail)
            except OSError as log_error:
                reason = failure_details(log_error, config, traceback_detail=False)
                diagnostic(f'FollowBench {category}: {detail}\nCould not write {error_path.name}: {type(log_error).__name__}: {reason}')
    if not rows:
        raise ValueError('No FollowBench CSV metrics found')
    if {file.name for file in staged.iterdir()} != published_files:
        raise OSError('Incomplete FollowBench staging directory')
    staged.rename(results)
    save(folder/'follow-coverage.json', dict(assessed=5*sum(group_counts.values()), groups=group_counts))
    return rows


def hallu(config, folder, mappings, predictions):
    path = Path(resolve('halluqa', mappings, '/opt/benchmarks/HalluQA/HalluQA.json'))
    if path.is_dir():
        path = path / 'HalluQA.json'
    samples = json.loads(path.read_text())
    if len(samples) != len(predictions):
        raise ValueError('HalluQA prediction coverage mismatch')
    answers = []
    provided = iter(predictions)
    for sample in samples:
        answer = next(provided)
        answers.append({'question_id':sample['question_id'],'response':answer})
    save(folder/'responses.json', answers)
    save(folder/'score-dataset-map.json', {'version':1,'root':'/','datasets':mappings})
    env = dict(os.environ, DATASET_MAP=str(folder/'score-dataset-map.json'),
               OPENAI_BASE_URL=config['judge']['base_url'], JUDGE_MODEL=config['judge']['model'])
    if 'opencompass' not in config['judge']:
        env['OPENAI_API_KEY'] = api_key(config['judge']) or 'unused'
        env['VLLM_SUITE_HALLUQA_HEADERS'] = json.dumps(accuracy_headers(config['judge']))
    # Keep scorer diagnostics in commands.log and send only progress to the terminal.
    with TemporaryDirectory() as tmp, os.fdopen(os.dup(2), 'w') as progress:
        fd = progress.fileno()
        model_options = []
        if 'opencompass' in config['judge']:
            path = Path(tmp)/'judge.json'
            save(path, config['judge'])
            model_options = ['--model-config', str(path)]
        code = run([sys.executable,str(SCRIPTS/'halluqa_eval.py'),'--responses',str(folder/'responses.json'), *model_options,
             *(['--continue-on-error'] if config.get('continue_on_error', True) else []),
             '--concurrency',str(config.get('judge_concurrency', 1)), '--progress-fd', str(fd),
             '--output-dir',str(folder/'score'),'--timeout',str(config['judge'].get('timeout',60))], folder, env,
            cwd=Path.cwd() if model_options else folder,
            score_report=folder/'score/run.json', pass_fds=(fd,),
            accepted_codes=(0, PARTIAL_EXIT) if config.get('continue_on_error', True) else (0,))
    result = json.loads((folder/'score/run.json').read_text())
    if result['status'] != ('partial' if code == PARTIAL_EXIT else 'complete'):
        raise ValueError('HalluQA incomplete')
    return [['HalluQA','full','non_hallucination_rate (%)',result['non_hallucination_rate'],'halluqa/score/run.json']]


def setup_snapshot(config, pinned, *, halluqa_error=None):
    packages = dict(sorted((d.metadata['Name'],d.version) for d in distributions() if d.metadata['Name']))
    dependency_locks = {p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                               'requirements':p.read_text().splitlines()}
                        for p in sorted(SCRIPTS.parent.glob('requirements*.lock'))}
    roles = {}
    for role in ('target', 'judge'):
        item = config[role]
        safe = public_role(item)
        roles[role] = {key: safe[key] for key in ('base_url', 'model', 'api_key', 'api_key_env', 'headers', 'headers_env', 'opencompass', 'opencompass_generate') if key in safe}
        if 'opencompass' in item:
            roles[role].update(model_identity(item, specification(item)))
            roles[role].update({k:item[k] for k in ('temperature','timeout','max_tokens','tokenizer') if k in item})
            continue
        roles[role].update(temperature=item.get('temperature', 0),
                          max_tokens=item.get('max_tokens', 2048 if role == 'target' else 1024),
                          timeout=item.get('timeout', 60))
    native_roles = [role for role in ('target', 'judge') if 'opencompass' in config[role]]
    commits = {}
    for name in ('HalluQA', 'FollowBench'):
        repo = Path('/opt/benchmarks') / name
        if (repo/'REVISION').is_file():
            commits[name] = (repo/'REVISION').read_text().strip()
        elif (repo/'.git').exists():
            commits[name] = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, timeout=5).strip()
    return {
        'network_policy': {'resources': 'local_only', 'api_allowlist': False},
        'benchmark_commits': {**commits, 'OpenCompass':__import__('compass_runner').REVISION, 'GSM8K':'3101c7d5072418e28b9008a6636bde82a006892c', 'CMRC2018':'c0eb1b6ba219847457e6af3180da722bbeb656af', 'FinSafetyBench':'8dcdf791ac2be782d72f31d4f8e8ad44be54b6f5'},
        'protocols': {'logiqa-zh':'v1 Chinese test, zero-shot generation, strict A/B/C/D', 'cmrc2018':'official v5 EM/F1, Python3 Unicode port', 'longbench':longbench_protocol(config['target']), **MATH_PROTOCOLS, **JUDGE_PROTOCOLS},
        'created_at': datetime.now(timezone.utc).isoformat(),
        'stages': selected_stages(config),
        **roles,
        'concurrency': config.get('concurrency', 1),
        'judge_concurrency': config.get('judge_concurrency', 1),
        'opencompass': {'revision': __import__('compass_runner').REVISION, 'options': config.get('options', {}), 'transport': 'OpenCompass generate' if native_roles else 'OpenAI chat completions; full input; stop and length accepted'},
        'followbench': {'language': config.get('followbench', {}).get('language', 'en'),
                        'judge_invalid_attempts': 3} if 'followbench' in selected_stages(config) else None,
        'halluqa': (dict(error=halluqa_error) if halluqa_error else halluqa_protocol(config['judge'])) if 'halluqa' in selected_stages(config) else None,
        'finsafetybench': {'language':config.get('options',{}).get('finsafetybench',{}).get('language','en'),
                          'mode':'direct', 'asr_rating':10, 'judge_invalid_attempts':1}
                          if 'finsafetybench' in selected_stages(config) else None,
        'continue_on_error': config.get('continue_on_error', True),
        'dataset_map_config': config.get('dataset_map') or os.environ.get('DATASET_MAP'),
        'dataset_paths': pinned,
        'python': platform.python_version(), 'packages': packages, 'dependency_locks': dependency_locks,
        'runner_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(SCRIPTS.glob('*.py'))},
        'cache_paths': {key: os.environ.get(key) for key in
                        ('MODELSCOPE_CACHE','HF_HOME','COMPASS_DATA_CACHE','DATASET_WORK_CACHE')},
        'transport': {'custom_api_attempts': 3, 'sdk_retries': 0,
                      'native_opencompass_roles': native_roles,
                      'note': 'Native roles use the selected OpenCompass class; other roles use the bounded transport' },
    }


def _main(output):
    global ACTIVE_RUN, ACTIVE_CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true', help='Load data and prepare prompts without API calls')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--input-plan', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--group-id', type=UUID, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    config = json.loads(opts.config.read_text())
    ACTIVE_CONFIG = config
    if any('opencompass' in config.get(role, {}) for role in ('target', 'judge')):
        config, option_errors = validated_accuracy(config)
        ACTIVE_CONFIG = config
        output.protect(diagnostic_secrets(config))
        return execute_config(opts, parser, config, option_errors=option_errors)
    return execute_config(opts, parser, config)


def execute_config(opts, parser, config, *, option_errors=None):
    global ACTIVE_RUN
    stages = selected_stages(config)
    if 'stages' in config or 'evalscope' in config:
        parser.error('Legacy stages/evalscope configuration is unsupported; use top-level datasets and options')
    for role in ('target','judge'):
        for key in ('base_url','model'):
            if not config[role].get(key):
                parser.error(f'Missing {role}.{key}')
        if not (opts.validate_only or opts.group_id) and 'opencompass' not in config[role] and not api_key(config[role], role):
            parser.error(f"Set {role}.api_key or supply {config[role].get('api_key_env', 'OPENAI_API_KEY')}")
        if 'opencompass' not in config[role]:
            accuracy_headers(config[role], resolve_values=not opts.validate_only)
    root = opts.output.resolve()
    from run_inputs import create_run
    mapping_file = config.get('dataset_map') or os.environ.get('DATASET_MAP')
    if option_errors is None:
        config, option_errors = validated_accuracy(config)
    if opts.input_plan:
        plan = json.loads(opts.input_plan.read_text())
        for name, error in option_errors.items():
            plan[name]['error'] = error
    else:
        plan = input_plan(config, mapping_file, option_errors)
    if set(plan) != set(stages):
        raise ValueError('Accuracy input plan does not match selected datasets')
    protected = [path for item in plan.values() for path in item['protected']]
    pinned = {item['key']: item['path'] for item in plan.values() if 'path' in item}
    root = create_run(root, [opts.config, mapping_file, *tokenizer_inputs(config)], protected=protected,
                      group_id=opts.group_id, phase='accuracy')
    from run_journal import RunJournal
    ACTIVE_RUN = journal = RunJournal(root, stages, STAGE_ORDER)
    journal.flush()
    if not opts.input_plan:
        save(root/'accuracy-input-plan.json', plan)
    setup = setup_snapshot(config, {}, **({'halluqa_error': option_errors['halluqa']} if 'halluqa' in option_errors else {}))
    setup.update(tasks={}, snapshot_complete=False)
    journal.checkpoint('mapping', setup=setup)
    keep_going = config.get('continue_on_error', True) and not opts.validate_only

    def preparation_failed(name, exc):
        journal.error(exc, failure_details(exc, config), flush=False)
        journal.record(name, [], error=exc)

    for name, item in plan.items():
        if 'error' in item:
            error = item['error']
            journal.checkpoint('configuration' if 'field' in error else 'path_resolution', name)
            exc = path_failure(error)
            journal.error(exc, error['detail'], flush=False, error_type=error['type'], field=error.get('field'), reason=error.get('reason'))
            if not keep_going:
                raise exc
            journal.record(name, [], error=exc, error_type=error['type'])
    setup['dataset_paths'] = pinned
    journal.checkpoint('preparation', setup=setup)
    from offline_runtime import configure
    configure([config[role]['base_url'] for role in ('target', 'judge')])
    save(root/'dataset-map.json', {'version':1,'root':'/','datasets':pinned})
    os.environ['DATASET_MAP'] = str(root/'dataset-map.json')
    archive = archived_accuracy(config, plan, root/'dataset-map.json')
    save(root/'config.json', dict(archive, target=public_role(config['target']), judge=public_role(config['judge'])))
    from compass_runner import IncompleteSubsets, prepare, execute
    from run_inputs import freeze_tasks
    prepared = {}
    incomplete = {}
    for name in stages:
        if journal.data['status'][name] != 'pending':
            continue
        journal.checkpoint('preparation', name)
        try:
            options = dict(config.get('options', {}).get(name, {}))
            if name == 'followbench': options.update(config.get('followbench', {}))
            key = 'followbench_'+options.get('language','en') if name=='followbench' else name
            def subset_error(abbr, exc):
                exc.add_note(f'Subset: {abbr}')
                journal.error(exc, failure_details(exc, config))
                incomplete.setdefault(name, []).append(abbr)

            Path(pinned[key]).stat()
            tasks = prepare(name, pinned[key], options, subset_error if keep_going else None)
            prepared[name] = []
            for task in tasks:
                try:
                    prepared[name].extend(freeze_tasks(root, name, [task]))
                except WORK_ERRORS as exc:
                    if not keep_going:
                        raise
                    subset_error(task['config']['abbr'], exc)
            if name in incomplete and not prepared[name]:
                raise ValueError(f'No prepared subsets for {name}')
            setup['tasks'][name] = [{'subset':t['config']['abbr'], 'count':t['count'],
                'sample_ids':t['ids'], 'config':json.loads(json.dumps(t['config'], default=lambda x: x.__module__+'.'+x.__name__)),
                'input_file':str(Path(t['input_path']).relative_to(root)), 'input_sha256':t['input_sha256']}
                for t in prepared[name]]
        except JournalWriteError:
            raise
        except WORK_ERRORS as exc:
            if isinstance(exc, SystemExit) and not keep_going:
                raise RuntimeError('Dataset preparation exited') from exc
            if not keep_going:
                raise
            preparation_failed(name, exc)
            prepared.pop(name, None)
            continue
        journal.checkpoint('preparation', name, setup=setup)
    setup['snapshot_complete'] = len(prepared) == len(stages) and not incomplete
    journal.checkpoint('preparation', setup=setup)
    journal.ready(setup, validate_only=opts.validate_only)
    if opts.validate_only:
        return 0
    for name in prepared:
        journal.checkpoint('execution', name)
        folder = root/name
        try:
            folder.mkdir()
            journal.start(name)
            result = execute(name,prepared[name],config,folder,pinned)
        except JournalWriteError:
            raise
        except WORK_ERRORS as exc:
            detail = failure_details(exc, config)
            if isinstance(exc, IncompleteSubsets):
                detail += '\n' + json.dumps(exc.failures, ensure_ascii=False)
            journal.error(exc, detail, flush=False)
            try:
                (folder/'error.txt').write_text(detail)
            except (ValueError, OSError) as artifact_error:
                journal.error(artifact_error, failure_details(artifact_error, config), flush=False)
            journal.record(name, error=exc)
            diagnostic(f'{name} failed: {type(exc).__name__}; see stage artifacts')
            if not config.get('continue_on_error',True):
                break
        else:
            error = ValueError(f'Subset preparation failed: {incomplete[name]}') if name in incomplete else None
            journal.record(name, result, error=error)
    journal.finish()
    return int(journal.data['overall_status'] != 'complete')


def finalize_failure(exc, interrupted):
    journal = ACTIVE_RUN
    detail = failure_details(exc, ACTIVE_CONFIG) if {'target', 'judge'} <= ACTIVE_CONFIG.keys() else str(exc)
    if journal is None:
        if isinstance(exc, OSError):
            diagnostic(detail)
        return
    try:
        journal.terminate(interrupted=interrupted, error=exc, detail=detail)
    except OSError as err:
        diagnostic(f'Could not finalize {journal.root / "summary.json"}: {err}')
    if isinstance(exc, OSError):
        diagnostic(detail)


def main(*, exit_on_interrupt=False):
    global ACTIVE_RUN, ACTIVE_CONFIG
    ACTIVE_RUN, ACTIVE_CONFIG = None, {}
    with accuracy_output(exit_on_interrupt=exit_on_interrupt, handle_term=True) as output:
        try:
            try:
                return _main(output)
            except JournalWriteError as exc:
                diagnostic(str(exc))
                raise
            except Exception as exc:
                finalize_failure(exc, interrupted=False)
                raise
        except KeyboardInterrupt as exc:
            try:
                finalize_failure(exc, interrupted=True)
            finally:
                if exit_on_interrupt:
                    raise exc
            return interrupt_code(exc)


def cli():
    try:
        return main(exit_on_interrupt=True)
    except KeyboardInterrupt as exc:
        # A signal can also land on entry or return, outside the output context.
        # No further blocking cleanup belongs to the CLI at this boundary.
        os._exit(interrupt_code(exc))
    except OSError:
        # main already reported the error to stderr.
        return 1
    except Exception as exc:
        if any('opencompass' in ACTIVE_CONFIG.get(role, {}) for role in ('target', 'judge')):
            diagnostic(failure_details(exc, ACTIVE_CONFIG))
            return 1
        raise


if __name__ == '__main__':
    # Scorers import run_suite during execution and share this run's journal.
    sys.modules['run_suite'] = sys.modules[__name__]
    sys.exit(cli())
