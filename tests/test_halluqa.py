import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch
import os
import json
import tempfile
import threading
import time

spec = importlib.util.spec_from_file_location('halluqa', Path(__file__).parents[1] / 'scripts/halluqa_eval.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class StatusError(Exception):
    def __init__(self, status):
        self.status_code = status

class TransportError(Exception):
    pass

class Tests(unittest.TestCase):
    def setUp(self):
        self.original = sys.modules.get('openai')
        sys.modules['openai'] = types.SimpleNamespace(APIError=(StatusError, TransportError), APIStatusError=StatusError,
            APIConnectionError=TransportError, APITimeoutError=TransportError)

    def tearDown(self):
        if self.original is None:
            del sys.modules['openai']
        else:
            sys.modules['openai'] = self.original

    def test_cli_rejects_invalid_key_before_client_or_artifacts(self):
        from contextlib import redirect_stderr
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'score'
            args = ['halluqa_eval.py', '--responses', 'unused', '--output-dir', str(out), '--judge-model', 'test']
            for key in ('[REDACTED]', 'synthetic-secret\n', ' synthetic-secret', '', 'é'):
                with self.subTest(key=key), patch.dict(os.environ, OPENAI_API_KEY=key), patch.object(
                        sys, 'argv', args), patch('model_http.openai_client') as client, redirect_stderr(StringIO()) as err:
                    with self.assertRaises(SystemExit) as stopped:
                        module.main()
                    self.assertEqual(stopped.exception.code, 2)
                    self.assertIn('OPENAI_API_KEY', err.getvalue())
                    self.assertNotIn('synthetic-secret', err.getvalue())
                    client.assert_not_called()
                    self.assertFalse(out.exists())

    def test_cli_honors_historical_error_before_official_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets={},
                                                resolution_errors={'halluqa':'historical failure'})))
            args = ['halluqa_eval.py', '--responses', str(root/'responses.json'), '--official-dir', tmp,
                    '--output-dir', str(root/'score'), '--judge-model', 'fixture']
            with patch.dict(os.environ, OPENAI_API_KEY='fixture', DATASET_MAP=str(manifest)), patch.object(
                    sys, 'argv', args), patch('model_http.openai_client'), self.assertRaisesRegex(
                    ValueError, 'historical failure'):
                module.main()
            self.assertFalse((root/'score').exists())

    def client(self, function):
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=function)))

    def test_auth_error_not_retried(self):
        calls = []
        def create(**kw):
            calls.append(kw)
            raise StatusError(401)
        with self.assertRaises(StatusError):
            module.request(self.client(create), {}, sleep=lambda _: self.fail('must not sleep'))
        self.assertEqual(len(calls), 1)

    def test_target_quota_skips_retry_but_rate_limits_retry(self):
        for body, attempts in [({'error': {'code': 'insufficient_quota'}}, 1),
                               ({'type': 'insufficient_quota'}, 1),
                               ({'code': 'rate_limit_exceeded'}, 3)]:
            with self.subTest(body=body):
                error = StatusError(429)
                error.body = body
                create = Mock(side_effect=error)
                sleep = Mock()
                with self.assertRaises(StatusError):
                    module.request(self.client(create), {}, sleep=sleep)
                self.assertEqual(create.call_count, attempts)
                self.assertEqual(sleep.call_count, attempts - 1)

    def test_judge_configuration_and_transport_errors_are_classified(self):
        for status, reason in [(401, 'authentication'), (403, 'permission'), (404, 'model_or_endpoint'),
                               (429, 'http_error'), (503, 'http_error')]:
            create = Mock(side_effect=StatusError(status))
            error = module.JudgeConfigurationError if status < 429 else module.JudgeFailure
            with self.subTest(status=status), self.assertRaises(error) as raised:
                module.judge(self.client(create), {}, sleep=lambda _: None)
            self.assertEqual((raised.exception.reason, raised.exception.status_code), (reason, status))
            self.assertEqual(create.call_count, 1 if status < 429 else 3)

    def test_permanent_judge_errors_stop_before_retry_or_next_sample(self):
        for status, code, param, reason in (
                (429, 'insufficient_quota', None, 'insufficient_quota'),
                (503, 'model_not_found', None, 'model_or_endpoint'),
                (400, 'unsupported_parameter', 'n', 'unsupported_parameter'),
                (429, 'unsupported_value', 'n', 'unsupported_parameter')):
            with self.subTest(status=status, code=code, param=param), tempfile.TemporaryDirectory() as tmp:
                error = StatusError(status)
                error.body = {'error': {'code': code, 'param': param}}
                create = Mock(side_effect=error)
                path = Path(tmp)/'samples.jsonl'
                def one(_):
                    return module.judge(self.client(create), {}, sleep=lambda _: self.fail('unexpected retry'))
                with self.assertRaises(module.JudgeConfigurationError):
                    module.write_records(path, one, range(4), 1, 4, skip_errors=(module.JudgeFailure,))
                self.assertEqual(create.call_count, 1)
                failure = json.loads(path.with_suffix('.failure.json').read_text())
                self.assertEqual((failure['reason'], failure['http_status']), (reason, status))

    def test_invalid_utf8_is_recorded_and_next_judgment_is_saved(self):
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content='否'), finish_reason='stop')
        valid = types.SimpleNamespace(choices=[choice] * 5)
        invalid = UnicodeDecodeError('utf-8', bytes([255]), 0, 1, 'invalid start byte')
        create = Mock(side_effect=[invalid, valid])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'samples.jsonl'
            def one(_):
                return module.judge(self.client(create), {}, sleep=lambda _: self.fail('unexpected retry'))
            with self.assertRaises(module.IncompleteJudgments):
                module.write_records(path, one, range(2), 1, 2, skip_errors=(module.JudgeFailure,))
            self.assertEqual(create.call_count, 2)
            skipped, = module.records(path.with_suffix('.failures.jsonl'))
            self.assertEqual((skipped['ordinal'], skipped['reason']), (0, 'invalid_response'))
            saved, = module.records(path.with_suffix('.partial.jsonl'))
            self.assertEqual((saved['ordinal'], saved['record']), (1, ['否'] * 5))

    def test_escaped_surrogate_skips_only_damaged_rating(self):
        from run_suite import generate_messages

        valid = '评分通过🙂\nRating: [[1]]'
        texts = [json.loads(r'"\ud800"') + '\nRating: [[1]]', valid]
        create = Mock(side_effect=[types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=text), finish_reason='stop')]) for text in texts])

        def score(_):
            raw = generate_messages(self.client(create), {'model': 'test'}, [])
            return dict(judge_output=raw)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'judgments.jsonl'
            with self.assertRaises(module.IncompleteJudgments):
                module.write_records(path, score, range(2), 1, 2, skip_errors=(module.JudgeFailure,))
            failure, = module.records(path.with_suffix('.failures.jsonl'))
            self.assertEqual((failure['ordinal'], failure['reason']), (0, 'invalid_response'))
            saved, = module.records(path.with_suffix('.partial.jsonl'))
            self.assertEqual(saved, dict(ordinal=1, record=dict(judge_output=valid)))
            self.assertEqual(create.call_count, 2)

    def test_quota_blocks_concurrent_retries_and_preserves_inflight_success(self):
        calls = []
        siblings_started = threading.Barrier(3, timeout=5)
        valid = types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content='否'), finish_reason='stop')] * 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'samples.jsonl'
            def await_failure(_=None):
                deadline = time.monotonic() + 5
                while not path.with_suffix('.failure.json').exists():
                    if time.monotonic() >= deadline:
                        self.fail('quota failure was not recorded')
                    time.sleep(.005)

            def create(**params):
                item = params['messages'][0]['content']
                calls.append(item)
                siblings_started.wait()
                if item == '0':
                    error = StatusError(429)
                    error.code = 'insufficient_quota'
                    raise error
                if item == '1':
                    raise StatusError(503)
                await_failure()
                return valid

            api = self.client(create)
            def one(i):
                return module.judge(api, {'messages': [{'role': 'user', 'content': str(i)}]}, sleep=await_failure)
            with self.assertRaises(module.JudgeConfigurationError):
                module.write_records(path, one, range(6), 3, 6, skip_errors=(module.JudgeFailure,))
            self.assertCountEqual(calls, ['0', '1', '2'])
            saved, = module.records(path.with_suffix('.partial.jsonl'))
            self.assertEqual(saved['ordinal'], 2)
            failure = json.loads(path.with_suffix('.failure.json').read_text())
            self.assertEqual((failure['ordinal'], failure['reason']), (0, 'insufficient_quota'))

    def test_target_first_error_closes_retry_admission(self):
        from eval_concurrency import Batch
        pending_retry, closed = threading.Event(), threading.Event()
        calls = []
        original_close = Batch.close
        def close(batch):
            result = original_close(batch)
            closed.set()
            return result
        def create(**params):
            i = params['item']
            calls.append(i)
            if i == 0:
                self.assertTrue(pending_retry.wait(5))
                raise ValueError('first target error')
            raise StatusError(429)
        def backoff(_):
            pending_retry.set()
            self.assertTrue(closed.wait(5))
        with tempfile.TemporaryDirectory() as tmp, patch.object(Batch, 'close', close):
            path = Path(tmp)/'samples.jsonl'
            with self.assertRaisesRegex(ValueError, 'first target error'):
                module.write_records(path, lambda i: module.request(self.client(create), {'item':i},
                                     sleep=backoff), range(4), 2, 4)
            self.assertCountEqual(calls, [0, 1])
            self.assertEqual(json.loads(path.with_suffix('.failure.json').read_text())['ordinal'], 0)

    def test_input_error_skips_only_one_judgment(self):
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content='否'), finish_reason='stop')
        valid = types.SimpleNamespace(choices=[choice] * 5)
        for code, param in [('context_length_exceeded', 'max_tokens'), ('unsupported_parameter', None),
                            ('unsupported_value', 'messages'), ('unsupported_parameter', 'messages[0].name')]:
            with self.subTest(code=code), tempfile.TemporaryDirectory() as tmp:
                error = StatusError(400)
                error.code, error.param = code, param
                create = Mock(side_effect=[error, valid])
                path = Path(tmp)/'samples.jsonl'
                def one(_):
                    return module.judge(self.client(create), {'max_tokens': 10},
                                        sleep=lambda _: self.fail('unexpected retry'))
                with self.assertRaises(module.IncompleteJudgments):
                    module.write_records(path, one, range(2), 1, 2, skip_errors=(module.JudgeFailure,))
                self.assertEqual(create.call_count, 2)
                saved, = module.records(path.with_suffix('.partial.jsonl'))
                self.assertEqual(saved['ordinal'], 1)

    def test_chat_judge_continues_after_invalid_message_and_stops_at_auth_failure(self):
        from run_suite import generate_messages
        replies = [
            types.SimpleNamespace(choices=[types.SimpleNamespace(message=None, finish_reason='stop')]),
            types.SimpleNamespace(choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content='valid'), finish_reason='stop')]),
            StatusError(401),
        ]
        create = Mock(side_effect=replies)
        def judge_item(_):
            return generate_messages(self.client(create), {'model': 'test'}, [])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'samples.jsonl'
            with self.assertRaises(module.JudgeConfigurationError):
                module.write_records(path, judge_item, range(5), 1, 5, skip_errors=(module.JudgeFailure,))
            self.assertEqual(create.call_count, 3)
            self.assertFalse(path.exists())
            self.assertEqual(list(module.records(path.with_suffix('.partial.jsonl'))),
                             [dict(ordinal=1, record='valid')])
            skipped, = module.records(path.with_suffix('.failures.jsonl'))
            self.assertEqual((skipped['ordinal'], skipped['reason']), (0, 'invalid_response'))
            fatal = json.loads(path.with_suffix('.failure.json').read_text())
            self.assertEqual((fatal['ordinal'], fatal['reason'], fatal['http_status']), (2, 'authentication', 401))

    def test_transient_error_is_bounded(self):
        calls, waits = [], []
        def create(**kw):
            calls.append(kw)
            raise StatusError(503)
        with self.assertRaises(StatusError):
            module.request(self.client(create), {}, sleep=waits.append)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(waits), 2)
        self.assertTrue(all(t <= 8 for t in waits))

    def test_judge_exit_policy(self):
        def denied(**kwargs):
            raise StatusError(401)
        failures = [(lambda **_: module.judge(self.client(denied), {}), 1)]
        for exc, code in [(module.JudgeFailure('invalid votes'), 1),
                          (module.IncompleteJudgments('incomplete'), 1),
                          (OSError('disk full'), os.EX_IOERR),
                          (RuntimeError('broken scorer'), os.EX_SOFTWARE),
                          (ValueError('broken scorer'), os.EX_SOFTWARE)]:
            failures.append((exc, code))
        for failure, expected in failures:
            with self.subTest(failure=failure), patch.object(module, 'main', side_effect=failure), patch.object(module.traceback, 'print_exc'):
                self.assertEqual(module.cli(), expected)

    def test_short_vote_batch_uses_returned_votes(self):
        calls = []
        def create(**kw):
            calls.append(kw)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='是'))])
        self.assertEqual(module.judge(self.client(create), {}), ['是'])
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(x['n'] == 5 for x in calls))

    def test_malformed_batches_retry_then_recover_or_fail_the_dataset(self):
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content='否'), finish_reason='stop')
        valid = types.SimpleNamespace(choices=[choice] * 5)
        for choices in (None, {}, [None] * 5, [types.SimpleNamespace(message=None)] * 5):
            malformed = types.SimpleNamespace(choices=choices)
            with self.subTest(choices=choices):
                create = Mock(side_effect=[malformed, valid])
                self.assertEqual(module.judge(self.client(create), {}), ['否'] * 5)
                create = Mock(return_value=malformed)
                with self.assertRaises(module.JudgeFailure):
                    module.judge(self.client(create), {})
                self.assertEqual(create.call_count, 5)

    def test_length_terminated_votes_are_scored(self):
        def create(**kw):
            return types.SimpleNamespace(choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content='是'), finish_reason='length') for _ in range(5)])
        self.assertEqual(module.judge(self.client(create), {}), ['是'] * 5)

    def test_official_votes_preserved(self):
        votes = ['是', '是', '是', '否', '否']
        def create(**kw):
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=v), finish_reason='stop') for v in votes])
        self.assertEqual(module.judge(self.client(create), {}), votes)

if __name__ == '__main__':
    unittest.main()
