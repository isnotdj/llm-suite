import json
from io import StringIO
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from eval_concurrency import IncompleteJudgments, records, scoring_records, write_records


class AccuracyConcurrencyTest(unittest.TestCase):
    def test_progress_pipe_disconnect_preserves_accuracy_results(self):
        read_fd, write_fd = os.pipe()
        def predict(i):
            if i == 0:
                os.close(read_fd)
            return i
        with tempfile.TemporaryDirectory() as tmp, os.fdopen(write_fd, 'w') as stream:
            path = Path(tmp)/'samples.jsonl'
            write_records(path, predict, range(2), 1, 2, progress_label='target', progress_stream=stream)
            self.assertEqual(list(records(path)), [0, 1])

    def test_refill_while_first_blocked_and_publish_in_order(self):
        third = threading.Event()
        def predict(index):
            if index == 0:
                self.assertTrue(third.wait(3))
            if index == 2:
                third.set()
            return dict(id=index)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for workers in (1, 4):
                write_records(root/str(workers), lambda i: dict(id=i), range(10), workers, 10)
            self.assertEqual((root/'1').read_bytes(), (root/'4').read_bytes())
            write_records(root/'samples.jsonl', predict, range(10), 2, 10)
            self.assertEqual(list(records(root/'samples.jsonl')), list(records(root/'1')))
            self.assertFalse((root/'samples.partial.jsonl').exists())

    def test_partial_scoring_reads_one_payload_at_a_time(self):
        from unittest.mock import patch
        def sample(i):
            if i == 2:
                raise ValueError('missing')
            return i
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'samples.jsonl'
            with patch('eval_concurrency.json.loads', wraps=json.loads) as loads:
                stream = scoring_records(path, sample, range(5), 3, 5, skip_errors=(ValueError,))
                self.assertEqual(next(stream), (0, 0))
                self.assertEqual(loads.call_count, 1)
                self.assertEqual(list(stream), [(1, 1), (3, 3), (4, 4)])

    def test_judge_skips_only_configured_errors_and_preserves_partial_results(self):
        def judge(i):
            if i in (0, 3):
                raise ValueError('invalid judgment')
            return i

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'judgments.jsonl'
            progress = StringIO()
            with self.assertRaisesRegex(IncompleteJudgments, '2 of 5'):
                write_records(path, judge, range(5), 2, 5, skip_errors=(ValueError,),
                              progress_label='accuracy judge', progress_stream=progress)
            last_line = progress.getvalue().splitlines()[-1]
            for text in ('accuracy judge', '5/5', 'failed=2'):
                self.assertIn(text, last_line)
            self.assertFalse(path.exists())
            self.assertEqual(sorted(row['record'] for row in records(path.with_suffix('.partial.jsonl'))),
                             [1, 2, 4])
            self.assertEqual(sorted(row['ordinal'] for row in records(path.with_suffix('.failures.jsonl'))),
                             [0, 3])

    def test_skip_any_sample_error_including_serialization_and_plugin_exit(self):
        from eval_concurrency import JudgeConfigurationError, WORK_ERRORS

        def sample(index):
            if index == 0:
                raise RuntimeError('unexpected SDK error')
            if index == 1:
                return {'bad': object()}
            if index == 2:
                raise JudgeConfigurationError('authentication', 401)
            if index == 3:
                raise OSError('request failed')
            if index == 4:
                raise SystemExit(0)
            return index

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'samples.jsonl'
            with self.assertRaises(IncompleteJudgments):
                write_records(path, sample, range(6), 2, 6, skip_errors=WORK_ERRORS)
            errors = sorted(records(path.with_suffix('.failures.jsonl')), key=lambda row: row['ordinal'])
            self.assertEqual([e['error_type'] for e in errors],
                ['RuntimeError','TypeError','JudgeConfigurationError','OSError','SystemExit'])
            self.assertEqual(list(records(path.with_suffix('.partial.jsonl'))), [{'ordinal':5,'record':5}])
            self.assertFalse(path.exists())

    def test_skipped_judgment_during_drain_preserves_fatal_input_record(self):
        admitted = threading.Event()
        def inputs():
            yield 0
            self.assertTrue(admitted.wait(3))
            raise RuntimeError('input failed')
        def judge(_):
            admitted.set()
            raise ValueError('invalid vote')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'samples.jsonl'
            with self.assertRaisesRegex(RuntimeError, 'input failed'):
                write_records(path, judge, inputs(), 2, 2, skip_errors=(ValueError,))
            fatal = json.loads(path.with_suffix('.failure.json').read_text())
            self.assertEqual((fatal['phase'], fatal['ordinal']), ('input', 1))
            skipped, = records(path.with_suffix('.failures.jsonl'))
            self.assertEqual((skipped['phase'], skipped['ordinal']), ('request', 0))

    def test_failure_drains_already_started_request(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'samples.jsonl'
            admitted = threading.Event()
            def predict(i):
                if i == 0:
                    self.assertTrue(admitted.wait(3))
                    raise ValueError('invalid answer')
                admitted.set()
                self.assertEqual(i, 1)
                for _ in range(300):
                    if path.with_suffix('.failure.json').exists():
                        return dict(id=i)
                    time.sleep(.01)
                self.fail('failure was not recorded promptly')
            with self.assertRaises(ValueError):
                write_records(path, predict, range(8), 2, 8)
            self.assertFalse(path.exists())
            self.assertEqual(list(records(path.with_suffix('.partial.jsonl'))),
                             [dict(ordinal=1, record=dict(id=1))])

    def test_input_failure_drains_workers_before_propagating(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'samples.jsonl'
            admitted = threading.Barrier(3, timeout=5)
            def predict(i):
                admitted.wait()
                return dict(id=i)

            def inputs():
                yield 0
                yield 1
                admitted.wait()
                raise ValueError('invalid frozen input')

            with self.assertRaisesRegex(ValueError, 'invalid frozen input'):
                write_records(path, predict, inputs(), 4, 3)
            self.assertFalse(path.exists())
            saved = list(records(path.with_suffix('.partial.jsonl')))
            self.assertEqual(sorted((r['ordinal'], r['record']['id']) for r in saved),
                             [(0, 0), (1, 1)])
            failure = json.loads(path.with_suffix('.failure.json').read_text())
            self.assertEqual((failure['phase'], failure['ordinal']), ('input', 2))

    def test_interrupt_exits_before_worker_timeout(self):
        program = """
import sys, time
import run_suite
from run_journal import RunJournal
from pathlib import Path
from eval_concurrency import write_records
p = Path(sys.argv[1])
def slow(i):
    if i == 0:
        return dict(id=0)
    p.with_suffix('.started').touch()
    time.sleep(60)
def run():
    journal = run_suite.ACTIVE_RUN = RunJournal(p.parent, ['ceval'], ['ceval'])
    role = dict(api_key_env='TEST_ONLY_KEY')
    run_suite.ACTIVE_CONFIG = dict(target=role, judge=role)
    journal.ready({})
    journal.start('ceval')
    if sys.argv[2] == 'full':
        def full_disk():
            raise OSError(28, 'No space left on device')
        journal.flush = full_disk
    if sys.argv[2] == 'cleanup':
        p.with_suffix('.ordered.tmp').mkdir()
    write_records(p, slow, [0, 1], 1, 2)
run_suite._main = run
sys.exit(run_suite.cli())
"""
        for sig, code, disk in ((signal.SIGTERM, 143, 'ok'), (signal.SIGINT, 130, 'ok'),
                                (signal.SIGTERM, 143, 'full'), (signal.SIGINT, 130, 'full'),
                                (signal.SIGTERM, 143, 'cleanup'), (signal.SIGINT, 130, 'cleanup')):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'samples.jsonl'
                with subprocess.Popen([sys.executable, '-c', program, str(path), disk], stderr=subprocess.PIPE, text=True,
                                      env=dict(os.environ, PYTHONPATH=str(SCRIPTS))) as process:
                    try:
                        for _ in range(300):
                            if path.with_suffix('.started').exists():
                                break
                            time.sleep(.01)
                        self.assertTrue(path.with_suffix('.started').exists())
                        process.send_signal(sig)
                        _, errors = process.communicate(timeout=3)
                        self.assertEqual(process.returncode, code)
                    finally:
                        if process.poll() is None:
                            process.kill()
                report = json.loads((path.parent/'summary.json').read_text())
                if disk == 'full':
                    self.assertIn('summary.json', errors)
                    self.assertIn('No space left', errors)
                else:
                    self.assertEqual(report['overall_status'], 'interrupted')
                if disk == 'cleanup':
                    self.assertIn('Could not clean up', errors)
                self.assertFalse(path.exists())
                self.assertEqual(list(records(path.with_suffix('.partial.jsonl'))),
                                 [dict(ordinal=0, record=dict(id=0))])
