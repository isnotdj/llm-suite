from contextlib import ExitStack
import json
from io import StringIO
import os
import select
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

    def test_sigterm_recovers_only_published_score_artifacts(self):
        program = """
import os, signal, sys
from pathlib import Path
from unittest.mock import patch
import run_journal, run_suite

def run(output):
    root, boundary = Path(sys.argv[1]), sys.argv[2]
    journal = run_suite.ACTIVE_RUN = run_journal.RunJournal(root, ['ceval'], ['ceval'])
    journal.ready({})
    journal.start('ceval')
    stage = root/'ceval'
    stage.mkdir()
    row = ['OpenCompass','ceval/A','accuracy',75,'ceval/A/metrics.json']
    subset = stage/'A'
    subset.mkdir()
    run_suite.save(subset/'metrics.json', {'metrics': {'accuracy':75}})
    def stop():
        os.kill(os.getpid(), signal.SIGTERM)
    if boundary == 'subset':
        stop()
    run_suite.save(stage/'metrics.partial.json', [row])
    if boundary == 'checkpoint':
        stop()

    write = run_journal.atomic_json
    def publish(path, data):
        if boundary == 'before-replace':
            stop()
        write(path, data)
        if boundary == 'after-replace':
            stop()
    with patch.object(run_journal, 'atomic_json', publish):
        journal.record('ceval', [row])
    def finish(path, data):
        write(path, data)
        stop()
    with patch.object(run_journal, 'atomic_json', finish):
        journal.finish()
run_suite._main = run
sys.exit(run_suite.cli())
"""
        for boundary in ('subset', 'checkpoint', 'before-replace', 'after-replace', 'finished'):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as tmp:
                proc = subprocess.run([sys.executable, '-c', program, tmp, boundary],
                                      capture_output=True, timeout=5, env=dict(os.environ, PYTHONPATH=str(SCRIPTS)))
                self.assertEqual(proc.returncode, 143, proc.stderr)
                report = json.loads((Path(tmp)/'summary.json').read_text())
                finished = boundary == 'finished'
                self.assertEqual(report['overall_status'], 'complete' if finished else 'interrupted')
                self.assertEqual(report['status']['ceval'],
                                 'complete' if boundary in ('after-replace', 'finished') else 'interrupted')
                self.assertEqual([row['value'] for row in report['metrics']], [] if boundary == 'subset' else [75])
                self.assertEqual([error['type'] for error in report['errors']], [] if finished else ['SuiteInterrupted'])

    def test_signal_at_accuracy_summary_commit_boundaries(self):
        program = """
import json, signal, sys
from pathlib import Path
from unittest.mock import patch
import compass_runner, run_suite

root, artifact, timing, terminal = sys.argv[1:]
root = Path(root)
role = dict(model='test', base_url='http://localhost/v1')
mapping = root/'map.json'
data = root/'inputs'
data.mkdir()
mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval=str(data)))))
config = root/'config.json'
config.write_text(json.dumps(dict(datasets=['ceval'], target=role, judge=role, dataset_map=str(mapping))))
sys.argv = ['suite', '--validate-only', '--config', str(config), '--output', str(root/'out')]
replace = Path.replace

def publish(source, target):
    at_boundary = target.name == artifact and (
        artifact != 'summary.json' or json.loads(source.read_bytes())['overall_status'] == terminal)
    if at_boundary and timing == 'before':
        signal.raise_signal(signal.SIGTERM)
    result = replace(source, target)
    if at_boundary and timing == 'after':
        signal.raise_signal(signal.SIGTERM)
    return result

def prepare(*args):
    if terminal == 'failed':
        raise ValueError('fixture preparation failed')
    return []

with patch.object(Path, 'replace', publish), patch.object(compass_runner, 'prepare', prepare), patch.object(run_suite, 'setup_snapshot', return_value={}):
    sys.exit(run_suite.cli())
"""
        for terminal, artifact in [('preparing', 'summary.json'), ('validated', 'validation.json'), ('validated', 'summary.json'),
                                   ('failed', 'summary.json')]:
            for timing in ('before', 'after'):
                with self.subTest(terminal=terminal, artifact=artifact, timing=timing), tempfile.TemporaryDirectory() as tmp:
                    result = subprocess.run([sys.executable, '-c', program, tmp, artifact, timing, terminal],
                                            env=dict(os.environ, PYTHONPATH=str(SCRIPTS)), capture_output=True, timeout=8)
                    self.assertEqual(result.returncode, 143, result.stderr)
                    root, = (Path(tmp)/'out').iterdir()
                    report = json.loads((root/'summary.json').read_bytes())
                    committed = terminal != 'preparing' and artifact == 'summary.json' and timing == 'after'
                    self.assertEqual(report['overall_status'], terminal if committed else 'interrupted')
                    self.assertEqual(report['status']['ceval'], 'validated' if committed and terminal == 'validated' else 'not_run')
                    errors = [error['type'] for error in report['errors']]
                    terminal_errors = ['ValueError'] if terminal == 'failed' else []
                    self.assertEqual(errors, terminal_errors if committed else ['SuiteInterrupted'])
                    has_validation = terminal == 'validated' and (artifact == 'summary.json' or timing == 'after')
                    self.assertEqual((root/'validation.json').exists(), has_validation)
                    if has_validation:
                        self.assertEqual(json.loads((root/'validation.json').read_bytes()),
                                         dict(status='passed', datasets=['ceval'], api_calls=0))

    def test_interrupt_exits_with_unread_full_output_pipe(self):
        # The parent sends the signal only after the child reaches the named
        # phase. Both destinations stay connected and unread until process exit.
        program = """
import os, signal, sys, time
from eval_concurrency import write_records
from pathlib import Path
import run_suite
from run_journal import RunJournal

def run(output):
    phase, directory, ready, *blocked = sys.argv[1:]
    journal = run_suite.ACTIVE_RUN = RunJournal(Path(directory), ['ceval'], ['ceval'])
    journal.ready({})
    journal.start('ceval')
    output.protect(['private-marker'])
    for fd in blocked:
        os.write(int(fd), b'private-marker')
    if phase in ('progress', 'damaged'):
        stage = Path(directory)/'ceval'
        stage.mkdir()
        # 1e999 parses as infinity despite being valid JSON number syntax.
        metrics = '[["CEval"], ["CEval","bad","accuracy",1e999,"test"], ["CEval","range","accuracy",125,"test"], {"dataset":"bad","metric":"accuracy","value":75,"source":"test","scored":8,"expected":4,"coverage":2}, ["CEval","math","accuracy",75,"test"]]'
        (stage/'metrics.partial.json').write_text('[' if phase == 'damaged' else metrics)

        def worker(_):
            # Fill the filter socket as well as the external pipe, after the
            # real tqdm has opened. Resume blocking writes before signaling.
            os.set_blocking(2, False)
            try:
                for chunk in (b'x' * 65536, b'x'):
                    quiet = 0
                    while quiet < 5:
                        try:
                            os.write(2, chunk)
                            quiet = 0
                        except BlockingIOError:
                            quiet += 1
                            time.sleep(.01)
            finally:
                os.set_blocking(2, True)
            os.write(int(ready), b'R')
            time.sleep(60)
        write_records(stage/'samples.jsonl', worker, [0], 1, 1, progress_label='accuracy ceval target')
    if phase == 'execution':
        os.write(int(ready), b'R')
        while True:
            signal.pause()
    journal.record('ceval', [])
    journal.finish()
    output.drain.callback(os.write, int(ready), b'R')
    return 0

run_suite._main = run
sys.exit(run_suite.cli())
"""
        for phase, blocked, sig in [
            ('execution', (1,), signal.SIGTERM),
            ('execution', (2,), signal.SIGTERM),
            ('progress', (2,), signal.SIGTERM),
            ('damaged', (2,), signal.SIGINT),
            ('cleanup', (1,), signal.SIGTERM),
            ('cleanup', (1, 2), signal.SIGTERM),
            ('cleanup', (1, 2), signal.SIGINT),
        ]:
            with self.subTest(phase=phase, blocked=blocked, sig=sig), ExitStack() as stack:
                directory = stack.enter_context(tempfile.TemporaryDirectory())
                streams = {1: subprocess.DEVNULL, 2: subprocess.DEVNULL}
                for fd in blocked:
                    reader, writer = os.pipe()
                    stack.callback(os.close, reader)
                    stack.callback(os.close, writer)
                    os.set_blocking(writer, False)
                    for chunk in (b'x' * 4096, b'x'):
                        try:
                            while True:
                                os.write(writer, chunk)
                        except BlockingIOError:
                            pass
                    os.set_blocking(writer, True)
                    streams[fd] = writer
                ready, notify = os.pipe()
                stack.callback(os.close, ready)
                stack.callback(os.close, notify)
                args = [sys.executable, '-c', program, phase, directory, str(notify), *map(str, blocked)]
                with subprocess.Popen(args, stdout=streams[1], stderr=streams[2], pass_fds=(notify,),
                                      env=dict(os.environ, PYTHONPATH=str(SCRIPTS))) as process:
                    try:
                        self.assertTrue(select.select([ready], [], [], 5)[0])
                        self.assertEqual(os.read(ready, 1), b'R')
                        process.send_signal(sig)
                        self.assertEqual(process.wait(timeout=3), 128 + sig)
                    finally:
                        if process.poll() is None:
                            process.kill()
                state = json.loads((Path(directory)/'summary.json').read_text())
                expected = 'complete' if phase == 'cleanup' else 'interrupted'
                self.assertEqual(state['overall_status'], expected)
                self.assertEqual(state['status']['ceval'], expected)
                if phase == 'progress':
                    self.assertEqual([(r['dataset'], r['value']) for r in state['metrics']], [('math', 75)])
                    for index in (1, 2, 3, 4):
                        self.assertTrue(any(f'metrics.partial.json row {index}:' in row['detail']
                                            for row in state['errors']))
                if phase == 'damaged':
                    self.assertTrue(any(row['type'] == 'JSONDecodeError' for row in state['errors']))

    def test_interrupt_exits_before_worker_timeout(self):
        program = """
import os, sys, threading, time
import run_suite
from run_journal import RunJournal
from pathlib import Path
from eval_concurrency import write_records
p = Path(sys.argv[1])
release, logged = threading.Event(), threading.Event()
original_finalize = run_suite.finalize_failure
def finalize(*args, **kwargs):
    release.set()
    assert logged.wait(2)
    original_finalize(*args, **kwargs)
run_suite.finalize_failure = finalize
def slow(i):
    if i == 0:
        return dict(id=0)
    p.with_suffix('.started').touch()
    release.wait()
    for fd in (1, 2):
        os.write(fd, b'worker=interrupt-test-secret')
    logged.set()
    time.sleep(60)
def run(output):
    output.protect(['interrupt-test-secret'])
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
                with subprocess.Popen([sys.executable, '-c', program, str(path), disk], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                      env=dict(os.environ, PYTHONPATH=str(SCRIPTS))) as process:
                    try:
                        for _ in range(300):
                            if path.with_suffix('.started').exists():
                                break
                            time.sleep(.01)
                        self.assertTrue(path.with_suffix('.started').exists())
                        process.send_signal(sig)
                        stdout, errors = process.communicate(timeout=3)
                        for stream in (stdout, errors):
                            self.assertIn('worker=[REDACTED]', stream)
                            self.assertNotIn('interrupt-test-secret', stream)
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
