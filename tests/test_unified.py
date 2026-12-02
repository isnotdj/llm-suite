import argparse
import json
import os
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import signal
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_unified as suite
from perf_bench_serve import connection_argv


class UnifiedTests(unittest.TestCase):
    model = {'name':'default', 'base_url':'http://localhost:8000/v1'}

    def test_interrupt_exit_code_after_worker_cleanup(self):
        worker = """import os, signal, sys, time
from pathlib import Path
def stop(signum, frame):
    # Deliver the other signal while the parent waits for cleanup.
    first = int(os.environ['PARENT_SIGNAL'])
    second = signal.SIGINT if first == signal.SIGTERM else signal.SIGTERM
    os.kill(os.getppid(), second)
    time.sleep(0.1)
    if os.getppid() != parent:
        sys.exit(2)
    Path(os.environ['CLEANUP_MARKER']).touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
parent = os.getppid()
os.kill(parent, int(os.environ['PARENT_SIGNAL']))
signal.pause()
"""
        for sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(sig=sig), TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root/'data'
                data.mkdir()
                mapping = root/'map.json'
                mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval=str(data)))))
                config = root/'conf'
                config.write_text(json.dumps(dict(model=self.model, execution=dict(
                    accuracy=dict(dataset_map=str(mapping), datasets=['ceval'])))))
                command = root/'eval-suite'
                command.write_text(f'#!{sys.executable}\n' + worker)
                command.chmod(0o755)
                marker = root/'cleaned'
                env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'],
                           CLEANUP_MARKER=str(marker), PARENT_SIGNAL=str(int(sig)))
                proc = subprocess.run([sys.executable, suite.__file__, '--config', str(config),
                                       '--output', str(root/'out')], env=env, capture_output=True, timeout=10)
                self.assertEqual(proc.returncode, 128 + sig, proc.stderr)
                self.assertTrue(marker.exists())
                summary, = (root/'out').glob('*/summary.json')
                report = json.loads(summary.read_bytes())
                self.assertEqual(report['overall_status'], 'interrupted')
                self.assertEqual(report['phases'], {'accuracy': 'interrupted'})

    def test_archive_accuracy_journal_at_exit(self):
        for case in ('legacy', 'missing', 'corrupt', 'interrupted_read', 'failed', 'inconsistent'):
            with self.subTest(case=case), TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root/'data'
                data.mkdir()
                mapping = root/'map.json'
                mapping.write_text(json.dumps(dict(version=1, datasets={'ceval': str(data)})))
                config = root/'config'
                config.write_text(json.dumps(dict(model=self.model, execution=dict(
                    accuracy=dict(datasets=['ceval'], dataset_map=str(mapping))))))

                def worker(cmd, env):
                    folder = next((root/'out').iterdir())/'accuracy'
                    folder.mkdir()
                    status = 'failed' if case in ('failed', 'inconsistent') else 'complete'
                    if case == 'corrupt':
                        (folder/'summary.json').write_text('{')
                    elif case != 'missing':
                        rows = [['OpenCompass', 'ceval/A', 'accuracy', 75, 'A/metrics.json']]
                        (folder/'summary.json').write_text(json.dumps(dict(overall_status=status,
                            status=dict(ceval=status), metrics=rows)))
                    return 1 if case == 'failed' else 0

                read = Path.read_bytes
                interrupted = False
                def read_journal(path):
                    nonlocal interrupted
                    if path.parent.name == 'accuracy' and case == 'interrupted_read' and not interrupted:
                        interrupted = True
                        raise KeyboardInterrupt
                    return read(path)

                args = argparse.Namespace(output=root/'out', config=config)
                with patch.object(Path, 'read_bytes', read_journal):
                    if case == 'interrupted_read':
                        with self.assertRaises(KeyboardInterrupt):
                            suite.execute(args, run_phase=worker)
                    else:
                        self.assertEqual(suite.execute(args, run_phase=worker), int(case != 'legacy'))
                report = json.loads(next(args.output.glob('*/summary.json')).read_text())
                overall = {'legacy': 'complete', 'interrupted_read': 'interrupted'}.get(case, 'failed')
                self.assertEqual(report['overall_status'], overall)
                self.assertEqual(report['phases']['accuracy'], 'failed' if case == 'failed' else 'complete')
                result = report['accuracy_results']['ceval']
                if case in ('missing', 'corrupt'):
                    self.assertEqual(result, dict(status='unavailable', scores=[]))
                else:
                    self.assertEqual(result['scores'], [dict(subset='A', metric='accuracy', value=75)])
                self.assertEqual('accuracy_archive_error' in report, case in ('missing', 'corrupt', 'inconsistent'))

    def test_accuracy_recovers_each_dataset_from_the_last_checkpoint(self):
        names = ['ceval', 'financeiq', 'mathbench']
        for case in ('killed', 'interrupted', 'bad_score', 'unowned_row', 'missing_status'):
            with self.subTest(case=case), TemporaryDirectory() as tmp:
                root = Path(tmp)
                data = root/'data'
                data.mkdir()
                mapping = root/'map.json'
                mapping.write_text(json.dumps(dict(version=1, datasets=dict.fromkeys(names, str(data)))))
                config = root/'config'
                config.write_text(json.dumps(dict(model=self.model, execution=dict(
                    accuracy=dict(datasets=names, dataset_map=str(mapping))))))
                output = root/'out'
                unfinished = case in ('killed', 'interrupted')
                def worker(cmd, env):
                    folder = next(output.iterdir())/'accuracy'
                    folder.mkdir()
                    states = dict.fromkeys(names, 'complete')
                    rows = [dict(dataset='financeiq/A', metric='accuracy', value=0)]
                    if unfinished:
                        states.update(financeiq='running', mathbench='pending')
                    elif case == 'bad_score':
                        rows.append(dict(dataset='financeiq/B', metric='accuracy', value=101))
                    elif case == 'unowned_row':
                        rows.append(None)
                    else:
                        del states['financeiq']
                    rows.append(['OpenCompass', 'ceval/A', 'accuracy', 75, 'A/metrics.json'])
                    (folder/'summary.json').write_text(json.dumps(dict(status=states, metrics=rows,
                        overall_status='running' if unfinished else 'complete')))
                    if case == 'killed':
                        return subprocess.run([sys.executable, '-c',
                            'import os, signal; os.kill(os.getpid(), signal.SIGKILL)']).returncode
                    return 143 if case == 'interrupted' else 0

                code = suite.execute(argparse.Namespace(output=output, config=config), run_phase=worker)
                report = json.loads(next(output.glob('*/summary.json')).read_bytes())
                self.assertEqual(code, {'killed': 137, 'interrupted': 143}.get(case, 1))
                self.assertEqual(report['overall_status'], 'interrupted' if case == 'interrupted' else 'failed')
                self.assertIn('accuracy_archive_error', report)
                results = report['accuracy_results']
                self.assertEqual(results['ceval'], dict(status='complete', scores=[
                    dict(subset='A', metric='accuracy', value=75)]))
                expected = {'killed':'failed', 'interrupted':'interrupted', 'unowned_row':'complete'}
                self.assertEqual(results['financeiq'], dict(status=expected.get(case, 'unavailable'), scores=[
                    dict(subset='A', metric='accuracy', value=0)]))
                self.assertEqual(results['mathbench']['status'], 'not_run' if unfinished else 'complete')

    def test_active_accuracy_snapshot_is_authoritative_and_scores_use_the_same_contract(self):
        from evaluation_contracts import metric_row
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = root/'summary.json'
            active = root/'ceval'
            active.mkdir()
            partial = active/'metrics.partial.json'
            other = root/'financeiq'
            other.mkdir()
            saved = dict(dataset='ceval/A', metric='accuracy', value=75, source='A/metrics.json',
                         score_status='partial', scored=1, expected=2, unit='samples', coverage=.5,
                         subset_coverage=dict(assessed=1, expected=2, score_status='partial'))
            stale = dict(saved, value=25)
            healthy = dict(dataset='financeiq/B', metric='accuracy', value=0, source='B/metrics.json')
            (other/'metrics.partial.json').write_text(json.dumps([dict(healthy, value=99)]))
            def archive(status, rows):
                child.write_text(json.dumps(dict(overall_status=status, active_dataset='ceval',
                    status=dict(ceval=status, financeiq='complete'), metrics=[healthy, *rows])))
                phase = 'complete' if status == 'complete' else 'failed'
                state = dict(overall_status=phase, phases=dict(accuracy=phase),
                             accuracy_results=dict(ceval={}, financeiq={}))
                suite.archive_accuracy(child, state)
                self.assertEqual(state['accuracy_results']['financeiq']['scores'][0]['value'], 0)
                return state
            for text, expected in ((None, [25]), ('{', [25]), ('[]', []),
                                   (json.dumps([saved]), [75])):
                with self.subTest(snapshot=text):
                    if text is not None:
                        partial.write_text(text)
                    result = archive('running', [stale])['accuracy_results']['ceval']
                    self.assertEqual([row['value'] for row in result['scores']], expected)
            self.assertEqual(archive('complete', [stale])['accuracy_results']['ceval']['scores'][0]['value'], 25)
            for bad in (dict(saved, score_status='complete'), dict(saved, coverage=1),
                        dict(saved, subset_coverage=dict(saved['subset_coverage'], scored=3)),
                        ['OpenCompass', 'ceval/C', 'accuracy', 75]):
                with self.subTest(row=bad):
                    with self.assertRaises(ValueError):
                        metric_row('ceval', bad)
                    partial.write_text(json.dumps([saved, bad]))
                    for status in ('running', 'complete'):
                        state = archive(status, [saved, bad])
                        result = state['accuracy_results']['ceval']
                        self.assertEqual(result['status'], 'unavailable')
                        self.assertEqual([s['score_status'] for s in result['scores']], ['partial'])
                        self.assertIn('row 2' if status == 'running' else 'row 3', state['accuracy_archive_error'])
                        self.assertEqual(state['overall_status'], 'failed')

    def test_conflicting_accuracy_owners_are_isolated_at_every_entry(self):
        from evaluation_contracts import metric_row
        from run_journal import RunJournal

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'ceval').mkdir()
            names = ('ceval', 'financeiq')
            good = dict(dataset='ceval/A', metric='accuracy', value=0, source='ceval/A/metrics.json')
            foreign = dict(good, dataset='financeiq/B', value=75, source='financeiq/B/metrics.json')
            positional = ['OpenCompass', 'financeiq/B', 'accuracy', 75, foreign['source']]
            conflicts = [
                dict(good, dataset='financeiq'),
                dict(good, source='./financeiq/A/metrics.json'),
                dict(good, source='ceval/../financeiq/A/metrics.json'),
                dict(good, run_dataset=None),
                ['OpenCompass', 'ceval', 'accuracy', 75, './financeiq/B/metrics.json'],
            ]
            journal = RunJournal(root, names, names)
            journal.merge_metrics('ceval', [good])
            for row in (*conflicts, foreign, dict(foreign, run_dataset='ceval'), positional,
                        dict(good, run_dataset='financeiq'), dict(good, source=foreign['source'])):
                with self.subTest(row=row):
                    with self.assertRaises(ValueError):
                        metric_row('ceval', row)
                    with self.assertRaises(ValueError):
                        journal.merge_metrics('ceval', [good, row])
                    self.assertEqual(journal.data['metrics'], [dict(good, run_dataset='ceval')])
            for owner, label in [('ceval', 'full'), ('followbench', 'en/format')]:
                self.assertEqual(metric_row(owner, dict(good, dataset=label, source='metrics.json'))['dataset'], label)

            partial = root/'ceval'/'metrics.partial.json'
            partial.write_text(json.dumps([foreign, good, positional, *conflicts]))
            self.assertEqual(journal.read_partial_metrics('ceval'), [good])
            for status in ('running', 'complete'):
                rows = [foreign, ['OpenCompass', 'full', 'accuracy', 60, './financeiq/full/metrics.json']]
                if status == 'complete':
                    rows.extend([*conflicts[1:], dict(foreign, run_dataset='ceval'), dict(good, run_dataset='ceval')])
                path = root/'summary.json'
                path.write_text(json.dumps(dict(active_dataset='ceval', overall_status=status,
                    status=dict(ceval=status, financeiq='complete'), metrics=rows)))
                phase = 'complete' if status == 'complete' else 'failed'
                state = dict(overall_status=phase, phases=dict(accuracy=phase), accuracy_results=dict.fromkeys(names))
                suite.archive_accuracy(path, state)
                self.assertEqual(state['overall_status'], 'failed')
                self.assertIn('conflicts with owner ceval', state['accuracy_archive_error'])
                self.assertNotIn('unknown dataset', state['accuracy_archive_error'])
                self.assertEqual(state['accuracy_results']['ceval'], dict(status='unavailable',
                    scores=[dict(subset='A', metric='accuracy', value=0)]))
                self.assertEqual(state['accuracy_results']['financeiq'], dict(status='complete',
                    scores=[dict(subset='B', metric='accuracy', value=75), dict(subset='full', metric='accuracy', value=60)]))

    def test_bad_owner_diagnostic_uses_remaining_selected_evidence(self):
        from run_journal import compact_accuracy_results

        names = ('ceval', 'financeiq')
        good = dict(dataset='ceval/A', source='ceval/A/result.json', metric='accuracy', value=0)
        other = dict(good, dataset='financeiq/B', source='financeiq/B/result.json', value=75)
        for invalid in ('ceva1', 'mathbench', [], '', None):
            for label, path in [('ceval/A', 'metrics.json'), ('full', './ceval/A/result.json'),
                                ('ceval', 'ceval/A/result.json')]:
                with self.subTest(invalid=invalid, label=label, path=path):
                    bad = dict(good, run_dataset=invalid, dataset=label, source=path, value=99)
                    journal = dict(status=dict.fromkeys(names, 'complete'), metrics=[good, bad, other])
                    errors = []
                    results = compact_accuracy_results(names, journal, errors=errors)
                    self.assertEqual(results['ceval'], dict(status='unavailable',
                        scores=[dict(subset='A', metric='accuracy', value=0)]))
                    self.assertEqual(results['financeiq'], dict(status='complete',
                        scores=[dict(subset='B', metric='accuracy', value=75)]))
                    self.assertEqual(errors, ['ceval, metric row 2: metric run_dataset conflicts with owner ceval'])
                    with self.assertRaises(ValueError):
                        compact_accuracy_results(names, journal)

    def test_stop_during_worker_launch_reaps_the_returned_process(self):
        interrupts = suite.RunInterrupts()
        worker = Mock()
        def start(*args, **kwargs):
            interrupts.handle(signal.SIGTERM, None)
            interrupts.handle(signal.SIGINT, None)
            return worker

        with patch.object(suite.subprocess, 'Popen', start), self.assertRaises(suite.SuiteInterrupted):
            suite.invoke(['eval-suite'], {}, launch=interrupts.launch)
        self.assertEqual(worker.method_calls, [call.terminate(), call.wait()])

    def test_signal_during_root_summary_publication(self):
        program = """
import json, signal, sys
from pathlib import Path
from unittest.mock import Mock, call, patch
import run_unified
boundary, timing, result = sys.argv[1:4]
del sys.argv[1:4]
replace = Path.replace
def publish(source, target):
    hit = target.name == 'summary.json' and json.loads(source.read_bytes())['overall_status'] == boundary
    if hit and timing == 'before':
        signal.raise_signal(signal.SIGTERM)
    saved = replace(source, target)
    if hit and timing == 'after':
        signal.raise_signal(signal.SIGTERM)
    return saved
def worker(cmd, env, **kwargs):
    folder = Path(cmd[cmd.index('--output')+1])/cmd[cmd.index('--group-id')+1]/'accuracy'
    folder.mkdir()
    selected = json.loads(Path(cmd[cmd.index('--input-plan')+1]).read_text())
    status = 'failed' if int(result) else 'complete'
    (folder/'summary.json').write_text(json.dumps(dict(overall_status=status, status=dict.fromkeys(selected, status), metrics=[])))
    return int(result)
with patch.object(Path, 'replace', publish), patch.object(run_unified, 'invoke', worker):
    sys.exit(run_unified.main())
"""
        for boundary, result in [('running', 0), ('complete', 0), ('failed', 1)]:
            for timing in ('before', 'after'):
                with self.subTest(boundary=boundary, timing=timing), TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    data = root/'data'
                    data.mkdir()
                    mapping = root/'map.json'
                    mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval=str(data)))))
                    config = root/'conf'
                    config.write_text(json.dumps(dict(model=self.model, execution=dict(
                        accuracy=dict(dataset_map=str(mapping))))))
                    proc = subprocess.run([sys.executable, '-c', program, boundary, timing, str(result),
                                           '--config', str(config), '--output', str(root/'out')],
                                          cwd=Path(suite.__file__).parent, capture_output=True, timeout=10)
                    self.assertEqual(proc.returncode, 143, proc.stderr)
                    summary, = (root/'out').glob('*/summary.json')
                    report = json.loads(summary.read_bytes())
                    committed = boundary != 'running' and timing == 'after'
                    self.assertEqual(report['overall_status'], boundary if committed else 'interrupted')
                    self.assertEqual(report['phases']['accuracy'], 'not_started' if boundary == 'running' else boundary)

    def test_summary_io_error_preserves_first_signal(self):
        import errno
        from contextlib import ExitStack

        for sig in (signal.SIGINT, signal.SIGTERM):
            for operation in ('read', 'write'):
                with self.subTest(sig=sig, operation=operation), TemporaryDirectory() as tmp:
                    path = Path(tmp)/'summary.json'
                    state = dict(overall_status='running', phases={'accuracy': 'running'})
                    failure = (PermissionError(errno.EACCES, 'Permission denied') if operation == 'read'
                               else OSError(errno.ENOSPC, 'No space left on device'))

                    def execute(*args, **kwargs):
                        with ExitStack() as faults:
                            with suite.root_summary(path, state, kwargs['interrupts']):
                                method = 'read_bytes' if operation == 'read' else 'replace'
                                faults.enter_context(patch.object(Path, method, side_effect=failure))
                                signal.raise_signal(sig)

                    errors = StringIO()
                    with patch.object(sys, 'argv', ['vllm-suite']), patch.object(suite, 'execute', execute), redirect_stderr(errors):
                        self.assertEqual(suite.main(), 128 + sig)
                    self.assertIn(str(path), errors.getvalue())
                    self.assertIn(failure.strerror, errors.getvalue())
                    self.assertEqual(json.loads(path.read_bytes())['overall_status'], 'running')

    def test_interrupt_with_cleanup_error_and_stalled_diagnostics(self):
        program = """
import errno, signal, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import run_unified
original_cleanup = tempfile.TemporaryDirectory.cleanup
original_replace = Path.replace
fault, signum = sys.argv[1:3]
del sys.argv[1:3]
def cleanup(tmp):
    original_cleanup(tmp)
    if fault == 'cleanup':
        raise OSError(errno.EIO, 'fixture temporary directory cleanup error')
def replace(source, target):
    if fault == 'summary' and target.name == 'summary.json' and b'"overall_status": "interrupted"' in source.read_bytes():
        raise OSError(errno.ENOSPC, 'fixture disk full')
    return original_replace(source, target)
def stop(*args, **kwargs):
    signal.raise_signal(int(signum))
with patch.object(tempfile.TemporaryDirectory, 'cleanup', cleanup), patch.object(Path, 'replace', replace), patch.object(run_unified, 'invoke', stop):
    sys.exit(run_unified.main(exit_on_interrupt=True))
"""
        for sig in (signal.SIGTERM, signal.SIGINT):
            for fault, blocked in [('cleanup', False), ('cleanup', True), ('summary', True)]:
                with self.subTest(sig=sig, fault=fault, blocked=blocked), TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    data = root/'data'
                    data.mkdir()
                    mapping = root/'map.json'
                    mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval=str(data)))))
                    config = root/'conf'
                    config.write_text(json.dumps(dict(model=self.model, execution=dict(
                        accuracy=dict(dataset_map=str(mapping))))))
                    reader, writer = os.pipe()
                    try:
                        if blocked:
                            os.set_blocking(writer, False)
                            for chunk in (b'x'*4096, b'x'):
                                with self.assertRaises(BlockingIOError):
                                    while True:
                                        os.write(writer, chunk)
                            os.set_blocking(writer, True)
                        proc = subprocess.run([sys.executable, '-c', program, fault, str(int(sig)),
                                               '--config', str(config), '--output', str(root/'out')],
                                              cwd=Path(suite.__file__).parent, stdout=subprocess.DEVNULL,
                                              stderr=writer if blocked else subprocess.PIPE, timeout=4)
                    finally:
                        os.close(reader)
                        os.close(writer)
                    self.assertEqual(proc.returncode, 128 + sig, proc.stderr)
                    if not blocked:
                        self.assertIn(b'fixture temporary directory cleanup error', proc.stderr)
                    summary, = (root/'out').glob('*/summary.json')
                    report = json.loads(summary.read_bytes())
                    expected = 'running' if fault == 'summary' else 'interrupted'
                    self.assertEqual(report['overall_status'], expected)
                    self.assertEqual(report['phases']['accuracy'], expected)

    def test_invalid_credentials_stop_both_entries_before_dispatch(self):
        import run_suite as worker
        with TemporaryDirectory() as tmp, patch.dict(os.environ, INVALID_KEY='synthetic-key-body\n'):
            root = Path(tmp)
            mapping = root/'map.json'
            mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval=tmp))))
            for grouped in (True, False):
                for invalid_judge in (True, False):
                    with self.subTest(grouped=grouped, invalid_judge=invalid_judge):
                        valid = dict(self.model, api_key='valid')
                        invalid = dict(self.model, api_key_env='INVALID_KEY')
                        model, judge = (valid, invalid) if invalid_judge else (invalid, valid)
                        options = dict(dataset_map=str(mapping), datasets=['ceval'])
                        if grouped:
                            config = dict(model=model, execution=dict(perf={}, accuracy=dict(options, judge=judge)))
                        else:
                            def standalone(role):
                                item = dict(role)
                                item['model'] = item.pop('name')
                                return item
                            config = dict(options, target=standalone(model), judge=standalone(judge))
                        path, output = root/'config', root/'output'
                        path.write_text(json.dumps(config))
                        label = 'judge' if invalid_judge else ('model' if grouped else 'target')
                        with patch.object(suite, 'inspect_performance', return_value=dict(inputs=[], public_flags=[])), patch.object(
                                suite, 'invoke') as invoke, patch('run_suite.client') as client, self.assertRaisesRegex(
                                ValueError, label + r'\.api_key_env') as error:
                            if grouped:
                                suite.execute(argparse.Namespace(config=path, output=output))
                            else:
                                with patch.object(sys, 'argv', ['eval-suite','--config',str(path),'--output',str(output)]):
                                    worker.main()
                        invoke.assert_not_called()
                        client.assert_not_called()
                        self.assertFalse(output.exists())
                        self.assertNotIn('synthetic-key-body', str(error.exception))

    def test_perf_only_dispatch_is_independent_of_native_accuracy_options(self):
        received = []
        def invoke(cmd, env):
            data = json.loads(Path(cmd[cmd.index('--config') + 1]).read_text())
            received.append((data, env['OPENAI_API_KEY']))
            return 0

        with TemporaryDirectory() as tmp, patch.dict(os.environ, PERF_KEY='perf-only-key'):
            root = Path(tmp)
            path = root/'config'
            model = dict(self.model, api_key_env='PERF_KEY', headers={'X-Tenant':'team-a'})
            for extra in ({}, {'opencompass': {'type':'MissingAccuracyClass', 'key':'ENV'}}):
                path.write_text(json.dumps(dict(model=dict(model, **extra),
                                                execution=dict(perf=dict(stage='single')))))
                with patch.object(suite, 'inspect_performance', return_value=dict(inputs=[], public_flags=[])), patch.object(
                        suite, 'invoke', side_effect=invoke), patch('run_suite.specification', side_effect=AssertionError):
                    self.assertEqual(suite.execute(argparse.Namespace(config=path, output=root/'out')), 0)
        self.assertEqual(received[0], received[1])
        self.assertEqual(received[0][0]['model_headers'], model['headers'])
        self.assertEqual(received[0][1], 'perf-only-key')

    def test_native_preflight_locates_worker_through_installed_cli_symlink(self):
        worker = Path(suite.__file__).resolve().with_name('perf_bench_serve.py')
        with TemporaryDirectory() as tmp:
            entry = Path(tmp)/'vllm-suite'
            entry.symlink_to(Path(suite.__file__).resolve())
            def inspect(command, **kwargs):
                self.assertEqual(Path(command[1]), worker)
                os.write(int(command[2]), b'{"inputs": [], "public_flags": []}')
                return suite.subprocess.CompletedProcess(command, 0)
            with patch.object(suite, '__file__', str(entry)), patch.object(suite.subprocess, 'run', side_effect=inspect):
                self.assertEqual(suite.inspect_performance({}), {'inputs': [], 'public_flags': []})

    def test_stage_defaults_and_verbatim_argv(self):
        conf, data = suite.performance({}, self.model)
        self.assertEqual(conf['stage'], 'all')
        self.assertEqual(conf['requests_per_concurrency'], 10)
        self.assertEqual(conf['overload_concurrency'], [192,256])
        self.assertEqual([p['name'] for p in data['profiles']], ['4k','16k','64k'])
        tokens = ['--seed=1','--seed','42','--header','A=x','B=y']
        conf, data = suite.performance(dict(stage='single',bench=tokens), self.model)
        self.assertEqual(data['bench'][-len(tokens):], tokens)
        self.assertNotIn('A=x', str(suite.redact(dict(execution=dict(perf=conf)))))
        with self.assertRaises(ValueError):
            suite.performance(dict(stage='single', profiles=[]), self.model)

    def test_snapshot_redacts_header_continuations_in_every_profile(self):
        conf, data = suite.performance(dict(bench=['--header', 'Shared=common-secret'],
            profiles=[dict(name=name, bench=['Api-Key=private-' + name, '--seed', '7'])
                      for name in ('first', 'second')]), self.model)
        snapshot = suite.redact(dict(execution=dict(perf=conf)), {'--seed'})['execution']['perf']
        self.assertEqual(snapshot['bench'][-2:], ['--header', '[REDACTED]'])
        for profile in snapshot['profiles']:
            self.assertEqual(profile['bench'], ['[REDACTED]', '--seed', '7'])
        for profile in data['profiles']:
            self.assertEqual(profile['bench'][0], 'Api-Key=private-' + profile['name'])

    def test_preflight_rejects_invalid_headers_and_overlapping_profile_inputs_before_mkdir(self):
        from types import SimpleNamespace
        from perf_bench_serve import inspect_workloads
        from test_perf_bench_serve import register

        def add_cli_args(parser):
            register(parser)
            parser.add_argument('--tokenizer')

        modules = {'vllm.utils.argparse_utils': SimpleNamespace(FlexibleArgumentParser=argparse.ArgumentParser),
                   'vllm.benchmarks': SimpleNamespace(serve=SimpleNamespace(add_cli_args=add_cli_args))}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), patch.object(
                suite, 'inspect_performance', side_effect=inspect_workloads):
            root = Path(tmp)
            config = root/'conf.yaml'
            data = root/'tokenizer'
            data.mkdir()
            cases = [
                (dict(stage='single', bench=['--header', '--X-Key=private']), root/'bad', 'Invalid benchmark argument'),
                (dict(stage='connectivity', bench=['--tokenizer'],
                      profiles=[dict(name='test', bench=[str(data)])]), data, 'overlaps input'),
            ]
            for perf, output, message in cases:
                config.write_text(json.dumps(dict(model=self.model, execution=dict(perf=perf))))
                with self.subTest(perf=perf), self.assertRaisesRegex(ValueError, message):
                    suite.execute(argparse.Namespace(config=config, output=output))
            self.assertFalse((root/'bad').exists())
            self.assertEqual(list(data.iterdir()), [])
            conf, _ = suite.performance(dict(bench=['--random_output_len=7']), self.model)
            self.assertTrue(all('--random-output-len' not in p['bench'] for p in conf['profiles']))

    def test_random_length_precedence_per_profile(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--random-input-len', type=int)
        parser.add_argument('--random-output-len', type=int)

        def lengths(config):
            _, data = suite.performance(config, self.model)
            result = []
            for profile in data['profiles']:
                args, _ = parser.parse_known_args(data['bench'] + profile['bench'])
                result.append((args.random_input_len, args.random_output_len))
            return result

        self.assertEqual(lengths({}), [(4096, 1536), (16384, 1536), (65536, 1536)])
        for tokens in (['--random-output-len', '128'], ['--random-output-len=128'],
                       ['--random-output-len=64', '--random-output-len', '128']):
            with self.subTest(tokens=tokens):
                self.assertEqual(lengths({'bench': tokens}), [(4096, 128), (16384, 128), (65536, 128)])
        for tokens in (['--random-input-len', '1024'], ['--input_len=8192'],
                       ['--random-input-len=1024', '--random-output-len=128']):
            with self.subTest(tokens=tokens), self.assertRaisesRegex(ValueError, 'profiles'):
                lengths(dict(bench=tokens))
        config = dict(bench=['--random-input-len=256', '--random-output-len=128'],
                      profiles=[dict(name='inherit'), dict(name='override', bench=['--random-output-len=64'])])
        self.assertEqual(lengths(config), [(256, 128), (256, 64)])

    def test_implicit_profiles_require_effective_random_dataset(self):
        for tokens in (['--dataset-name', 'sharegpt'], ['--dataset-name=random', '--dataset-name=hf']):
            with self.subTest(tokens=tokens):
                with self.assertRaisesRegex(ValueError, 'perf.profiles'):
                    suite.performance(dict(bench=tokens), self.model)
                _, explicit = suite.performance(dict(bench=tokens, profiles=[dict(name='data')]), self.model)
                self.assertEqual(explicit['profiles'], [dict(name='data', bench=[])])
                _, single = suite.performance(dict(stage='single', bench=tokens), self.model)
                self.assertEqual(single['bench'][-len(tokens):], tokens)
        _, data = suite.performance(dict(bench=['--dataset-name=hf', '--dataset-name', 'random']), self.model)
        self.assertEqual([p['name'] for p in data['profiles']], ['4k', '16k', '64k'])

    def test_failure_barrier_and_unique_directories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mapping = root/'map.json'
            samples = root/'ceval'
            samples.mkdir()
            mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval=str(samples)))))
            config = root/'.vllm.conf'
            config.write_text(json.dumps(dict(model=self.model, execution=dict(
                perf={},accuracy=dict(dataset_map='map.json')))))
            args = argparse.Namespace(output=root/'out', config=config)
            with patch.object(suite, 'inspect_performance', return_value=dict(inputs=[], public_flags=[])), patch('compass_runner.load_configs'), patch.object(suite,'invoke',return_value=1) as invoke:
                self.assertEqual(suite.execute(args),1)
                self.assertEqual(suite.execute(args),1)
                self.assertEqual(invoke.call_count,2)
                self.assertEqual(invoke.call_args.args[0][0],'perf-suite')
            runs = list(args.output.iterdir())
            self.assertEqual(len(runs),2)
            for run in runs:
                state = json.loads((run/'summary.json').read_text())
                self.assertEqual(state['phases'], dict(perf='failed',accuracy='not_started'))
                self.assertEqual(state['run_id'], run.name)

    def test_accuracy_headers_resolve_per_role_without_snapshotting_values(self):
        from run_suite import accuracy_headers, failure_details
        with TemporaryDirectory() as tmp, patch.dict('os.environ', TARGET_ROUTE='private-target', JUDGE_ROUTE='private-judge'):
            root = Path(tmp)
            (root/'map.json').write_text(json.dumps(dict(version=1, datasets=dict(halluqa=str(root)))))
            model = suite.role(dict(self.model, headers_env={'X-Route': 'TARGET_ROUTE'}))
            conf, payload, _ = suite.accuracy(dict(datasets=['halluqa'], dataset_map='map.json',
                judge=dict(self.model, headers_env={'X-Route': 'JUDGE_ROUTE'})), model, root)
            _, perf = suite.performance({}, model)
            self.assertEqual(perf['model_headers'], accuracy_headers(payload['target']))
            self.assertEqual(accuracy_headers(payload['target']), {'X-Route': 'private-target'})
            self.assertEqual(accuracy_headers(payload['judge']), {'X-Route': 'private-judge'})
            self.assertNotIn('private-', repr((model, conf, payload)))
            self.assertNotIn('private-', failure_details(ValueError('private-target/private-judge'), payload))
            for invalid in ({'X': 'MISSING_EXAMPLE_HEADER'}, {'X': 'TARGET_ROUTE', 'x': 'JUDGE_ROUTE'},
                            {'X Invalid': 'TARGET_ROUTE'}):
                with self.assertRaises(ValueError):
                    accuracy_headers({'headers_env': invalid})

    def test_missing_one_dataset_reaches_accuracy_worker_only_when_continuing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'map.json').write_text(json.dumps(dict(version=1, datasets=dict(
                ceval='missing', financeiq='.'))))
            value = dict(datasets=['ceval','financeiq'], dataset_map='map.json')
            with patch('compass_runner.load_configs') as loader:
                _, _, snapshot = suite.accuracy(value, self.model, root, before_perf=True)
                loader.assert_not_called()
                self.assertEqual(snapshot['financeiq']['path'], str(root.resolve()))
                self.assertEqual(snapshot['ceval']['error']['type'], 'FileNotFoundError')
                with self.assertRaises(FileNotFoundError):
                    suite.accuracy(dict(value, continue_on_error=False), self.model, root, before_perf=True)

    def test_looping_dataset_does_not_block_healthy_dataset(self):
        import os
        import run_suite as worker
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp).resolve()
            data = root/'healthy'
            data.mkdir()
            loop = root/'loop'
            loop.symlink_to(loop)
            mapping = root/'map.json'
            mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval='loop', financeiq='healthy'))))
            model = dict(self.model, api_key='demo')
            options = dict(datasets=['ceval','financeiq'], dataset_map=str(mapping))
            config = root/'config.yaml'
            config.write_text(json.dumps(dict(model=model, execution=dict(accuracy=options))))
            def invoke(cmd, env):
                with patch.object(sys, 'argv', cmd):
                    return worker.main()
            score = dict(dataset='financeiq/A', metric='accuracy', value=0, source='financeiq/A/metrics.json',
                         scored=2, expected=2, coverage=1, unit='samples', score_status='complete')
            for grouped in (False, True):
                with self.subTest(grouped=grouped):
                    out = root/str(grouped)
                    with patch('compass_runner.prepare', return_value=[]), patch(
                            'compass_runner.execute', return_value=[score]) as execute:
                        if grouped:
                            with patch.object(suite, 'invoke', side_effect=invoke):
                                code = suite.execute(argparse.Namespace(output=out, config=config))
                            summary, = out.glob('*/accuracy/summary.json')
                        else:
                            role = dict(model='default', base_url=model['base_url'], api_key='demo')
                            standalone = root/'eval.json'
                            standalone.write_text(json.dumps(dict(options, target=role, judge=role)))
                            code = invoke(['eval-suite','--output',str(out),'--config',str(standalone)], {})
                            summary, = out.glob('*/summary.json')
                    results = json.loads(summary.read_bytes())['accuracy_results']
                    self.assertEqual(results['ceval']['scores'], [])
                    self.assertEqual(results['financeiq'], dict(status='complete', scores=[
                        dict(subset='A', metric='accuracy', value=0, scored=2, expected=2,
                             unit='samples', score_status='complete')]))
                    if grouped:
                        parent = json.loads((summary.parents[1]/'summary.json').read_bytes())
                        self.assertEqual(parent['accuracy_results'], results)
                    self.assertEqual(code, 1)
                    self.assertEqual(execute.call_count, 1)
                    self.assertEqual(execute.call_args.args[0], 'financeiq')
                    report = json.loads(summary.read_text())
                    self.assertEqual(report['status']['financeiq'], 'complete')
                    self.assertTrue(report['status']['ceval'].startswith('failed'))
                    self.assertIn(str(loop), report['errors'][0]['detail'])
                    self.assertEqual(report['setup']['dataset_paths'], {'financeiq': str(data)})

    def test_missing_input_protects_physical_parent_before_output_creation(self):
        import run_suite as worker
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            real = root/'real'
            real.mkdir()
            (root/'alias').symlink_to(real)
            mapping = root/'map.json'
            mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval='alias/missing'))))
            out = real/'missing'/'out'
            options = dict(dataset_map=str(mapping), datasets=['ceval'])
            config = root/'config'
            role = dict(model='mock', base_url='http://localhost/v1', api_key='mock')
            config.write_text(json.dumps(dict(options, target=role, judge=role)))
            with patch.object(sys, 'argv', ['eval-suite','--output',str(out),'--config',str(config)]):
                with self.assertRaisesRegex(ValueError, 'overlaps input'):
                    worker.main()
            self.assertFalse(out.parent.exists())
            config.write_text(json.dumps(dict(model=self.model, execution=dict(accuracy=options))))
            with self.assertRaisesRegex(ValueError, 'overlaps input'):
                suite.execute(argparse.Namespace(config=config, output=out))
            self.assertFalse(out.parent.exists())

    def test_replaying_archives_cannot_expand_the_dataset_selection(self):
        import run_suite as worker

        with TemporaryDirectory() as tmp, patch.dict(os.environ, REPLAY_KEY='test'):
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            mapping = root/'map.json'
            mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval='data', financeiq='data'))))
            model = dict(self.model, api_key_env='REPLAY_KEY')
            role = dict(model=model['name'], base_url=model['base_url'], api_key_env='REPLAY_KEY')

            def invoke(cmd, env):
                with patch.object(sys, 'argv', cmd):
                    return worker.main()

            for grouped in (False, True):
                for names in (['ceval','financeiq'], ['ceval']):
                    with self.subTest(grouped=grouped, names=names):
                        base = root/f'{grouped}-{len(names)}'
                        config = root/'config'
                        accuracy = dict(datasets=names, options=dict(ceval=dict(limit=-1), financeiq=dict(limit=1)),
                                        dataset_map=str(mapping))
                        cfg = dict(model=model, execution=dict(accuracy=accuracy)) if grouped else dict(
                            accuracy, target=role, judge=role)
                        config.write_text(json.dumps(cfg))
                        def run(path, output):
                            if grouped:
                                return suite.execute(argparse.Namespace(config=path, output=output))
                            return invoke(['eval-suite','--config',str(path),'--output',str(output)], {})
                        with patch.object(suite,'invoke',side_effect=invoke), patch(
                                'compass_runner.prepare',return_value=[]), patch('compass_runner.execute',return_value=[]) as execute:
                            self.assertEqual(run(config, base/'first'), 1)
                            run_dir, = (base/'first').iterdir()
                            first = run_dir/'accuracy' if grouped else run_dir
                            original = json.loads((first/'summary.json').read_text())
                            self.assertEqual(original['setup']['stages'], names)
                            self.assertEqual(original['errors'][0]['dataset'], 'ceval')
                            archive = run_dir/('effective-config.yaml' if grouped else 'config.json')
                            saved = (suite.yaml.safe_load(archive.read_text())['execution']['accuracy'] if grouped
                                     else json.loads(archive.read_text()))
                            self.assertEqual(saved['datasets'], names[1:])
                            execute.reset_mock()
                            if names[1:]:
                                self.assertEqual(run(archive, base/'second'), 0)
                                self.assertEqual([c.args[0] for c in execute.call_args_list], ['financeiq'])
                                self.assertEqual(saved['options']['financeiq'], {'limit':1})
                            else:
                                with self.assertRaisesRegex(ValueError, 'nonempty list'):
                                    run(archive, base/'second')
                                execute.assert_not_called()

    def test_invalid_dataset_options_are_excluded_before_shared_serialization(self):
        from datetime import date
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'map.json').write_text(json.dumps(dict(version=1, datasets=dict(ceval='.', financeiq='.'))))
            valid = dict(limit=1)
            for invalid, field in [(dict(limit=float('nan')), 'limit'), (dict(limit=date.today()), 'limit'),
                                   (dict(subsets=[{}]), 'subsets'), ([], 'options')]:
                with self.subTest(field=field, invalid=invalid):
                    options = dict(ceval=invalid, financeiq=valid)
                    conf, payload, plan = suite.accuracy(dict(datasets=['ceval','financeiq'],
                        dataset_map='map.json', options=options), self.model, root)
                    self.assertEqual(plan['ceval']['error']['field'], field)
                    for obj in (conf, payload):
                        self.assertEqual(obj['options'], {'financeiq': valid})
                        json.dumps(obj, allow_nan=False)

    @unittest.skipUnless(sys.platform.startswith('linux') and os.geteuid() == 0,
                         'requires Linux with independent reader identities')
    def test_new_accuracy_outputs_are_private_for_both_entries(self):
        import subprocess
        import run_suite as worker
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o755)
            source = root/'input'
            source.write_text('demo')
            mapping = root/'map.json'
            mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval='input'))))
            role = dict(model='mock', base_url='http://localhost/v1', api_key='mock')
            config = root/'config'
            def invoke(cmd, env):
                with patch.object(sys, 'argv', cmd):
                    return worker.main()
            def snapshot(*args):
                source.chmod(0o600)
                return {}
            def prepare(*args):
                return [dict(config={'abbr':'private'}, ids=[0], prompts=[[source.read_text()]], references=['A'])]
            reader = ['setpriv','--reuid=65534','--regid=65534','--clear-groups','cat']
            for grouped in (False, True):
                source.chmod(0o644)
                self.assertEqual(subprocess.check_output(reader+[str(source)]), b'demo')
                out = root/str(grouped)
                out.mkdir(mode=0o755)
                with self.subTest(grouped=grouped), patch.object(worker,'setup_snapshot',side_effect=snapshot), \
                     patch('compass_runner.prepare',side_effect=prepare), patch('compass_runner.execute',return_value=[]):
                    if grouped:
                        config.write_text(json.dumps(dict(model=dict(self.model,api_key='mock'),
                            execution=dict(accuracy=dict(dataset_map=str(mapping))))))
                        with patch.object(suite,'invoke',side_effect=invoke):
                            self.assertEqual(suite.execute(argparse.Namespace(output=out,config=config)), 0)
                    else:
                        config.write_text(json.dumps(dict(datasets=['ceval'],dataset_map=str(mapping),
                                                          target=role,judge=role)))
                        self.assertEqual(invoke(['eval-suite','--output',str(out),'--config',str(config)],{}), 0)
                    run, = out.rglob('inputs')
                    self.assertEqual(run.parent.stat().st_mode & 0o777, 0o700)
                    sample, = run.rglob('*.jsonl')
                    self.assertIn('demo', sample.read_text())
                    denied = subprocess.run(reader+[str(sample)], capture_output=True)
                    self.assertNotEqual(denied.returncode, 0)
                    self.assertIn(b'Permission denied', denied.stderr)

    def test_inline_credentials_resolve_and_redact(self):
        from run_suite import accuracy_headers, api_key, failure_details, public_role
        model = suite.role(dict(self.model, api_key='private-key-target', headers={'X-Route': 'private-route'}))
        judge = suite.role(dict(self.model, api_key='private-key', headers={'X-Route': 'judge-route'}), judge=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'map.json').write_text(json.dumps(dict(version=1, datasets=dict(halluqa=str(root)))))
            conf, payload, _ = suite.accuracy(dict(datasets=['halluqa'], dataset_map='map.json', judge=judge), model, root)
        self.assertEqual(api_key(payload['target']), 'private-key-target')
        self.assertEqual(accuracy_headers(payload['judge']), {'X-Route': 'judge-route'})
        safe = suite.redact(dict(model=model, execution=dict(accuracy=conf)))
        self.assertEqual(safe['model'], public_role(model))
        self.assertEqual(safe['execution']['accuracy']['judge']['headers']['X-Route'], '[REDACTED]')
        for secret in ('private-key', 'private-route', 'judge-route'):
            self.assertNotIn(secret, str(safe))
            self.assertNotIn(secret, failure_details(ValueError(secret), payload))
        with self.assertRaises(ValueError):
            api_key(dict(model, api_key_env='ANOTHER_KEY'))
        with self.assertRaises(ValueError):
            accuracy_headers(dict(model, headers_env={'x-route': 'ANOTHER_ROUTE'}))

    def test_missing_judge_rejected_before_execution(self):
        with self.assertRaisesRegex(ValueError, 'accuracy.judge'):
            suite.accuracy(dict(datasets=['followbench']), self.model, Path.cwd())

    def test_seed_and_partial_slo_keep_defaults_on_custom_prefix(self):
        for suffix in ('', '/v1', '/gateway/', '/gateway/v1'):
            with self.subTest(suffix=suffix):
                url = 'http://localhost:8000' + suffix
                conf, payload = suite.performance(dict(bench=['--seed','7'], slo={'ttft_ms':500}),
                                                  dict(self.model, base_url=url))
                args = connection_argv(payload['model_api_url'], payload['bench'])
                self.assertEqual(args[-2:], ['--seed','7'])
                self.assertEqual(args[args.index('--backend') + 1], 'openai-chat')
                self.assertEqual(args[args.index('--base-url')+1] + args[args.index('--endpoint')+1],
                                 url.rstrip('/') + '/chat/completions')
                self.assertEqual(conf['slo'], {'ttft_ms':500, 'tpot_ms':50})

    def test_malformed_yaml_diagnostic_omits_inline_credentials(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'.vllm.conf'
            for value in ('"marker-secret" stray', '!!int marker-secret'):
                path.write_text(f'model:\n  api_key: {value}\n')
                error = StringIO()
                with patch.object(sys, 'argv', ['suite', '--config', str(path)]), redirect_stderr(error):
                    self.assertEqual(suite.main(), 1)
                self.assertRegex(error.getvalue(), r'invalid YAML .*line 2, column [0-9]+')
                self.assertNotIn('marker-secret', error.getvalue())

    def test_duplicate_yaml_keys_rejected_with_line(self):
        for text, line in [('execution: {}\nexecution: {}',2),
                           ('execution:\n  perf: {}\n  perf: {}',3)]:
            with self.assertRaisesRegex(ValueError, f'Duplicate YAML key .*line {line}'):
                suite.yaml.load(text, Loader=suite.ConfigLoader)

    def test_accuracy_uses_launch_snapshot_after_map_and_alias_rotate(self):
        from dataset_mapping import read_mapping
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            a, b, alias = (root/k for k in ('v1','v2','current'))
            a.mkdir()
            b.mkdir()
            alias.symlink_to(a)
            mapping = root/'map.json'
            mapping.write_text(json.dumps(dict(version=1, datasets={'ceval':'current'})))
            config = root/'.vllm.conf'
            config.write_text(json.dumps(dict(model=self.model, execution=dict(
                perf={}, accuracy=dict(dataset_map='map.json')))))
            def invoke(cmd, env):
                if cmd[0] == 'perf-suite':
                    alias.unlink()
                    alias.symlink_to(b)
                    mapping.write_text(json.dumps(dict(version=1, datasets={'ceval':'v2'})))
                else:
                    data = json.loads(Path(cmd[cmd.index('--config')+1]).read_text())
                    path = Path(data['dataset_map'])
                    self.assertEqual(path.parent.name, cmd[cmd.index('--group-id')+1])
                    self.assertEqual(read_mapping(path), {'ceval':a})
                    folder = path.parent/'accuracy'
                    folder.mkdir()
                    (folder/'summary.json').write_text(json.dumps(dict(overall_status='complete',
                        status=dict(ceval='complete'), metrics=[])))
                return 0
            with patch.object(suite, 'inspect_performance', return_value=dict(inputs=[], public_flags=[])), patch('compass_runner.load_configs'), patch.object(suite,'invoke',side_effect=invoke):
                self.assertEqual(suite.execute(argparse.Namespace(output=root/'out', config=config)), 0)

    def test_connection_and_detail_flags_are_resolved_per_workload(self):
        conf, data = suite.performance(dict(profiles=[
            dict(name='standard'), dict(name='other', bench=['--port=8123', '--save-detailed'])
        ]), dict(self.model, base_url='http://example/gateway/v1'))
        common = data['bench']
        default = connection_argv(data['model_api_url'], common)
        other = connection_argv(data['model_api_url'], common + conf['profiles'][1]['bench'])
        self.assertIn('--base-url', default)
        self.assertNotIn('--save-detailed', default)
        self.assertNotIn('--base-url', other)
        self.assertIn('/gateway/v1/chat/completions', other)
        self.assertIn('--save-detailed', other)
        with self.assertRaisesRegex(ValueError, 'either --base-url'):
            connection_argv(data['model_api_url'], common + ['--base-url=http://a', '--host', 'b'])
