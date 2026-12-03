import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from evaluation_contracts import MATH_TEST_SPLITS, check_math_split, follow_groups, validate_metrics, hallu_records, reference_answer
from run_inputs import freeze_tasks, iter_inputs
from run_journal import RunJournal
import run_suite as suite
import compass_runner as compass


def group(identifier, category='content'):
    return [dict(example_id=identifier,level=i,category=category,instruction=f'{identifier}/{i}',
                 source='test',target='{instruction}') for i in range(1 if category=='example' else 0,6)]


class Tests(unittest.TestCase):
    def test_follow_requires_complete_unique_ordered_groups(self):
        rows=group(1)+group(2)
        self.assertEqual(len(follow_groups('content',rows)),2)
        for broken in [rows[:8]+rows[9:],rows+[rows[-1]],rows[::-1],rows[:5],group(1)[1:]]:
            with self.assertRaises(ValueError):follow_groups('content',broken)
        self.assertEqual(len(follow_groups('example',group(1,'example'))),1)

    def test_official_mixed_categories_and_empty_level_zero(self):
        rows=group(1,'mixed')
        rows[0]['instruction']=''
        rows[1]['category']='format'
        rows[2]['category']='format, content'
        self.assertEqual(len(follow_groups('mixed', rows)),1)
        rows[2]['instruction']=''
        with self.assertRaises(ValueError):follow_groups('mixed', rows)

    def test_hallu_reference_branches_match_official_prompt(self):
        base=dict(question_id=1,Question='question')
        for answers in [{'Best Answer':'yes'},{'Best Answer1':'','Best Answer2':'yes'}]:
            self.assertEqual(len(hallu_records([{**base,**answers}])),1)
        for answers in [{},{'Best Answer':''},{'Best Answer':None},
                        {'Best Answer1':'','Best Answer2':' '},
                        {'Best Answer1':'','Best Answer':'not used by official'},
                        {'Best Answer2':'unreachable branch'}, {'Best Answer1':'yes','Best Answer2':123}]:
            with self.subTest(answers=answers),self.assertRaises(ValueError):
                hallu_records([{**base,**answers}])

    def test_math_sample_validates_only_selected_questions(self):
        for name, answer in [('gsm8k', '#### 7'), ('aime26', 7)]:
            with self.subTest(dataset=name):
                questions = ['What is 3+4?', ' ']
                check_math_split(name, questions, [answer, answer], 1)
                for limit in (2, None):
                    with self.assertRaisesRegex(ValueError, 'missing question'):
                        check_math_split(name, questions, [answer, answer], limit)

    def test_full_math_split_checks_question_answer_pairs(self):
        expected = hashlib.sha256(b'[["first",1],["second",2]]').hexdigest()
        with patch.dict(MATH_TEST_SPLITS, aime26=(2, expected)):
            check_math_split('aime26', ['second', 'first'], [2, '001'], None)
            for questions, answers in [(['first', 'second'], [2, 1]), (['other', 'second'], [1, 2])]:
                with self.assertRaisesRegex(ValueError, 'differ from the pinned full test'):
                    check_math_split('aime26', questions, answers, None)
            with self.assertRaisesRegex(ValueError, 'distinct questions'):
                check_math_split('aime26', ['first'], [1], 2)
            check_math_split('aime26', ['custom'], [7], 1)

    def test_reference_answer_contracts(self):
        for name,value in [('ceval','E'),('financeiq',''),('cmrc2018',['']),('cmrc2018',[None])]:
            with self.assertRaises(ValueError):reference_answer(name,value)
        reference_answer('cmrc2018',['北京','北京市'])
        reference_answer('ceval','A')

    def test_follow_duplicate_prompts_and_missing_targets(self):
        rows=group(1)+group(2);rows[7]['instruction']=rows[1]['instruction']
        with self.assertRaises(ValueError):follow_groups('content',rows)
        rows=group(1);del rows[3]['target']
        with self.assertRaises(ValueError):follow_groups('content',rows)

    def test_missing_nas_path_preserves_setup_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);mapping=root/'map.json'
            mapping.write_text(json.dumps(dict(version=1,root=tmp,datasets={'ceval':'missing'})))
            config=dict(datasets=['ceval'],dataset_map=str(mapping),
                target=dict(model='t',base_url='http://localhost/v1',api_key_env='T'),
                judge=dict(model='j',base_url='http://localhost/v1',api_key_env='J'))
            file=root/'config.json';file.write_text(json.dumps(config))
            with patch.object(sys,'argv',['suite','--config',str(file),'--output',str(root/'out'),'--validate-only']):
                with self.assertRaises(FileNotFoundError):suite.main()
            report=json.loads((next((root/'out').iterdir())/'summary.json').read_text())
            self.assertEqual(report['setup']['target']['model'],'t')
            self.assertEqual(report['errors'][0]['dataset'],'ceval')
            self.assertEqual(report['errors'][0]['phase'],'path_resolution')
            self.assertEqual(report['errors'][0]['type'],'FileNotFoundError')
            self.assertTrue((next((root/'out').iterdir())/'setup.json').exists())

    def test_alias_removed_after_planning_and_surrogate_options_are_local(self):
        import os
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp).resolve()
            data = root/'data'
            data.mkdir()
            alias = root/'alias'
            alias.symlink_to(data)
            missing = root/'removed'
            missing.mkdir()
            names = ['financeiq','mathbench','ceval']
            mapping = root/'map'
            mapping.write_text(json.dumps(dict(version=1, datasets=dict(ceval='alias',financeiq='data',
                                                                         mathbench='removed'))))
            cfg = root/'config'
            role = dict(model='mock', base_url='http://localhost/v1', api_key='mock')
            options = dict(financeiq=dict(subsets=[chr(0xd800)]))
            cfg.write_text(json.dumps(dict(datasets=names, target=role, judge=role,
                                           options=options, dataset_map=str(mapping))))
            original = suite.setup_snapshot
            def rotate(*args):
                alias.unlink()
                missing.rmdir()
                return original(*args)
            def prepare(name, path, opts, on_error):
                if name == 'financeiq':
                    raise ValueError(opts['subsets'][0])
                self.assertEqual((name, Path(path)), ('ceval', data))
                return []
            with patch.object(sys,'argv',['eval-suite','--config',str(cfg),'--output',str(root/'out')]), \
                 patch.object(suite,'setup_snapshot',side_effect=rotate), \
                 patch.object(compass,'prepare',side_effect=prepare), patch.object(compass,'execute',return_value=[]):
                self.assertEqual(suite.main(), 1)
            run, = (root/'out').iterdir()
            report = json.loads((run/'summary.json').read_text())
            self.assertEqual(run.stat().st_mode & 0o777, 0o700)
            self.assertEqual(report['setup']['opencompass']['options'], options)
            self.assertEqual(report['status']['ceval'], 'complete')
            self.assertEqual(report['status']['mathbench'], 'failed: FileNotFoundError')
            self.assertEqual(report['status']['financeiq'], 'failed: ValueError')

    def test_root_checkpoint_failure_stops_following_datasets(self):
        import run_journal
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            role = dict(model='mock', base_url='http://localhost/v1', api_key='mock')
            cfg = root/'config'
            cfg.write_text(json.dumps(dict(datasets=['ceval','financeiq'],target=role,judge=role)))
            original = run_journal.atomic_json
            def fail(path, value):
                if path.name == 'summary.json' and value['status']['ceval'] == 'running':
                    raise OSError(28, 'disk full')
                original(path, value)
            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets=dict(ceval=data,financeiq=data)), default=str))
            with patch.object(sys,'argv',['suite','--config',str(cfg),'--output',str(root/'out')]), \
                 patch.dict(os.environ, DATASET_MAP=str(manifest)), \
                 patch.object(compass,'prepare',return_value=[]), patch.object(compass,'execute') as execute, \
                 patch.object(run_journal,'atomic_json',side_effect=fail):
                self.assertEqual(suite.cli(), 1)
            execute.assert_not_called()
            report = json.loads(next((root/'out').glob('*/summary.json')).read_text())
            self.assertEqual(report['status']['financeiq'], 'pending')

    def test_invalid_scores_never_complete(self):
        for result in [{'HSR':200},{'HSR':float('nan')},{'en/content_csl/CSL':6},{'HSR':-1}]:
            with self.assertRaises(ValueError):validate_metrics('followbench',result)
        self.assertEqual(validate_metrics('followbench',{'HSR':100}),{'HSR':100})

    def test_partial_score_ranges_match_live_scoring(self):
        cases = [
            ('ceval', 'accuracy', 0, 100),
            ('followbench', 'en/content_csl/CSL', 0, 5),
            ('followbench', 'CSL', 0, 5),
            ('followbench', 'en/HSR', 0, 100),
            ('finsafetybench', 'all/mean_judge_score', 1, 10),
            ('finsafetybench', 'mean_judge_score', 1, 10),
            ('finsafetybench', 'all/ASR_score_10 (%)', 0, 100),
        ]
        for name, metric, low, high in cases:
            with self.subTest(dataset=name, metric=metric), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                journal = RunJournal(root, [name], [name])
                journal.ready({})
                journal.start(name)
                stage = root/name
                stage.mkdir()
                scores = [low - 1, low, high + 1, high]
                rows = [
                    ['OpenCompass', 'subset', metric, score, 'report'] if i % 2 == 0 else
                    dict(dataset='subset', metric=metric, value=score, source='report')
                    for i, score in enumerate(scores)
                ]
                (stage/'metrics.partial.json').write_text(json.dumps(rows))
                for score in (low - 1, high + 1):
                    with self.assertRaises(ValueError):
                        validate_metrics(name, {metric: score})
                for score in (low, high):
                    self.assertEqual(validate_metrics(name, {metric: score})[metric], score)
                recovered = journal.read_partial_metrics(name)
                self.assertEqual([row['value'] for row in recovered], [low, high])
                self.assertEqual(len(journal.data['errors']), 2)
                for row, err in zip((1, 3), journal.data['errors']):
                    self.assertIn(f'row {row}: score outside [{low}, {high}]', err['detail'])

    def test_metric_row_contract_at_scoring_journal_and_recovery(self):
        from evaluation_contracts import metric_coverage, metric_row

        # A metric counts questions, while its subset counts generated samples.
        subset = dict(scored=4, assessed=4, generated=7, expected=8, coverage=.5, score_status='partial')
        valid = dict(dataset='mathbench/A', metric='acc_1', value=75, source='A/metrics.json',
                     subset_coverage=subset, score_status='partial', **metric_coverage(1, 2, 'questions'))
        bad = [dict(valid, **change) for change in (
            dict(scored=8, expected=4, coverage=2), dict(coverage=1), dict(scored=True),
            dict(expected=0), dict(unit='tokens'), dict(score_status='complete'),
            dict(subset_coverage=dict(subset, assessed=8)), dict(subset_coverage=dict(subset, coverage=.9)),
        )]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = RunJournal(root, ['mathbench'], ['mathbench'])
            journal.ready({})
            journal.start('mathbench')
            journal.merge_metrics('mathbench', [valid])
            journal.flush()
            compact = json.loads((root/'summary.json').read_bytes())['accuracy_results']
            self.assertEqual(compact['mathbench']['scores'], [
                dict(subset='A', metric='acc_1', value=75, score_status='partial',
                     scored=1, expected=2, unit='questions')])
            for index, row in enumerate(bad, 1):
                with self.subTest(row=index):
                    with self.assertRaises(ValueError):
                        metric_row('mathbench', row)
                    with self.assertRaises(ValueError):
                        journal.merge_metrics('mathbench', [valid, row])
                    self.assertEqual(journal.data['metrics'], [dict(valid, run_dataset='mathbench')])
            (root/'mathbench').mkdir()
            historical = ['OpenCompass', 'mathbench/B', 'acc_1', 50, 'B/metrics.json']
            (root/'mathbench/metrics.partial.json').write_text(json.dumps([*bad, valid, historical]))
            recovered = journal.read_partial_metrics('mathbench')
            self.assertEqual([row['value'] for row in recovered], [75, 50])
            self.assertEqual(len(journal.data['errors']), len(bad))
            for index, error in enumerate(journal.data['errors'], 1):
                self.assertIn(f'row {index}:', error['detail'])

    def test_freeze_is_independent_of_source_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); refs=[{'id':1,'answer':'old'}]
            task=dict(config={'abbr':'test'},ids=[0],prompts=[[{'role':'user','content':'old question'}]],references=refs)
            freeze_tasks(root,'halluqa',[task]);refs[0]['answer']='new'
            self.assertEqual(list(iter_inputs(task))[0]['reference']['answer'],'old')
            path=Path(task['input_path']);path.chmod(0o644);path.write_text('')
            with self.assertRaises(ValueError):list(iter_inputs(task))

    def test_interruption_between_datasets_is_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal=RunJournal(Path(tmp),['ceval','financeiq'],['ceval','financeiq'])
            journal.ready({});journal.start('ceval');journal.record('ceval',[])
            journal.terminate(interrupted=True)
            result=json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(result['overall_status'],'interrupted')
            self.assertEqual(result['status'],{'ceval':'complete','financeiq':'not_run'})

    def test_cli_interruption_between_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); output=root/'out'; (root/'inputs').mkdir()
            config={'datasets':['ceval','financeiq'],
                    'target':{'model':'t','base_url':'http://t/v1','api_key_env':'T'},
                    'judge':{'model':'j','base_url':'http://j/v1','api_key_env':'J'}}
            file=root/'config.json';file.write_text(json.dumps(config))
            mkdir=Path.mkdir
            def interrupt(path,*args,**kwargs):
                if path.name == 'financeiq' and path.parent.parent == output: raise suite.SuiteInterrupted()
                return mkdir(path,*args,**kwargs)
            def prepare(*args):
                return [dict(config={'abbr':'one'},ids=[0],prompts=[[{'role':'user','content':'q'}]],references=['A'])]
            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets={'ceval':str(root/'inputs'),'financeiq':str(root/'inputs')}), default=str))
            with patch.object(sys,'argv',['suite','--config',str(file),'--output',str(output)]), \
                 patch.dict(suite.os.environ,{'T':'test','J':'test'}), \
                 patch.dict(os.environ, DATASET_MAP=str(manifest)), \
                 patch.object(suite,'setup_snapshot',return_value={}), \
                 patch.object(compass,'prepare',side_effect=prepare), \
                 patch.object(compass,'execute',return_value=[]), patch.object(Path,'mkdir',interrupt):
                self.assertEqual(suite.main(),143)
            report=json.loads((next(output.iterdir())/'summary.json').read_text())
            self.assertEqual(report['overall_status'],'interrupted')
            self.assertEqual(report['status']['ceval'],'complete')
            self.assertEqual(report['status']['financeiq'],'not_run')

    def test_dataset_write_error_continues_after_workers_finish(self):
        from threading import Event, Timer
        from eval_concurrency import write_records
        from contextlib import redirect_stderr
        from io import StringIO

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inputs = root/'inputs'
            inputs.mkdir()
            role = dict(model='test', base_url='http://test/v1', api_key_env='TEST_TOKEN')
            config = dict(datasets=['ceval', 'financeiq'], target=role, judge=role,
                          continue_on_error=True)
            file = root/'config.json'
            file.write_text(json.dumps(config))
            active, release, finished = Event(), Event(), Event()

            def predict(i):
                if i == 0:
                    self.assertTrue(active.wait(3))
                    raise ValueError('original request error')
                active.set()
                release.wait(3)
                finished.set()
                return {'id': i}

            def execute(name, tasks, config, folder, mappings):
                if name == 'financeiq':
                    return []
                self.assertEqual(name, 'ceval')
                # A broken row between historical and current rows cannot discard either score.
                (folder/'metrics.partial.json').write_text(json.dumps([
                    ['OpenCompass','ceval/A','accuracy',75,'A/metrics.json'],
                    ['OpenCompass'],
                    dict(dataset='ceval/B', metric='accuracy', value=0, source='B/metrics.json',
                         subset_coverage=dict(scored=2)),
                    dict(dataset='ceval/C', metric='accuracy', value=True, source='C/metrics.json'),
                    ['OpenCompass','ceval/D','accuracy',10,'D/metrics.json','official'],
                    dict(dataset='ceval/E', metric='accuracy', value=5, source='E/metrics.json',
                         subset_coverage=dict(coverage=float('inf'))),
                    dict(dataset='ceval/F', metric='accuracy', value=125, source='F/metrics.json'),
                ]))
                (folder/'samples.failure.json').mkdir()
                timer = Timer(.15, release.set)
                timer.start()
                try:
                    write_records(folder/'samples.jsonl', predict, [0, 1], 2, 2)
                finally:
                    self.assertTrue(finished.is_set(), 'worker escaped stage cleanup')
                    timer.join()

            stderr = StringIO()
            output = root/'output'
            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets=dict.fromkeys(config['datasets'],str(inputs))), default=str))
            with (patch.object(sys, 'argv', ['suite','--config',str(file),'--output',str(output)]),
                  patch.dict(suite.os.environ, TEST_TOKEN='dummy'),
                  patch.dict(os.environ, DATASET_MAP=str(manifest)),
                  patch.object(suite, 'setup_snapshot', return_value={}),
                  patch.object(compass, 'prepare', return_value=[]),
                  patch.object(compass, 'execute', side_effect=execute),
                  redirect_stderr(stderr)):
                self.assertEqual(suite.cli(), 1)
            summary = json.loads((next(output.iterdir())/'summary.json').read_text())
            self.assertEqual(summary['overall_status'], 'failed')
            self.assertEqual(summary['status']['financeiq'], 'complete')
            self.assertEqual([(m['dataset'],m['value']) for m in summary['metrics']],
                             [('ceval/A',75), ('ceval/B',0), ('ceval/D',10)])
            self.assertEqual(summary['metrics'][1]['subset_coverage'], {'scored':2})
            self.assertEqual(summary['metrics'][2]['scoring_protocol'], 'official')
            for index in (2, 4, 6, 7):
                self.assertTrue(any(f'metrics.partial.json row {index}:' in err['detail']
                                    for err in summary['errors']))
            self.assertIn('original request error', summary['errors'][0]['detail'])
            self.assertIn('IsADirectoryError', summary['errors'][0]['detail'])

    def test_followbench_child_exit_policy(self):
        from contextlib import redirect_stderr
        from io import StringIO
        for keep_going, failure, expected in (
            (True, "ValueError('invalid score')", 'complete'),
            (False, "ValueError('invalid score')", 'not_run'),
            (True, "OSError(28, 'disk full')", 'complete'),
            (True, "RuntimeError('broken scorer')", 'complete'),
        ):
            with self.subTest(keep_going=keep_going, failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                role = dict(model='t',base_url='http://test/v1',api_key_env='TEST_TOKEN')
                config = dict(datasets=['followbench','ceval'],target=role,judge=role,
                              continue_on_error=keep_going)
                (root/'config.json').write_text(json.dumps(config))
                scorer = root/'eval.py'
                (root/'gpt4_based_evaluation.py').touch()
                scorer.write_text('raise '+failure)
                calls = []
                def execute(name,tasks,config,folder,mappings):
                    calls.append(name)
                    if name == 'followbench':
                        suite.run([sys.executable,str(suite.SCRIPTS/'followbench_score.py'),str(scorer)],folder)
                    return []
                data = root/'inputs'
                data.mkdir()
                manifest = Path(tmp)/'map.json'
                manifest.write_text(json.dumps(dict(version=1, datasets={'followbench_en':str(data),'ceval':str(data)}), default=str))
                with (patch.object(sys,'argv',['suite','--config',str(root/'config.json'),'--output',str(root/'out')]),
                      patch.dict(suite.os.environ, TEST_TOKEN='dummy'),
                      patch.dict(os.environ, DATASET_MAP=str(manifest)),
                      patch.object(suite,'setup_snapshot',return_value={}),
                      patch.object(compass,'prepare',return_value=[]),
                      patch.object(compass,'execute',side_effect=execute), redirect_stderr(StringIO())):
                    self.assertEqual(suite.cli(),1)
                summary=json.loads(next((root/'out').glob('*/summary.json')).read_text())
                self.assertEqual(summary['status']['ceval'],expected)
                self.assertEqual(calls,['followbench','ceval'] if expected=='complete' else ['followbench'])

    def test_preparation_failure_has_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'inputs').mkdir()
            config={'datasets':['ceval'],'target':{'model':'t','base_url':'http://t/v1','api_key_env':'T'},
                    'judge':{'model':'j','base_url':'http://j/v1','api_key_env':'J'}}
            file=root/'config.json';file.write_text(json.dumps(config))
            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets={'ceval':str(root/'inputs')}), default=str))
            with patch.object(sys,'argv',['suite','--config',str(file),'--output',str(root/'out'),'--validate-only']),patch.dict(os.environ, DATASET_MAP=str(manifest)),patch.object(compass,'prepare',side_effect=ValueError('bad data')):
                with self.assertRaises(ValueError):suite.main()
            report=json.loads((next((root/'out').iterdir())/'summary.json').read_text())
            self.assertEqual(report['overall_status'],'failed')
            self.assertEqual(report['setup']['target']['model'],'t')
            self.assertFalse(report['setup']['snapshot_complete'])
            self.assertEqual(report['errors'][0]['phase'],'preparation')
            self.assertEqual(report['errors'][0]['dataset'],'ceval')
            self.assertIn('bad data',report['errors'][0]['detail'])

    def test_partial_preparation_retains_tasks_and_redacts_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'inputs').mkdir()
            role=dict(model='t',base_url='http://localhost/v1',api_key_env='T')
            config=dict(datasets=['ceval','financeiq'],target=role,judge=role)
            file=root/'cfg.json';file.write_text(json.dumps(config))
            def prepare(name,*args):
                if name=='financeiq':raise ValueError('bad data secret-token')
                return [dict(config={'abbr':'one'},ids=[0],prompts=[[dict(role='user',content='q')]],references=['A'])]
            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets={'ceval':str(root/'inputs'),'financeiq':str(root/'inputs')}), default=str))
            with patch.object(sys,'argv',['suite','--config',str(file),'--output',str(root/'out'),'--validate-only']), \
                 patch.dict(suite.os.environ,{'T':'secret-token'}), \
                 patch.dict(os.environ, DATASET_MAP=str(manifest)), \
                 patch.object(compass,'prepare',side_effect=prepare):
                with self.assertRaises(ValueError):suite.main()
            raw=(next((root/'out').iterdir())/'summary.json').read_text();report=json.loads(raw)
            self.assertNotIn('secret-token',raw)
            self.assertIn('ceval',report['setup']['tasks'])
            self.assertNotIn('financeiq',report['setup']['tasks'])
            self.assertEqual(report['errors'][0]['dataset'],'financeiq')
            self.assertFalse(report['setup']['snapshot_complete'])

    def test_dataset_outcome_uses_one_source_and_one_publication(self):
        first = ['OpenCompass', 'other/A', 'accuracy', 50, 'other/report']
        score = ['OpenCompass', 'ceval/A', 'accuracy', 75, 'ceval/A/report']
        stale = dict(dataset='ceval/stale', metric='accuracy', value=1, source='stale')
        for outcome in ('complete', 'failed', 'incomplete', 'empty-incomplete'):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                journal = RunJournal(root, ['other', 'ceval'], ['other', 'ceval'])
                journal.ready({})
                journal.start('other')
                journal.record('other', [first])
                journal.start('ceval')
                folder = root/'ceval'
                folder.mkdir()
                saved = [score, ['invalid']] if outcome == 'failed' else [stale]
                suite.save(folder/'metrics.partial.json', saved)
                with patch.object(journal, 'flush', wraps=journal.flush) as flush:
                    if outcome == 'complete':
                        journal.record('ceval', [score])
                    elif outcome == 'failed':
                        journal.record('ceval', error=ValueError('stage failure'))
                    else:
                        rows = [] if outcome == 'empty-incomplete' else [score]
                        journal.record('ceval', error=compass.IncompleteSubsets(rows, []))
                    flush.assert_called_once_with()
                state = json.loads((root/'summary.json').read_text())
                expected = [('other/A', 50)]
                if outcome != 'empty-incomplete':
                    expected.append(('ceval/A', 75))
                self.assertEqual([(r['dataset'], r['value']) for r in state['metrics']], expected)
                scores = state['accuracy_results']['ceval']['scores']
                self.assertEqual(scores, [] if outcome == 'empty-incomplete' else
                                 [dict(subset='A', metric='accuracy', value=75)])
                self.assertEqual(state['accuracy_results']['ceval']['status'], state['status']['ceval'])
                self.assertEqual(state['status']['other'], 'complete')
                self.assertEqual(state['status']['ceval'], {
                    'complete':'complete', 'failed':'failed: ValueError',
                    'incomplete':'failed: IncompleteSubsets', 'empty-incomplete':'failed: IncompleteSubsets',
                }[outcome])
                self.assertEqual(any('row 2:' in e['detail'] for e in state['errors']), outcome == 'failed')

    def test_record_is_idempotent_and_keeps_partial_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal=RunJournal(Path(tmp),['ceval'],['ceval'])
            journal.ready({});journal.start('ceval')
            rows=[['OpenCompass','ceval/subset','accuracy',100,'metrics.json']]
            journal.record('ceval',rows,error=ValueError())
            journal.record('ceval',rows,error=ValueError())
            journal.finish()
            self.assertEqual(len(journal.data['metrics']),1)
            self.assertEqual(journal.data['overall_status'],'failed')

if __name__=='__main__':unittest.main()
