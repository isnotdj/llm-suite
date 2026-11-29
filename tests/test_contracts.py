import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from evaluation_contracts import follow_groups, validate_metrics, hallu_records, reference_answer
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
                suite.save(folder/'metrics.partial.json', [['OpenCompass','ceval/A','accuracy',75,'A/metrics.json']])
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
            self.assertEqual([(m['dataset'],m['value']) for m in summary['metrics']], [('ceval/A',75)])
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
