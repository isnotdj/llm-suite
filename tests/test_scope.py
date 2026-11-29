import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
import run_suite as suite
import compass_runner as compass

class Tests(unittest.TestCase):
    def test_invalid_scope(self):
        for datasets in [[], ['unknown'], ['halluqa','halluqa'], 'halluqa', [1]]:
            with self.assertRaises(ValueError): suite.selected_stages({'datasets':datasets})

    def test_only_selected_paths_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            config={'datasets':['ceval'],'target':{'base_url':'http://t/v1'},'judge':{'base_url':'http://j/v1'}}
            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets={'ceval':tmp,'financeiq':'/missing'}), default=str))
            with patch.dict(os.environ, DATASET_MAP=str(manifest)):
                plan = suite.input_plan(config, None)
            self.assertEqual(list(plan), ['ceval'])
            self.assertEqual(plan['ceval']['path'], str(Path(tmp).resolve()))

    def test_partial_preparation_keeps_sibling_scores_and_plugin_exit_keeps_next_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'inputs'
            data.mkdir()
            role = dict(model='m', base_url='http://mock/v1', api_key='demo')
            names = ['ceval', 'financeiq', 'cmrc2018']
            cfg = root/'config.json'
            cfg.write_text(json.dumps(dict(datasets=names, target=role, judge=role, continue_on_error=True)))

            def prepare(name, path, options, on_error):
                if name == 'ceval':
                    on_error('broken', LookupError('broken subset ' + chr(0xd800)))
                return [dict(config={'abbr':'good'}, ids=[0], prompts=[[{'role':'user','content':'q'}]],
                             references=['A'])]

            def execute(name, tasks, *_):
                if name == 'financeiq':
                    raise SystemExit(0)
                return [['OpenCompass', name+'/good', 'accuracy', 100, 'metrics.json']]

            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets=dict.fromkeys(names,str(data))), default=str))
            with patch.object(sys,'argv',['suite','--config',str(cfg),'--output',str(root/'out')]), \
                 patch.dict(os.environ, DATASET_MAP=str(manifest)), \
                 patch.object(compass,'prepare',side_effect=prepare), patch.object(compass,'execute',side_effect=execute):
                self.assertEqual(suite.main(), 1)
            summary = json.loads(next((root/'out').glob('*/summary.json')).read_text())
            self.assertFalse(summary['setup']['snapshot_complete'])
            self.assertEqual(summary['status']['financeiq'], 'failed: SystemExit')
            self.assertTrue(summary['status']['ceval'].startswith('failed'))
            self.assertEqual(summary['status']['cmrc2018'], 'complete')
            self.assertEqual([m['dataset'] for m in summary['metrics']], ['ceval/good','cmrc2018/good'])
            self.assertIn('Subset: broken', summary['errors'][0]['detail'])
            self.assertIn(r'broken subset \ud800', summary['errors'][0]['detail'])

    def test_serial_execution_continues_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'inputs').mkdir()
            config={'datasets':['halluqa','followbench'],
                    'target':{'model':'t','base_url':'http://t/v1','api_key_env':'T'},
                    'judge':{'model':'j','base_url':'http://j/v1','api_key_env':'J'}}
            cfg=root/'config.json';cfg.write_text(json.dumps(config))
            calls=[]
            def execute(name,*args):
                calls.append(name)
                if name=='halluqa':raise ValueError('test failure')
                return [['OpenCompass','followbench','HSR',50,'raw.json']]
            manifest = Path(tmp)/'map.json'
            manifest.write_text(json.dumps(dict(version=1, datasets={'halluqa':str(root/'inputs'),'followbench_en':str(root/'inputs')}), default=str))
            with patch.dict(os.environ,{'T':'secret-t','J':'secret-j'}), patch.object(sys,'argv',['suite','--config',str(cfg),'--output',str(root/'out')]), patch.dict(os.environ, DATASET_MAP=str(manifest)), patch.object(compass,'prepare',return_value=[]), patch.object(compass,'execute',side_effect=execute):
                self.assertEqual(suite.main(),1)
            self.assertEqual(calls,['halluqa','followbench'])
            text=(next((root/'out').iterdir())/'summary.json').read_text(); result=json.loads(text)
            self.assertEqual(result['overall_status'],'failed')
            self.assertEqual(result['status']['ceval'],'skipped')
            self.assertEqual(result['metrics'][0]['value'],50)
            self.assertNotIn('secret-t',text)
            self.assertIn('setup',result)

if __name__=='__main__':unittest.main()
