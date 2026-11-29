import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from dataset_mapping import read_entries, read_mapping, resolve, working_copy

class Tests(unittest.TestCase):
    def test_absolute_mapping_does_not_require_unused_nas_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base / 'bundled.json'
            data.write_text('[]')
            config = base / 'map.json'
            for root in ('unmounted-nas', str(base / 'unmounted-nas')):
                with self.subTest(root=root):
                    config.write_text(json.dumps({'version':1, 'root':root,
                        'datasets':{'halluqa':str(data), 'ceval':'missing'}}))
                    mappings = read_mapping(config)
                    self.assertEqual(resolve('halluqa', mappings), str(data.resolve()))
                    with self.assertRaises(FileNotFoundError):
                        resolve('ceval', mappings)
                    self.assertFalse((base / 'unmounted-nas').exists())

    def test_lookup_only_checks_requested_entries_and_preserves_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            manifest = root/'map.json'
            datasets = {'ceval': '.', 'financeiq': None}
            def read(name):
                return read_mapping(manifest, names=[name])
            manifest.write_text(json.dumps(dict(version=1, datasets=datasets)))
            with patch.dict(os.environ, DATASET_MAP=str(manifest)):
                cli = Path(__file__).parents[1]/'scripts/dataset_path.py'
                path = subprocess.check_output([sys.executable, str(cli), 'ceval'], text=True)
                self.assertEqual(path.strip(), str(root))
            self.assertEqual(resolve('halluqa', read('halluqa'), root), str(root))
            datasets['halluqa'] = None
            manifest.write_text(json.dumps(dict(version=1, datasets=datasets)))
            with self.assertRaisesRegex(ValueError, 'mapping for halluqa'):
                resolve('halluqa', read('halluqa'), root)
            for invalid in ({'version': True, 'datasets': {}}, {'version': 1, 'datasets': []},
                            {'version': 1, 'root': None, 'datasets': datasets}):
                manifest.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    read('ceval')

    def test_historical_diagnostic_wins_over_configured_path_or_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/'map.json'
            for datasets in ({'halluqa': '.'}, {'halluqa': None}, {}):
                manifest.write_text(json.dumps(dict(version=1, datasets=datasets,
                                                    resolution_errors={'halluqa':'historical failure'})))
                with self.assertRaisesRegex(ValueError, 'historical failure'):
                    read_mapping(manifest)
                entry = read_entries(manifest, names=['halluqa'])['halluqa']
                with self.subTest(datasets=datasets), self.assertRaisesRegex(ValueError, 'historical failure'):
                    entry.resolve(root)
                cmd = [sys.executable, str(Path(__file__).parents[1]/'scripts/dataset_path.py'), 'halluqa']
                result = subprocess.run(cmd, env=dict(os.environ, DATASET_MAP=str(manifest)),
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('historical failure', result.stderr)
                self.assertEqual(result.stdout, '')
            manifest.write_text(json.dumps(dict(version=1, datasets={'followbench_zh':'.'},
                resolution_errors={'followbench':'legacy diagnostic', 'followbench_zh':'specific diagnostic'})))
            entry = read_entries(manifest, names=['followbench_zh'])['followbench_zh']
            with self.assertRaisesRegex(ValueError, 'specific diagnostic'):
                entry.resolve()

    def test_input_plan_records_path_errors_by_selected_dataset(self):
        from run_suite import input_plan
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            manifest = root/'map.json'
            cfg = dict(target={}, judge={}, datasets=['ceval', 'followbench'], followbench={'language':'zh'})
            for historical_key in ('followbench', 'followbench_zh'):
                manifest.write_text(json.dumps(dict(version=1, datasets=dict(ceval='.', followbench_zh='.'),
                                                    resolution_errors={historical_key:'old diagnostic'})))
                plan = input_plan(cfg, manifest)
                self.assertEqual(plan['ceval']['path'], str(root))
                self.assertEqual(plan['followbench']['error']['detail'], 'old diagnostic')
                self.assertIn(str(root), plan['followbench']['protected'])
            manifest.write_text(json.dumps(dict(version=1, datasets=dict(ceval='.', followbench_zh=None))))
            plan = input_plan(cfg, manifest)
            self.assertEqual(plan['ceval']['path'], str(root))
            self.assertIn('followbench_zh', plan['followbench']['error']['detail'])
            self.assertEqual(plan['followbench']['protected'], [])

    def test_random_paths_are_mapped_without_renaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'NAS dir' / 'uuid-123'
            data.mkdir(parents=True)
            config = root / 'map.json'
            config.write_text(json.dumps({'version':1,'root':'NAS dir','datasets':{'gsm8k':'uuid-123', 'mmlu':'not-mounted'}}))
            args = {'gsm8k': {'dataset_id':resolve('gsm8k',read_mapping(config))}}
            self.assertEqual(args['gsm8k']['dataset_id'], str(data.resolve()))
            self.assertTrue(data.is_dir())
            with self.assertRaises(FileNotFoundError):
                resolve('mmlu', read_mapping(config))

    def test_halluqa_can_map_a_renamed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'random-name.json'
            data.write_text('[]')
            self.assertEqual(resolve('halluqa', {'halluqa':data}), str(data.resolve()))

    def test_working_copy_rejects_cache_under_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source'
            source.mkdir()
            with patch.dict(os.environ, DATASET_WORK_CACHE=str(source/'cache')):
                with self.assertRaisesRegex(ValueError, 'overlaps input'):
                    working_copy(source, 'fixture')
            self.assertEqual(list(source.iterdir()), [])

    def test_working_copy_cannot_modify_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            original = source / 'dataset_infos.json'
            original.write_text('original')
            original.chmod(0o444)
            source.chmod(0o555)
            try:
                with patch.dict(os.environ, {'DATASET_WORK_CACHE': str(root / 'cache')}):
                    args = {'gsm8k':{'dataset_id':working_copy(source,'gsm8k')}}
                copied = Path(args['gsm8k']['dataset_id']) / original.name
                self.assertNotEqual(copied.stat().st_ino, original.stat().st_ino)
                copied.unlink()
                self.assertEqual(original.read_text(), 'original')
            finally:
                source.chmod(0o755)

    def test_unmapped_dataset_does_not_fall_back_silently(self):
        with self.assertRaises(ValueError):
            resolve('gsm8k', {})

if __name__ == '__main__':
    unittest.main()
