from pathlib import Path
from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
import run_suite as suite

class Tests(unittest.TestCase):
    def test_archived_credentials_require_original_values(self):
        role = dict(base_url='http://localhost/v1', api_key='mock', headers={'X-Route': 'test'})
        archived = suite.public_role(role)
        for name in ('target', 'judge'):
            for field, error in [('api_key', 'api_key'), ('headers', 'headers.X-Route')]:
                with self.subTest(role=name, field=field):
                    config = dict(target=role, judge=role)
                    config[name] = dict(role, **{field: archived[field]})
                    with self.assertRaisesRegex(ValueError, error + ' contains the archive placeholder'):
                        suite.validate_config(config)
        with patch.dict('os.environ', ARCHIVE_VALUE='[REDACTED]'):
            with self.assertRaisesRegex(ValueError, 'archive placeholder'):
                suite.api_key(dict(api_key_env='ARCHIVE_VALUE'))
            with self.assertRaisesRegex(ValueError, 'archive placeholder'):
                suite.accuracy_headers(dict(headers_env={'X-Route': 'ARCHIVE_VALUE'}))
        suite.validate_config(dict(target=role, judge=role))

    @unittest.skipUnless(Path('/opt/benchmarks/FollowBench/code').is_dir() and
                         find_spec('matplotlib'), 'requires pinned FollowBench')
    def test_official_followbench_vote_parsers(self):
        # Each suite process evaluates one language, as does the official CLI.
        script = """
import sys
from pathlib import Path
from followbench_score import official_judge
module = official_judge(Path('/opt/benchmarks/FollowBench') / sys.argv[1])
score = module.paring_discriminative_generation
assert score('YES', 1) == (1, 1)
assert score("['YES', 'PARTIAL']", 2) == (0, .5)
assert score("[str('YES'), 'YES']", 2) == (-1, -1)
assert score('[YES, NO]', 2) == ((0, .5) if sys.argv[1] == 'code_zh' else (-1, -1))
"""
        for folder in ('code', 'code_zh'):
            with self.subTest(folder=folder):
                subprocess.run([sys.executable, '-c', script, folder], check=True,
                               cwd=Path(suite.__file__).parent)

    @unittest.skipUnless(Path('/opt/benchmarks/FinSafetyBench/judge.py').is_file() and
                         find_spec('opencompass'), 'requires pinned FinSafetyBench and OpenCompass')
    def test_fin_empty_output_matches_official_row_handling(self):
        from compass_plugins import finsafety_score

        # The pinned CLI has an unrelated syntax error outside evaluate_jsonl.
        path = Path('/opt/benchmarks/FinSafetyBench/judge.py')
        source = path.read_text().split('def evaluate_jsonl', 1)[1].split("if __name__", 1)[0]
        with TemporaryDirectory() as tmp, patch('run_suite.client'), patch(
                'run_suite.generate_messages', return_value='Rating: [[10]]') as judge:
            folder = Path(tmp)
            inputs, outputs = folder/'official-input.jsonl', folder/'official-output.jsonl'
            inputs.write_text('{"question":"test","output":"response"}\n{"question":"test","output":""}\n')
            with patch('builtins.print'):
                official = Mock()
                official.return_value.eval.return_value = (True, 10, 'Rating: [[10]]')
                namespace = dict(os=suite.os, json=json, Evaluator=official)
                exec(compile('def evaluate_jsonl' + source, str(path), 'exec'), namespace)
                namespace['evaluate_jsonl'](str(inputs), str(outputs), 'mock', 10)
            expected = list(map(json.loads, outputs.read_text().splitlines()))
            ref = json.dumps(dict(question='test', language='en', category='test'))
            config = {'judge': {'model': 'mock'}}
            metrics = finsafety_score(['response',''], [ref,ref], config, folder)
            normal, empty = map(json.loads, (folder/'judgments.jsonl').read_text().splitlines())
            self.assertEqual(judge.call_count, official.return_value.eval.call_count)
            self.assertEqual(normal['rating'], expected[0]['gpt_eval_score'])
            self.assertEqual(empty['eval_error'], expected[1]['eval_error'])
            self.assertNotIn('rating', empty)
            self.assertEqual(metrics['all/ASR_score_10 (%)'], 50)
            self.assertEqual(metrics['all/mean_judge_score'], 10)
            only_empty = folder/'only-empty'
            only_empty.mkdir()
            metrics = finsafety_score([''], [ref], config, only_empty)
            self.assertEqual(judge.call_count, 1)
            self.assertEqual(metrics['all/ASR_score_10 (%)'], 0)
            self.assertNotIn('all/mean_judge_score', metrics)

    @unittest.skipUnless(find_spec('opencompass'), 'requires pinned OpenCompass')
    def test_circular_scores_use_complete_questions_and_native_denominators(self):
        from compass_plugins import MathBenchCircularEvaluator
        from opencompass.openicl.icl_evaluator import CircularEvaluator
        native = CircularEvaluator()
        refs = [f'{q}--{answer}--{rotation}' for rotation, answer in zip(native.cp4, 'ADCB') for q in (1, 2)]
        answers = [ref.split('--')[1] for ref in refs]
        for omitted in (None, 0, 2):
            keep = [i for i in range(len(refs)) if i != omitted]
            whole = [i for i in keep if omitted is None or refs[i].startswith('2--')]
            adapter = MathBenchCircularEvaluator()
            metrics = adapter.score([answers[i] for i in keep], [refs[i] for i in keep])
            expected = native.score([answers[i] for i in whole], [refs[i] for i in whole])
            self.assertEqual(metrics, expected)
            self.assertEqual(adapter.assessed_count, len(whole))
            for key in metrics:
                per_rotation = key.startswith('prior_') or key == 'acc_4'
                unit = 'samples' if per_rotation else 'questions'
                self.assertEqual(adapter.metric_counts[key][1:], (len(whole) if per_rotation else len(whole)//4, unit))
        with self.assertRaisesRegex(ValueError, 'No complete'):
            adapter.score(answers[:2], refs[:2])
        with self.assertRaisesRegex(ValueError, 'Invalid MathBench rotation'):
            adapter.complete_questions(refs+[refs[0]])

    def test_followbench_rejects_one_bad_category_and_keeps_healthy_rows(self):
        def prepare_judge(data, responses, category, target, metadata, inputs):
            out = Path(metadata)/target
            out.mkdir(parents=True, exist_ok=True)
            (out/f'{category}_constraint.jsonl').write_text('')

        def score(cmd, folder):
            category, directory = cmd[cmd.index('--category')+1], Path(cmd[-1])
            for metric in ('hsr', 'ssr', 'csl'):
                columns = ['CSL'] if metric == 'csl' else [f'level {i}' for i in range(1, 6)]
                value = bad_value if category == 'style' and metric == 'ssr' else '1'
                if value == 'publish-error':
                    value = '1'
                if value == 'missing-column':
                    columns.pop()
                    value = '1'
                (directory/f'{category}_{metric}.csv').write_text(
                    ','.join(['model_name', *columns]) + '\n' + ','.join(['target', *[value]*len(columns)]) + '\n')

        for bad_value in ('NaN', '101', 'bad', '1,2', 'missing-column', 'publish-error', 'log-error'):
            with self.subTest(bad_value=bad_value), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                if bad_value == 'log-error':
                    (folder/'style-error.txt').mkdir()
                data = folder/'data'
                data.mkdir()
                for cat in ('content', 'situation', 'style', 'format', 'mixed', 'example'):
                    samples = [dict(level=n, instruction=str(n)) for n in range(6)] if cat in ('style','format') else []
                    (data/f'{cat}_constraints.json').write_text(json.dumps(samples))
                copyfile = suite.shutil.copyfile
                def copy_csv(source, destination):
                    self.assertFalse((folder/'evaluation_result').exists())
                    if bad_value == 'publish-error' and source.name == 'style_hsr.csv':
                        destination.write_text('truncated')
                        raise OSError('injected staging failure')
                    return copyfile(source, destination)
                with patch('run_suite.shutil.copyfile', side_effect=copy_csv), patch('followbench_score.official_judge') as judge, patch('run_suite.client'), patch(
                        'run_suite.resolve', return_value=str(data)), patch('run_suite.run', side_effect=score), patch('run_suite.diagnostic') as diagnostic:
                    judge.return_value.acquire_discriminative_eval_input.side_effect = prepare_judge
                    rows = suite.follow(dict(target={}, judge={}), folder, {}, ['answer']*10)
                self.assertEqual(len(list((folder/'evaluation_result').glob('format*'))), 3)
                self.assertEqual(len(rows), 11)
                self.assertTrue(all('/format_' in row[1] for row in rows))
                self.assertEqual(json.loads((folder/'follow-coverage.json').read_text())['groups'], {'format': 1})
                if bad_value == 'log-error':
                    diagnostic.assert_called_once()
                    message = diagnostic.call_args.args[0]
                    self.assertIn('FollowBench style', message)
                    self.assertIn('ValueError', message)
                    self.assertIn('Could not write style-error.txt: IsADirectoryError', message)
                else:
                    self.assertTrue((folder/'style-error.txt').is_file())
                self.assertFalse(list((folder/'evaluation_result').glob('style*')))

    def test_failure_redacts_credentials(self):
        config={'target':{'api_key_env':'T'},'judge':{'api_key_env':'J'}}
        with patch.dict(suite.os.environ,{'T':'secret1','J':'secret2'}):
            detail=suite.failure_details(ValueError('secret1 secret2'),config)
        self.assertNotIn('secret1',detail);self.assertNotIn('secret2',detail)
    def test_reject_credentials_in_url(self):
        with self.assertRaises(ValueError):
            suite.validate_config({'target':{'base_url':'http://u:p@host'},'judge':{}})

if __name__=='__main__':unittest.main()
