import argparse
import asyncio
import errno
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from yarl import URL
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from perf_bench_serve import parse_options
from run_perf import main


@unittest.skipUnless(find_spec('vllm'), 'requires native vLLM')
class PublishedBenchmarkExamples(unittest.TestCase):
    def test_native_host_port_addresses(self):
        from perf_bench_serve import prepare_benchmark_address

        for host, authority in [('::1', '[::1]'), ('[::1]', '[::1]'),
                                ('127.0.0.1', '127.0.0.1'), ('model', 'model')]:
            with self.subTest(host=host):
                args = argparse.Namespace(host=host, port=8000, endpoint='/v1/completions', base_url=None)
                origin = prepare_benchmark_address(args)
                self.assertEqual(args.base_url, f'http://{authority}:8000')
                self.assertEqual(str(origin), args.base_url)

    def test_chat_coding_profiles_parse_with_native_cli(self):
        import re
        import yaml
        from perf_bench_serve import prepare_argv_config

        repo = Path(__file__).resolve().parents[1]
        for name in ('docs/performance-testing.md', 'docs/examples/vllm.full.conf', 'workspace/example/.vllm.conf'):
            with self.subTest(source=name):
                # Read the copyable YAML, including the commented examples in both configs.
                source = '\n'.join(line.removeprefix('# ') for line in (repo/name).read_text().splitlines())
                examples = [yaml.safe_load(block) for block in re.findall(r'bench:\s*(\[[^\]]*\])', source)
                            if 'instructcoder-chat/prompts.jsonl' in block]
                self.assertEqual(len(examples), 1)
                config = prepare_argv_config(dict(bench=['--model', 'fixture'],
                                                  profiles=[dict(name='coding', bench=examples[0])]))
                args = config['profiles'][0]['vllm_bench_serve']['_namespace']
                self.assertEqual((args.dataset_name, args.backend), ('custom', 'openai-chat'))
                self.assertTrue(args.skip_chat_template)


def mock_native_utils():
    return patch.dict(sys.modules, {
        'vllm.utils.argparse_utils': SimpleNamespace(FlexibleArgumentParser=argparse.ArgumentParser),
        'vllm.utils.network_utils': SimpleNamespace(join_host_port=lambda host, port: f'{host}:{port}'),
    })


class MockSession:
    async def post(self, *, url, headers, middlewares):
        async def send(request):
            return None
        await middlewares[0](SimpleNamespace(url=URL(url)), send)


def register(parser):
    parser.add_argument('--backend', default='openai')
    parser.add_argument('--max-concurrency', type=int)
    parser.add_argument('--dataset-name')
    parser.add_argument('--ignore-eos', action='store_true')
    parser.add_argument('--skip-tokenizer-init', action='store_true')
    parser.add_argument('--random-range-ratio', type=float, default=0)
    parser.add_argument('--random-input-len', type=int, default=1024)
    parser.add_argument('--random-output-len', type=int, default=128)
    parser.add_argument('--random-prefix-len', type=int, default=0)
    parser.add_argument('--input-len', type=int)
    parser.add_argument('--output-len', type=int)
    parser.add_argument('--num-warmups', type=int, default=0)
    parser.add_argument('--probe-request-rate', type=float, default=0)
    parser.set_defaults(random_mm_limit_mm_per_prompt={'image': 1},
                        random_mm_bucket_config={(32, 32, 1): 1.0},
                        random_mm_base_items_per_request=1, random_mm_num_mm_items_range_ratio=0.0)
    parser.add_argument('--request-id-prefix', default='benchmark-serving')
    parser.add_argument('--no-reranker', action='store_true')
    parser.add_argument('--random-batch-size', type=int, default=1)
    parser.add_argument('--base-url')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--endpoint', default='/v1/completions')
    parser.add_argument('--model', required=True)
    parser.add_argument('--request-rate', type=float, default=float('inf'))
    parser.add_argument('--burstiness', type=float, default=1.0)
    parser.add_argument('--ramp-up-strategy', choices=('linear', 'exponential'))
    parser.add_argument('--ramp-up-start-rps', type=int)
    parser.add_argument('--ramp-up-end-rps', type=int)
    parser.add_argument('--percentile-metrics', default='ttft,tpot,itl')
    parser.add_argument('--metric-percentiles', default='99')
    parser.add_argument('--header', nargs='*')
    parser.add_argument('--save-detailed', action='store_true')
    parser.add_argument('--goodput', nargs='+')
    parser.add_argument('--limits', type=json.loads)
    parser.add_argument('--save-result', action='store_true')
    parser.add_argument('--append-result', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--result-dir')
    parser.add_argument('--result-filename')


class NativeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock_native_utils())
    def test_archive_error_survives_diagnostic_pipe_failure(self):
        from contextlib import redirect_stderr
        from run_perf import _run
        class ClosedPipe(StringIO):
            def write(self, text):
                raise BrokenPipeError()
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(ClosedPipe()):
            root = Path(directory)
            with patch('perf_bench_serve.run_native', side_effect=OSError('archive write failed')):
                status = _run(SimpleNamespace(stage='all', validate_only=False), root,
                              lambda *_: None, {'vllm_bench_serve': {}})
            self.assertEqual(status, 1)
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(summary['overall_status'], 'failed')
            self.assertEqual(summary['errors'][0]['detail'], 'archive write failed')

    def test_missing_single_plot_keeps_measurement_and_fails_export(self):
        from perf_bench_serve import archive_measurement
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            counts = dict(selected=1, dispatched=1, successful=1)
            artifacts = dict(report='complete')
            summary = dict(artifacts=artifacts, requests=counts)
            result = dict(completed=1)
            with self.assertRaises(FileNotFoundError):
                archive_measurement(None, SimpleNamespace(result_dir=directory), root, result, counts,
                                    artifacts, summary, {}, False, 'raw.json', True, None,
                                    [root/'raw.timeline.html'])
            self.assertEqual(summary['measurement_status'], 'complete')
            self.assertEqual(artifacts['export'], 'failed')
            self.assertNotIn('export_path', summary)
            self.assertEqual(json.loads((root/'vllm-result.json').read_text()), result)

    def test_stdout_disconnect_preserves_report(self):
        from perf_bench_serve import NativeReport

        for error in (BrokenPipeError(), OSError(errno.ENOSPC, 'display log full'), ValueError('closed stream')):
            class Disconnect(StringIO):
                def flush(self):
                    raise error

            with self.subTest(error=error), tempfile.TemporaryDirectory() as tmp, redirect_stdout(Disconnect()):
                artifacts = {'report': 'not_generated'}
                report = NativeReport(Path(tmp), artifacts, {})
                table = '===== Serving Benchmark Result =====\n' + '=' * 50 + '\n'
                report.write(table)
                report.flush()
                report.close()
                self.assertFalse(report.console.connected)
                self.assertEqual(artifacts['report'], 'complete')
                self.assertEqual((Path(tmp)/'vllm-report.txt').read_text(), table)

    def test_sampled_media_checked_before_readiness(self):
        from perf_bench_serve import observe_requests

        text = SimpleNamespace(multi_modal_data=None)
        image = SimpleNamespace(multi_modal_data={'type': 'image_url'})
        serve = SimpleNamespace(get_samples=lambda items: items, ASYNC_REQUEST_FUNCS={})
        with tempfile.TemporaryDirectory() as tmp:
            for backend in ('openai-embeddings', 'vllm', 'openai', 'openai-chat'):
                counts = dict(dispatched=0, successful=0)
                with self.subTest(backend=backend), observe_requests(
                        serve, counts, Path(tmp), {}, origin=URL('http://localhost'), backend=backend):
                    self.assertEqual(serve.get_samples([text]), [text])
                    if backend == 'openai-chat':
                        self.assertEqual(serve.get_samples([text, image]), [text, image])
                    else:
                        with self.assertRaisesRegex(ValueError, 'cannot send sampled'):
                            serve.get_samples([text, image])
                    self.assertEqual(counts['dispatched'], 0)

    def test_embeddings_preserves_native_model_and_counts_http_attempts(self):
        from dataclasses import dataclass
        from perf_bench_serve import observe_requests

        @dataclass
        class Input:
            model: str
            model_name: str

        models = []
        async def handler(request_func_input, session, **kwargs):
            models.append(request_func_input.model)
            if len(models) == 3:
                raise ValueError('invalid local payload')
            await session.post(url='http://localhost/v1/embeddings', headers={})
            return SimpleNamespace(success=True)

        serve = SimpleNamespace(get_samples=None, ASYNC_REQUEST_FUNCS={'openai-embeddings': handler})
        counts = dict(dispatched=0, successful=0)
        item = Input('local-model', 'served-alias')
        with observe_requests(serve, counts, None, {}, origin=URL('http://localhost')):
            call = serve.ASYNC_REQUEST_FUNCS['openai-embeddings']
            kwargs = dict(request_func_input=item, session=MockSession())
            asyncio.run(call(**kwargs))
            asyncio.run(call(**kwargs, pbar=None))
            with self.assertRaisesRegex(ValueError, 'local payload'):
                asyncio.run(call(**kwargs, pbar=None))
        self.assertEqual(models, ['local-model'] * 3)
        self.assertEqual(item.model, 'local-model')
        self.assertEqual(counts, dict(dispatched=1, successful=1))

    def test_invalid_argv_does_not_print_or_archive_credentials(self):
        benchmarks = SimpleNamespace(serve=SimpleNamespace(add_cli_args=register))
        secret = 'private-parser-credential'
        cases = [
            dict(bench=['--model', 'mock', '--header=X-Route=blue', 'X-Key=' + secret]),
            dict(vllm_bench_serve=dict(model='mock', max_concurrency=secret)),
        ]
        with patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}), patch('perf_bench_serve.version', return_value='0.34.0'):
            for config in cases:
                with self.subTest(config=list(config)), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    source = root/'config.json'
                    source.write_text(json.dumps(config))
                    out = root/'out'
                    console = StringIO()
                    with redirect_stderr(console), redirect_stdout(console):
                        self.assertEqual(main(['--config', str(source), '--output', str(out)]), 1)
                    self.assertIn('Invalid benchmark argument', console.getvalue())
                    self.assertNotIn(secret, console.getvalue())
                    for artifact in out.rglob('*.json'):
                        self.assertNotIn(secret, artifact.read_text())

    def test_shared_headers_reach_single_and_each_profile(self):
        from perf_bench_serve import prepare_argv_config
        benchmarks = ModuleType('vllm.benchmarks')
        benchmarks.serve = SimpleNamespace(add_cli_args=register)
        raw = dict(bench=['--model', 'm', '--header', 'x-route=bench', 'X-Bench= abc=\t'],
                   model_headers={'X-Route': 'model', 'X-Tenant': 'shared'})
        expected = ['x-route=bench', 'X-Tenant=shared', 'X-Bench=abc=']
        with patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}):
            single = prepare_argv_config(dict(raw))['vllm_bench_serve']
            self.assertEqual(single['_namespace'].header, expected)
            profiles = prepare_argv_config(dict(raw, profiles=[
                dict(name='override', bench=['--header=X-ROUTE=profile']),
                dict(name='inherit', bench=[])]))['profiles']
            for profile, route in zip(profiles, ['X-ROUTE=profile', 'x-route=bench']):
                opts = profile['vllm_bench_serve']
                self.assertEqual(opts['_namespace'].header, [route, *expected[1:]])
                self.assertEqual(opts['header'], opts['_namespace'].header)

    def test_echoed_header_value_is_redacted_in_detailed_result_and_export(self):
        from perf_bench_serve import archive_measurement
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(header=['X-Route= demo-token= '], result_dir=str(root/'exports'))
            result = dict(completed=1, errors=['', 'denied demo-token='])
            counts = dict(selected=2, successful=1, dispatched=2)
            status = archive_measurement(None, args, root, result, counts, dict(report='complete'),
                                         {}, {}, True, 'native.json', False, None)
            self.assertEqual(status, 'incomplete')
            for path in (root/'vllm-result.json', root/'exports/native.json'):
                self.assertEqual(json.loads(path.read_text())['errors'], ['', 'denied [REDACTED]'])

    def test_single_export_cannot_target_previous_run(self):
        from perf_bench_serve import prepare_argv_config, run_native
        def register_single(parser):
            register(parser)
            for name in ('dataset-path', 'tokenizer', 'lora-modules'):
                parser.add_argument('--' + name)
        benchmarks = ModuleType('vllm.benchmarks')
        benchmarks.serve = SimpleNamespace(add_cli_args=register_single)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}), \
                patch('perf_bench_serve.version', return_value='0.34.0'):
            previous = Path(tmp).resolve()/'previous'/'perf'
            current = previous.parents[1]/'current'/'perf'
            previous.mkdir(parents=True)
            current.mkdir(parents=True)
            report = previous/'result.json'
            report.write_text('original')
            (current/'alias').symlink_to(previous)
            for directory in (str(previous), '../../previous/perf', 'alias'):
                raw = prepare_argv_config({'bench':['--model','default','--save-result',
                    '--result-filename','result.json','--result-dir',directory]})
                with self.subTest(directory=directory), self.assertRaisesRegex(ValueError, 'inside this run'):
                    run_native(raw, current, 'all', False, {})
                self.assertEqual(report.read_text(), 'original')

    def test_options_use_cli_types_and_defaults(self):
        parser = argparse.ArgumentParser()
        register(parser)
        args = parse_options(parser, dict(model='--literal', request_rate='inf',
                             header=[], goodput=['ttft:20'], limits={'image': 2},
                             save_detailed=False))
        self.assertEqual(args.model, '--literal')
        self.assertEqual(args.request_rate, float('inf'))
        self.assertFalse(args.save_detailed)
        self.assertEqual(args.limits, {'image': 2})
        self.assertEqual(args.goodput, ['ttft:20'])
        self.assertEqual(args.header, [])
        for invalid in ({'typo': 1}, {'header': 'a=b'}, {'header': ['--save-detailed']},
                        {'save_detailed': 1}, {'request_rate': 2, 'request-rate': 3}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_options(parser, {'model': 'fixture', **invalid})

    def test_v1_hostname_is_preserved_when_deriving_endpoint(self):
        from perf_bench_serve import connection_argv
        self.assertEqual(connection_argv('http://v1', []),
                         ['--endpoint', '/chat/completions', '--base-url', 'http://v1'])

    def test_effective_url_and_seed_preflight_for_json_and_argv(self):
        from perf_bench_serve import prepare_argv_config, run_native
        benchmarks = ModuleType('vllm.benchmarks')
        benchmarks.serve = SimpleNamespace(add_cli_args=register)
        root_url = 'https://[::1]:8443/gateway'
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}), \
                patch('perf_bench_serve.version', return_value='0.34.0'):
            for base, seed, error in (
                    (root_url, 0, None), (root_url, 2**32 - 1, None),
                    (root_url, -1, '--seed'), (root_url, 2**32, '--seed'),
                    (root_url + '?route=test', 42, 'base URL'), (root_url + '#part', 42, 'base URL'),
                    (root_url + '?', 42, 'base URL'), (root_url + '#', 42, 'base URL'),
                    ('https://user@model', 42, 'base URL')):
                options = dict(model='mock', base_url=base, endpoint='/v1/completions', seed=seed)
                argv = ['--model', 'mock', '--base-url', base, '--endpoint', options['endpoint'], '--seed', str(seed)]
                for raw in ({'vllm_bench_serve': options}, prepare_argv_config({'bench': argv})):
                    with self.subTest(base=base, seed=seed, argv='_namespace' in raw['vllm_bench_serve']):
                        if error:
                            with self.assertRaisesRegex(ValueError, error):
                                run_native(raw, Path(tmp), 'all', True, {})
                        else:
                            self.assertEqual(run_native(raw, Path(tmp), 'all', True, {}), 'validated')

    def test_single_concurrency_and_endpoint_preflight(self):
        from perf_bench_serve import prepare_argv_config, run_native
        benchmarks = ModuleType('vllm.benchmarks')
        benchmarks.serve = SimpleNamespace(add_cli_args=register)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}), \
                patch('perf_bench_serve.version', return_value='0.34.0'):
            for backend, endpoint, cap, error in (
                    ('openai-chat', '/chat/completions', 0, 'positive integer'),
                    ('openai-chat', '/chat/completions', -1, 'positive integer'),
                    ('openai-chat', '/completions', 1, 'chat/completions'),
                    ('openai-chat', '/chat/completions', 1, None),
                    ('vllm', '/completions', 2, None),
                    ('vllm', '/chat/completions', 2, 'use openai-chat'),
                    ('openai', '/chat/completions', 2, 'use openai-chat'),
                    ('openai', '/mycompletions', 2, 'must end with'),
                    ('openai-chat', '/mychat/completions', 2, 'must end with'),
                    ('openai', '/embeddings', None, None),
                    ('openai-embeddings', '/embeddings', 1, None),
                    ('openai-audio', '/audio/transcriptions', 2, 'ASR dataset')):
                options = dict(model='mock', backend=backend, base_url='http://localhost/gateway/v1', endpoint=endpoint)
                if cap is not None:
                    options['max_concurrency'] = cap
                argv = [token for key, value in options.items()
                        for token in ('--' + key.replace('_', '-'), str(value))]
                for raw in ({'vllm_bench_serve': options}, prepare_argv_config({'bench': argv})):
                    with self.subTest(backend=backend, endpoint=endpoint, concurrency=cap):
                        if error:
                            with self.assertRaisesRegex(ValueError, error):
                                run_native(raw, Path(tmp), 'all', True, {})
                        else:
                            self.assertEqual(run_native(raw, Path(tmp), 'all', True, {}), 'validated')

    def test_profile_alias_checks_only_active_dataset_fields(self):
        from perf_bench_serve import BenchmarkArgumentError, effective_options
        args = SimpleNamespace(dataset_name='sharegpt', input_len=32, output_len=128,
                               random_input_len=64, random_output_len=1536, sharegpt_output_len=256)
        explicit = {'random_input_len', 'random_output_len'}
        with self.assertRaisesRegex(BenchmarkArgumentError, 'sharegpt-output-len'):
            effective_options(args, explicit | {'sharegpt_output_len'}, 'chat')
        effective_options(args, explicit, 'chat')
        self.assertEqual(args.sharegpt_output_len, 128)

    def test_full_dataset_count(self):
        from perf_bench_serve import validate_request_mode
        parser = argparse.ArgumentParser()
        register(parser)
        for dataset in ('custom', 'custom_audio', 'custom_image', 'spec_bench', 'speed_bench', 'random'):
            args = parser.parse_args(['--model', 'mock', '--dataset-name', dataset, '--base-url', 'http://localhost'])
            if dataset == 'custom_audio':
                args.backend, args.endpoint = 'openai-audio', '/v1/audio/transcriptions'
            for count in (0, -3):
                args.num_prompts = count
                for staged in (False, True):
                    with self.subTest(dataset=dataset, count=count, staged=staged):
                        if staged or dataset == 'random':
                            with self.assertRaisesRegex(ValueError, 'num-prompts'):
                                validate_request_mode(args, staged=staged)
                        else:
                            self.assertEqual(validate_request_mode(args, staged=staged), args.backend)

    def test_single_traffic_preflight(self):
        from perf_bench_serve import prepare_argv_config, run_native
        benchmarks = ModuleType('vllm.benchmarks')
        benchmarks.serve = SimpleNamespace(add_cli_args=register)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}), \
                patch('perf_bench_serve.version', return_value='0.34.0'):
            for flag, valid in (('request-rate', ['0.5', 'inf']), ('burstiness', ['0.5', 'inf'])):
                invalid = ['nan', '0', '-1', '-inf']
                for value in valid + invalid:
                    opts = {'model': 'mock', 'request-rate': '4', flag: value}
                    argv = [f'--{key}={item}' for key, item in opts.items()]
                    for raw in ({'vllm_bench_serve': opts}, prepare_argv_config({'bench': argv})):
                        with self.subTest(flag=flag, value=value, argv='_namespace' in raw['vllm_bench_serve']):
                            if value in invalid:
                                with self.assertRaisesRegex(ValueError, flag):
                                    run_native(raw, Path(tmp), 'all', True, {})
                            else:
                                self.assertEqual(run_native(raw, Path(tmp), 'all', True, {}), 'validated')

    def test_boolean_optional_preserves_explicit_false(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--self-timed', action=argparse.BooleanOptionalAction)
        for options, expected in (({}, None), ({'self_timed': False}, False), ({'self_timed': True}, True),
                                  ({'no_self_timed': True}, False), ({'no_self_timed': False}, True)):
            self.assertIs(parse_options(parser, options).self_timed, expected)
        with self.assertRaisesRegex(ValueError, 'only one'):
            parse_options(parser, {'self_timed': True, 'no_self_timed': True})

    def test_pooling_uses_effective_backend_for_validation(self):
        from perf_bench_serve import validate_request_mode
        parser = argparse.ArgumentParser()
        register(parser)
        for backend, path, size, expected in (
                ('openai', '/v1/embeddings', 2, 'openai-embeddings'),
                ('openai-chat', '/v1/embeddings', 1, 'openai-embeddings'),
                ('openai-responses', '/v1/responses', 1, 'openai-responses'),
                ('openai-responses', '/v1/embeddings', 1, None),
                ('openai-embeddings', '/gateway/embeddings', 2, 'openai-embeddings'),
                ('vllm-pooling', '/pooling', 2, 'vllm-pooling'),
                ('vllm-pooling', '/v1/embeddings', 1, None),
                ('vllm-rerank', '/v1/embeddings', 1, None)):
            with self.subTest(backend=backend, path=path):
                args = parser.parse_args(['--model', 'mock', '--dataset-name', 'random', '--base-url',
                                          'http://localhost', '--backend', backend, '--endpoint', path,
                                          '--random-batch-size', str(size)])
                if expected:
                    self.assertEqual(validate_request_mode(args, staged=False), expected)
                else:
                    with self.assertRaisesRegex(ValueError, 'URL must end'):
                        validate_request_mode(args, staged=False)

    def test_discovered_root_reaches_parallel_sampler_without_export(self):
        from perf_bench_serve import observe_requests
        from unittest.mock import AsyncMock, Mock
        discover = AsyncMock(return_value=('served-name', '/fixture/model-root'))
        serve = SimpleNamespace(get_samples=Mock(), ASYNC_REQUEST_FUNCS={}, get_first_model_from_server=discover)
        args = SimpleNamespace(model=None, tokenizer=None, dataset_name='random', num_prompts=2)
        tokenizer = object()
        with tempfile.TemporaryDirectory() as tmp, patch('perf_random_samples.parallel_samples',
                                                         return_value=[object(), object()]) as parallel:
            with observe_requests(serve, {}, Path(tmp), {}, origin=URL('http://localhost'), sample_workers=8):
                self.assertEqual(asyncio.run(serve.get_first_model_from_server()), discover.return_value)
                serve.get_samples(args, tokenizer)
                parallel.assert_called_once_with(args, tokenizer, 8, '/fixture/model-root')
                args.tokenizer = '/fixture/explicit'
                serve.get_samples(args, tokenizer)
                parallel.assert_called_with(args, tokenizer, 8, '/fixture/explicit')
            self.assertIs(serve.get_first_model_from_server, discover)
            discover.assert_awaited_once()

    def test_chat_embeddings_reject_list_prompts(self):
        from perf_bench_serve import validate_request_mode
        parser = argparse.ArgumentParser()
        register(parser)
        for backend in ('openai-embeddings-chat', 'openai-embeddings-clip', 'openai-embeddings-vlm2vec'):
            args = parser.parse_args(['--model', 'fixture', '--dataset-name', 'random', '--base-url',
                                      'http://localhost', '--endpoint', '/v1/embeddings', '--backend', backend])
            self.assertEqual(validate_request_mode(args, staged=False), backend)
            for dataset, size in [('random', 2), ('random-rerank', 1)]:
                args.dataset_name, args.random_batch_size = dataset, size
                with self.subTest(backend=backend, dataset=dataset), self.assertRaisesRegex(ValueError, 'conversation'):
                    validate_request_mode(args, staged=False)

    def test_random_rerank_batch_shape(self):
        from perf_bench_serve import validate_request_mode
        parser = argparse.ArgumentParser()
        register(parser)
        args = parser.parse_args(['--model', 'mock', '--base-url', 'http://localhost', '--dataset-name',
                                  'random', '--backend', 'vllm-rerank', '--endpoint', '/v1/rerank'])
        for count, size, valid in [(4, 2, True), (5, 3, True), (2, 4, True), (3, 2, False),
                                   (1, 4, False), (2, 1, False)]:
            args.num_prompts, args.random_batch_size = count, size
            with self.subTest(count=count, size=size):
                if valid:
                    self.assertEqual(validate_request_mode(args, staged=False), 'vllm-rerank')
                else:
                    with self.assertRaisesRegex(ValueError, 'at least one document'):
                        validate_request_mode(args, staged=False)

    def test_random_rerank_without_reranker(self):
        from perf_bench_serve import validate_request_mode
        parser = argparse.ArgumentParser()
        register(parser)
        args = parser.parse_args(['--model', 'mock', '--base-url', 'http://localhost', '--dataset-name',
                                  'random-rerank', '--backend', 'vllm-rerank', '--endpoint', '/v1/rerank'])
        args.num_prompts = 1
        self.assertEqual(validate_request_mode(args, staged=False), 'vllm-rerank')
        args.no_reranker = True
        for count, size in ((4, 1), (1, 4), (1, 1), (0, 2), (2, 0)):
            args.num_prompts, args.random_batch_size = count, size
            with self.subTest(count=count, size=size), self.assertRaisesRegex(
                    ValueError, f'got --num-prompts={count}, --random-batch-size={size}'):
                validate_request_mode(args, staged=False)
        args.num_prompts = args.random_batch_size = 2
        self.assertEqual(validate_request_mode(args, staged=False), 'vllm-rerank')

    def test_trace_backend_and_archived_eos(self):
        from perf_bench_serve import prepare_argv_config, run_native
        serve = SimpleNamespace(add_cli_args=register)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                'vllm.benchmarks': SimpleNamespace(serve=serve)}), patch('perf_bench_serve.version', return_value='0.34.0'):
            root = Path(tmp)
            for dataset, backend, endpoint, eos in (
                    ('random', 'openai-chat', '/v1/chat/completions', True),
                    ('random', 'openai', '/v1/embeddings', False),
                    ('timed_trace', 'openai', '/v1/completions', True),
                    ('timed_trace', 'openai-chat', '/v1/chat/completions', None)):
                opts = dict(model='m', dataset_name=dataset, backend=backend, endpoint=endpoint)
                argv = [f'--{key.replace("_", "-")}={value}' for key, value in opts.items()]
                for raw in ({'vllm_bench_serve': opts}, prepare_argv_config({'bench': argv})):
                    with self.subTest(dataset=dataset, backend=backend, argv='_namespace' in raw['vllm_bench_serve']):
                        if eos is None:
                            with self.assertRaisesRegex(ValueError, 'timed_trace requires'):
                                run_native(raw, root, 'all', True, {})
                        else:
                            self.assertEqual(run_native(raw, root, 'all', True, {}), 'validated')
                            saved = json.loads((root/'setup.json').read_text())['options']
                            self.assertIs(saved['ignore_eos'], eos)
                            self.assertIs(saved['self_timed'], dataset == 'timed_trace')

    def test_single_can_skip_tokenizer_for_native_custom_sampler(self):
        from perf_bench_serve import validate_request_mode
        parser = argparse.ArgumentParser()
        register(parser)
        args = parser.parse_args(['--model', 'mock', '--dataset-name', 'custom',
                                  '--base-url', 'http://localhost', '--skip-tokenizer-init'])
        self.assertEqual(validate_request_mode(args, staged=False), 'openai')
        args.dataset_name = 'random'
        with self.assertRaisesRegex(ValueError, 'skip-tokenizer-init'):
            validate_request_mode(args, staged=False)

    def test_goodput_and_random_batch_modes(self):
        from perf_bench_serve import prepare_argv_config, run_native

        def check_goodput(args):
            return {name: float(value) for name, value in (pair.split(':') for pair in args.goodput)}

        serve = SimpleNamespace(add_cli_args=register, check_goodput_args=check_goodput)
        cases = [
            ('random', '/completions', 1, ['ttft:0'], None),
            ('random', '/completions', 2, [], 'random-batch-size'),
            ('random', '/completions', 1, ['ttft:nan', 'ttft:1'], 'goodput'),
            ('random', '/completions', 1, ['tpot:inf'], 'goodput'),
            ('random', '/embeddings', 2, [], None),
            ('random', '/embeddings', 0, [], 'random-batch-size'),
            ('sharegpt', '/embeddings', 2, [], 'random-batch-size'),
            ('random', '/embeddings', 1, ['e2el:1'], 'goodput'),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                'vllm.benchmarks': SimpleNamespace(serve=serve)}), patch('perf_bench_serve.version', return_value='0.34.0'):
            for dataset, endpoint, size, goodput, error in cases:
                opts = dict(model='mock', dataset_name=dataset, base_url='http://localhost/gateway/v1',
                            endpoint=endpoint, random_batch_size=size)
                argv = [f'--{key.replace("_", "-")}={value}' for key, value in opts.items()]
                if goodput:
                    opts['goodput'] = goodput
                    argv.extend(['--goodput', *goodput])
                for raw in ({'vllm_bench_serve': opts}, prepare_argv_config({'bench': argv})):
                    with self.subTest(dataset=dataset, endpoint=endpoint, size=size, goodput=goodput):
                        if error:
                            for check in (True, False):
                                with self.assertRaisesRegex(ValueError, error):
                                    run_native(raw, Path(tmp), 'all', check, {})
                        else:
                            self.assertEqual(run_native(raw, Path(tmp), 'all', True, {}), 'validated')

    def test_percentiles_and_ramp_preflight(self):
        from perf_bench_serve import prepare_argv_config, run_native
        serve = SimpleNamespace(add_cli_args=register)
        ramp = dict(ramp_up_strategy='linear', ramp_up_start_rps=1, ramp_up_end_rps=2)
        embed = dict(endpoint='/v1/embeddings')
        cases = [
            (dict(metric_percentiles=value), 'metric-percentiles')
            for value in ('101', 'nan', '-1', 'inf', '90,', 'abc')
        ] + [
            (dict(percentile_metrics='ttft,typo'), 'percentile-metrics'),
            (dict(embed, percentile_metrics='ttft'), None),
            (dict(ramp, ramp_up_start_rps=0), 'RPS bounds'),
            (dict(ramp, ramp_up_end_rps=0), 'RPS bounds'),
            (dict(ramp_up_strategy='linear'), 'RPS bounds'),
            (dict(ramp_up_start_rps=2), 'ramp-up-strategy'),
            (dict(ramp, request_rate=2), 'request-rate'),
            (dict(ramp, percentile_metrics='ttft, e2el', metric_percentiles='0,99.5,100'), None),
            (dict(ramp, ramp_up_strategy='exponential', ramp_up_end_rps=1), None),
            (embed, None),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                'vllm.benchmarks': SimpleNamespace(serve=serve)}), patch('perf_bench_serve.version', return_value='0.34.0'):
            for options, error in cases:
                opts = dict(options, model='mock')
                argv = [f'--{k.replace("_", "-")}={v}' for k, v in opts.items()]
                for raw in ({'vllm_bench_serve': opts}, prepare_argv_config({'bench': argv})):
                    with self.subTest(options=options, argv='_namespace' in raw['vllm_bench_serve']):
                        if error:
                            for validate_only in (True, False):
                                with self.assertRaisesRegex(ValueError, error):
                                    run_native(raw, Path(tmp), 'all', validate_only, {})
                        else:
                            self.assertEqual(run_native(raw, Path(tmp), 'all', True, {}), 'validated')
                            actual = json.loads((Path(tmp)/'setup.json').read_text())['options']
                            if options == embed:
                                self.assertEqual(actual['percentile_metrics'], 'ttft,tpot,itl')
                            if 'metric_percentiles' in options:
                                self.assertEqual(actual['percentile_metrics'], 'ttft,e2el')

    def test_endpoint_query_and_fragment_fail_before_execution(self):
        from perf_bench_serve import prepare_argv_config, run_native
        benchmarks = ModuleType('vllm.benchmarks')
        benchmarks.serve = SimpleNamespace(add_cli_args=register)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}), \
                patch('perf_bench_serve.version', return_value='0.34.0'):
            for suffix in ('?api-version=1', '#fragment', '?', '#'):
                endpoint = '/v1/chat/completions' + suffix
                for raw in ({'vllm_bench_serve': dict(model='mock', endpoint=endpoint)},
                            prepare_argv_config({'bench': ['--model', 'mock', '--endpoint', endpoint]})):
                    with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, 'query or fragment'):
                        run_native(raw, Path(tmp), 'all', True, {})

    def test_native_entry_preserves_upstream_report_and_validates_offline(self):
        benchmarks = ModuleType('vllm.benchmarks')
        serve = ModuleType('serve')
        benchmarks.serve = serve
        serve.add_cli_args = register
        table = '============= Serving Benchmark Result =============\nP99 TTFT (ms): 12.34\n' + '=' * 50 + '\n'
        calls = []

        serve.get_samples = lambda: [1]
        async def send(session, **kwargs):
            await session.post(url='https://model/gateway/v1/chat/completions', headers={})
            return SimpleNamespace(success=True)
        serve.ASYNC_REQUEST_FUNCS = {'chat': send}

        def benchmark(args):
            calls.append(args)
            self.assertEqual(args.base_url, 'https://model/gateway')
            self.assertEqual(args.base_url + args.endpoint, 'https://model/gateway/v1/chat/completions')
            serve.get_samples()
            asyncio.run(serve.ASYNC_REQUEST_FUNCS['chat'](session=MockSession(), pbar=None))
            print(args)
            print('Starting initial single prompt test run...')
            self.assertIn('Starting initial single prompt test run...', console.getvalue())
            print(table, end='')
            return {'p99_ttft_ms': 12.34, 'completed': 1}

        serve.main = benchmark
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {'vllm.benchmarks': benchmarks}), \
                patch('perf_bench_serve.version', return_value='0.34.0'):
            root = Path(folder)
            config = root / 'perf.json'
            config.write_text(json.dumps({'vllm_bench_serve': {
                'model': 'fixture', 'request-rate': 2, 'save_detailed': True,
                'base_url': 'HtTpS://model/gateway/', 'backend': 'openai-chat', 'endpoint': '/v1/chat/completions',
                'header': ['custom=private']}}))
            def run(output, *extra):
                return main(['--config', str(config), '--output', str(root/output), *extra])
            valid = config.read_text()
            invalid = json.loads(valid)
            invalid['vllm_bench_serve'].update(base_url='http://model', endpoint='v1/completions')
            config.write_text(json.dumps(invalid))
            self.assertEqual(run('invalid', '--validate-only'), 1)
            config.write_text(valid)
            self.assertEqual(run('check', '--validate-only'), 0)
            self.assertFalse(calls)
            console = StringIO()
            with redirect_stdout(console):
                self.assertEqual(run('run'), 0)
            self.assertEqual(console.getvalue().count(table), 1)
            self.assertNotIn('custom=private', console.getvalue())
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0].save_detailed)
            self.assertEqual(calls[0].request_rate, 2)
            self.assertEqual((next((root/'run').iterdir())/'vllm-report.txt').read_text(), table)
            self.assertEqual(json.loads((next((root/'run').iterdir())/'vllm-result.json').read_text()), {'p99_ttft_ms': 12.34, 'completed': 1})
            self.assertEqual(run('wrong-stage', '--stage', 'soak'), 1)
            config.write_text('{"seed": 42, "vllm_bench_serve": {"model": "fixture"}}')
            self.assertEqual(run('mixed'), 1)

    def test_failure_matrix(self):
        table = '====== Serving Benchmark Result ======\n' + '='*50 + '\n'
        for case, code, status, want_report in (
                ('all',0,'complete',True), ('partial',1,'incomplete',True),
                ('none',1,'failed',True), ('empty',1,'failed',False),
                ('readiness',1,'failed',False), ('export',1,'failed',True), ('single_export',1,'failed',True),
                ('before_end',130,'interrupted',False), ('after_end',130,'interrupted',True)):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                serve = ModuleType('serve')
                def parser(p):
                    register(p)
                    for flag in ('--dataset-path','--label','--tokenizer','--lora-modules'):
                        p.add_argument(flag)
                    p.add_argument('--num-prompts', type=int, default=200)
                serve.add_cli_args = parser
                serve.compute_result_filename = lambda *args: 'fixture.json'
                serve.get_samples = lambda: [] if case == 'empty' else [0,1,2]
                async def send(*, session, success, **kwargs):
                    await session.post(url='http://127.0.0.1:8000/v1/completions', headers={})
                    return SimpleNamespace(success=success)
                serve.ASYNC_REQUEST_FUNCS = {'chat':send}
                def benchmark(args):
                    samples = serve.get_samples()
                    fn = serve.ASYNC_REQUEST_FUNCS['chat']
                    asyncio.run(fn(session=MockSession(), success=True))  # readiness is never measured
                    if case == 'readiness':
                        raise ValueError('endpoint not ready')
                    successful = 0
                    for i in samples:
                        ok = case != 'none' and (case != 'partial' or i > 0)
                        successful += asyncio.run(fn(session=MockSession(), success=ok,pbar=None)).success
                    if case == 'before_end':
                        print(table.splitlines()[0])
                        raise KeyboardInterrupt()
                    print(table,end='')
                    if case == 'export':
                        (next((root/'run').iterdir())/'exports').write_text('simulated output conflict')
                    if case == 'single_export':
                        (Path(args.result_dir)/'result.json').touch()
                    if case == 'after_end':
                        self.assertTrue((next((root/'run').iterdir())/'vllm-report.txt').is_file())
                        raise KeyboardInterrupt()
                    return {'date':'stamp','completed':successful}
                serve.main = benchmark
                benchmarks = ModuleType('vllm.benchmarks')
                benchmarks.serve = serve
                config = root/'config.json'
                config.write_text(json.dumps({'vllm_bench_serve': {
                    'model':'fixture','save_result':case=='export','result_dir':'metrics',
                    'header':['test=secret-value']}}))
                if case == 'single_export':
                    config.write_text(json.dumps({'bench':['--model','fixture','--save-result',
                        '--result-dir','metrics','--result-filename','result.json']}))
                with patch.dict(sys.modules, {'vllm.benchmarks':benchmarks}), patch('perf_bench_serve.version',return_value='0.34.0'):
                    self.assertEqual(main(['--config',str(config),'--output',str(root/'run')]),code)
                out = next((root/'run').iterdir())
                summary = json.loads((out/'summary.json').read_text())
                self.assertEqual(summary['overall_status'],status)
                self.assertEqual((out/'vllm-report.txt').exists(),want_report)
                self.assertNotIn('secret-value',(out/'setup.json').read_text())
                self.assertEqual(summary['requests']['selected'],0 if case=='empty' else 3)
                self.assertEqual(summary['requests']['dispatched'],0 if case in ('empty','readiness') else 3)
                if case == 'single_export':
                    self.assertEqual(summary['measurement_status'], 'complete')
                if case in ('export','single_export'):
                    self.assertEqual(summary['traffic_status'], 'complete')
                    self.assertEqual(summary['artifacts']['export'],'failed')
                    self.assertTrue((out/'vllm-result.json').is_file())

    def test_export_paths_and_inputs_are_separate(self):
        from run_inputs import create_output
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root/'nas'
            inputs.mkdir()
            config = inputs/'launch.json'
            original = b'{"mode":"fixture"}'
            config.write_bytes(original)
            alias = root/'alias'
            alias.symlink_to(inputs, target_is_directory=True)
            for dest in (config,inputs/'run',alias/'run'):
                with self.assertRaises(ValueError):
                    create_output(dest.resolve(), [config, inputs])
            self.assertEqual(config.read_bytes(),original)
            self.assertEqual(list(inputs.iterdir()),[config])
            output = root/'outputs/run'
            create_output(output,[config,inputs])
            with self.assertRaises(FileExistsError):
                create_output(output,[config,inputs])

    def test_config_overwrite_is_rejected_before_requests(self):
        benchmarks = ModuleType('vllm.benchmarks')
        serve = ModuleType('serve')
        benchmarks.serve = serve
        serve.add_cli_args = register
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules,{'vllm.benchmarks':benchmarks}), patch('perf_bench_serve.version',return_value='0.34.0'):
            root = Path(directory)
            config = root/'launch.json'
            for i,(dest,filename) in enumerate(((str(root),config.name),('../',config.name),('nested',str(config)),('nested','../../launch.json'))):
                with self.subTest(dest=dest,filename=filename):
                    raw = json.dumps({'vllm_bench_serve':{'model':'fixture','save_result':True,'result_dir':dest,'result_filename':filename}})
                    config.write_text(raw)
                    output = root/f'run-{i}'
                    self.assertEqual(main(['--config',str(config),'--output',str(output)]),1)
                    self.assertEqual(config.read_text(),raw)
                    self.assertFalse((next(output.iterdir())/'exports').exists())

    def test_export_creates_only_new_files(self):
        from perf_bench_serve import export_result
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ',SAVE_TO_PYTORCH_BENCHMARK_FORMAT=''):
            path = Path(directory)/'result.json'
            export_result(None,path,{'completed':1},{})
            with self.assertRaises(FileExistsError):
                export_result(None,path,{'completed':2},{})
            self.assertEqual(json.loads(path.read_text()),{'completed':1})

    def test_timestamp_runs_are_unique_and_network_storage_rejected(self):
        from concurrent.futures import ThreadPoolExecutor
        from run_inputs import create_run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'results'
            with ThreadPoolExecutor(max_workers=8) as pool:
                runs = list(pool.map(lambda _: create_run(root, []), range(20)))
            self.assertEqual(len(set(runs)), 20)
            self.assertTrue(all(p.parent == root.resolve() and p.is_dir() for p in runs))
            with patch('run_inputs.sys.platform', 'linux'), patch('pathlib.Path.read_bytes',
                    return_value=b'1 0 0:1 / / rw - nfs server:/share rw\n'):
                with self.assertRaisesRegex(ValueError, 'local storage'):
                    create_run(root/'nas-output', [])
            self.assertFalse((root/'nas-output').exists())

    def test_macos_checks_volume_type_before_creating_run(self):
        from run_inputs import create_run
        with tempfile.TemporaryDirectory() as directory, patch('run_inputs.sys.platform', 'darwin'):
            volume = Path(directory).resolve()/'volume with spaces'
            volume.mkdir()
            alias = volume.parent/'alias'
            alias.symlink_to(volume, target_is_directory=True)
            for fs_type in ('smbfs', 'nfs', 'apfs'):
                with self.subTest(fs_type=fs_type):
                    payload = {'storage-system-information': {'filesystem': [{'type': fs_type}]}}
                    output = alias/'new'/fs_type
                    with patch('subprocess.check_output', return_value=json.dumps(payload).encode()) as probe:
                        if fs_type == 'apfs':
                            self.assertTrue(create_run(output, []).is_dir())
                        else:
                            with self.assertRaisesRegex(ValueError, fs_type):
                                create_run(output, [])
                            self.assertFalse(output.parent.exists())
                        probe.assert_called_once_with(['/bin/df', '--libxo', 'json', '-Y', str(volume)])

            with patch('subprocess.check_output', return_value=b'{}'), self.assertRaisesRegex(ValueError, 'filesystem type'):
                create_run(alias/'unidentified', [])
            self.assertFalse((alias/'unidentified').exists())

    def test_output_inside_a_second_bind_mount_of_the_input(self):
        from run_inputs import create_output
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            nas, alias = base/'nas', base/'writable'
            nas.mkdir()
            alias.mkdir()
            mounts = [(nas,b'0:42',Path('/share/model')), (alias,b'0:42',Path('/share/model/subdir'))]
            with patch('run_inputs.filesystem_locations',return_value=mounts):
                with self.assertRaisesRegex(ValueError,'overlaps input'):
                    create_output(alias/'new',[nas])
            self.assertFalse((alias/'new').exists())
