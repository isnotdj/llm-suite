"""Run JSON-configured benchmarks with the pinned upstream serving CLI."""
import argparse
import hashlib
from copy import copy
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
import sys
from datetime import datetime
from urllib.parse import urlsplit
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from model_http import bench_headers, bench_secrets, parse_base_url, redact_values
from perf_resources import artifact_signature
from run_journal import atomic_json
from run_inputs import ProgressStream


class BenchmarkArgumentError(ValueError):
    """A public configuration diagnostic that omits benchmark argument values."""


class BenchmarkArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse diagnostics interpolate raw argv, which can contain credentials.
        for flag in self._option_string_actions:
            if message.startswith(f'argument {flag}:'):
                raise BenchmarkArgumentError(f'Invalid benchmark argument {flag}') from None
        raise BenchmarkArgumentError('Invalid benchmark arguments; check option names and argument grouping') from None


def canonical_option(token):
    # vLLM accepts underscores in the option name. Values and nested JSON keys are literal.
    if not token.startswith('--'):
        return token
    name, equals, value = token.partition('=')
    base, dot, nested = name.partition('.')
    return base.replace('_', '-') + dot + nested + equals + value


def benchmark_parser(serve, *, cli=False):
    parser_type = BenchmarkArgumentParser
    if cli:
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        class NativeArgumentParser(FlexibleArgumentParser):
            error = BenchmarkArgumentParser.error

            def add_argument(self, *flags, **kwargs):
                if '--header' in flags:
                    kwargs['action'] = 'extend'  # Common and profile headers share the ordered CLI.
                return super().add_argument(*flags, **kwargs)

        parser_type = NativeArgumentParser
    parser = parser_type(prog='vllm bench serve', allow_abbrev=False)
    serve.add_cli_args(parser)
    if '--endpoint-type' not in parser._option_string_actions:
        parser.add_argument('--endpoint-type', dest='backend', default=argparse.SUPPRESS,
                            choices=parser._option_string_actions['--backend'].choices, help=argparse.SUPPRESS)
    return parser


def parse_options(parser, options):
    if not isinstance(options, dict):
        raise ValueError('vllm_bench_serve must be a JSON object')
    # Use registration order: upstream validates dataset_path against dataset_name.
    registered = {flag: action for action in parser._actions
                  for flag in action.option_strings if flag.startswith('--') and flag != '--help'}
    supplied = {}
    for key, value in options.items():
        if key == 'seed' and type(value) is not int:
            raise ValueError('vllm_bench_serve.seed must be a JSON integer')
        flag = '--' + key.replace('_', '-')
        if flag not in registered:
            raise ValueError(f'Unknown vllm_bench_serve option: {key}')
        if flag in supplied:
            raise ValueError(f'Duplicate option: {flag}')
        supplied[flag] = value

    argv = []
    for flag, action in registered.items():
        if flag not in supplied:
            continue
        value = supplied[flag]
        if action.nargs == 0:
            if not isinstance(value, bool):
                raise ValueError(f'{flag} requires a JSON boolean')
            if isinstance(action, argparse.BooleanOptionalAction):
                positive = '--' + flag.removeprefix('--').removeprefix('no-')
                negative = '--no-' + positive[2:]
                if positive in supplied and negative in supplied:
                    raise ValueError(f'Specify only one of {positive} and {negative}')
                argv.append(flag if value else (negative if flag == positive else positive))
            elif value:
                argv.append(flag)
        elif action.nargs in ('+', '*'):
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError(f'{flag} requires an array of strings')
            # An element starting with "--" must never become another option.
            if any(parser._parse_optional(v) is not None for v in value):
                raise ValueError(f'{flag} contains a value that would be parsed as a CLI option')
            argv.extend([flag, *value])
        else:
            if value is None or isinstance(value, (bool, list)):
                raise ValueError(f'Invalid value for {flag}')
            if isinstance(value, dict):
                if action.type in (str, float, int, None) and flag != '--random-range-ratio':
                    raise ValueError(f'{flag} requires a scalar')
                value = json.dumps(value)
            argv.append(f'{flag}={value}')
    return parser.parse_args(argv)


def connection_argv(api_url, argv):
    """Apply model defaults to one complete workload, keeping explicit CLI options last."""
    flags = {token.partition('=')[0] for token in argv}
    api_url = api_url.rstrip('/')
    path = urlsplit(api_url).path
    base = api_url[:-3] if path.endswith('/v1') else api_url
    if flags & {'--host', '--port'}:
        if '--base-url' in flags:
            raise ValueError('Choose either --base-url or --host/--port for a benchmark workload')
        return ['--endpoint', path + '/chat/completions', *argv]
    defaults = ['--endpoint', api_url[len(base):] + '/chat/completions']
    if '--base-url' not in flags:
        defaults.extend(['--base-url', base])
    return defaults + argv


def effective_options(args, explicit, profile=None):
    """Resolve the length aliases applied by vLLM 0.34 before it samples."""
    # vLLM writes every alias target, but each sampler only reads its own fields.
    input_fields = {'random_input_len': ('random', 'random-mm', 'random-rerank')}
    output_fields = {
        'random_output_len': ('random', 'random-mm'),
        'sharegpt_output_len': ('sharegpt',),
        'custom_output_len': ('custom', 'custom_audio', 'custom_image'),
        'hf_output_len': ('hf',),
        'spec_bench_output_len': ('spec_bench',),
        'prefix_repetition_output_len': ('prefix_repetition',),
    }
    for alias, targets in (('input_len', input_fields), ('output_len', output_fields)):
        value = getattr(args, alias, None)
        if value is None:
            continue
        for target, datasets in targets.items():
            if profile and args.dataset_name in datasets and target in explicit and getattr(args, target) != value:
                flags = [key.replace('_', '-') for key in (alias, target)]
                raise BenchmarkArgumentError(f'{profile}: --{flags[0]} conflicts with --{flags[1]}')
            setattr(args, target, value)
    if profile:
        for field in ('num_warmups', 'probe_request_rate'):
            if getattr(args, field, 0) != 0:
                raise BenchmarkArgumentError(f"{profile}: --{field.replace('_', '-')} must be zero in staged runs")


def profile_options(args):
    # Only these fields are needed outside the parser for input binding and planning.
    fields = ('model', 'tokenizer', 'dataset_path', 'dataset_name', 'header', 'lora_modules',
              'prefix_repetition_num_prefixes', 'percentile_metrics', 'metric_percentiles',
              'trust_remote_code', 'hf_name')
    return {**{key: getattr(args, key) for key in fields if getattr(args, key, None) is not None},
            '_namespace': args}


def prepare_argv_config(raw, *, public_flags=None):
    """Parse each complete argv with the installed official parser, before creating outputs."""
    from vllm.benchmarks import serve
    from perf_native_stages import options, positive

    positive(raw.get('sample_workers', 1), 'sample_workers')

    parser = benchmark_parser(serve, cli=True)
    if public_flags is not None:
        public_flags.update(set(parser._option_string_actions) -
                            {'--header', '--metadata', '--base-url', '--endpoint', '--host'})
    base = raw.pop('bench')
    model_api_url = raw.pop('model_api_url', None)

    model_headers = raw.pop('model_headers', None)
    if model_headers is None:
        model_headers = {}
    if not isinstance(model_headers, dict):
        raise ValueError('model_headers must be a header mapping')
    def parse(argv, profile=None):
        argv = [canonical_option(token) for token in argv]
        # The suite owns configuration loading. Only serving options may enter this parser.
        if '--config' in argv or any(token in ('-h', '--help') or token.startswith('--help=') for token in argv):
            raise ValueError('Expected benchmark serving options')
        if model_api_url is not None:
            argv = connection_argv(model_api_url, argv)
        if profile is not None:
            options({token.partition('=')[0][2:]: True for token in argv if token.startswith('--')})
        try:
            namespace = parser.parse_args(argv)
        except BenchmarkArgumentError:
            raise
        except (ValueError, IndexError, TypeError, SystemExit):
            raise BenchmarkArgumentError('Invalid benchmark arguments') from None
        entries = [f'{name}={value}' for name, value in model_headers.items()]
        headers = bench_headers(entries + (namespace.header or []))
        if headers:
            namespace.header = [f'{name}={value}' for name, value in headers.items()]
        explicit = {token.partition('=')[0][2:].replace('-', '_') for token in argv if token.startswith('--')}
        effective_options(namespace, explicit, profile)
        return profile_options(namespace)

    if 'profiles' not in raw:
        single = {'vllm_bench_serve': dict(parse(base), _single=True)}
        if 'sample_workers' in raw:
            single['sample_workers'] = raw['sample_workers']
        return single
    profiles = [dict(name=p['name'], vllm_bench_serve=parse(base + p['bench'], p['name']))
                for p in raw.pop('profiles')]
    return dict(raw, profiles=profiles, vllm_bench_serve={})


def result_metrics(result):
    return {key: result[key] for key in ('output_throughput', 'p95_ttft_ms', 'p95_tpot_ms') if key in result}


def count_checksum(summary):
    # Compact official output omits output_lens. Bind observed counts to this result and round.
    payload = [summary['run_id'], summary['sequence'], summary['artifact_signatures']['result'], summary['requests']]
    if 'setup_signature' in summary:
        payload.append(summary['setup_signature'])
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def export_manifest_checksum(summary):
    payload = [summary.get('count_sha256'), summary.get('export_files')]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def prepare_benchmark_address(args):
    """Set the service root used by vLLM for both measured and profiler requests."""
    from yarl import URL
    if args.base_url is None and '/' in args.host:
        raise ValueError('--host must contain only the hostname or bracketed IPv6 address')
    base = args.base_url if args.base_url is not None else f'http://{args.host}:{args.port}'
    # v0.11 concatenates strings and checks for a literal lowercase https://
    # when creating its TLS connector. Pass the validated spelling to vLLM.
    base = parse_base_url(base, 'Benchmark base URL').geturl().rstrip('/')
    if not args.endpoint.startswith('/') or args.endpoint.startswith('//'):
        raise ValueError('--endpoint must be a path starting with a single slash')
    if '?' in args.endpoint or '#' in args.endpoint:
        raise ValueError('--endpoint must be a path without a query or fragment (vLLM 0.34.0)')
    try:
        origin = URL(base).origin()
        destination = URL(base + args.endpoint).origin()
    except ValueError:
        raise ValueError('Invalid benchmark base URL or endpoint') from None
    if origin.scheme not in ('http', 'https') or destination != origin:
        raise ValueError('Benchmark endpoint must use the configured HTTP(S) origin')
    args.base_url = base
    return origin


# These native adapters put one conversation in "messages". The other
# pooling adapters accept lists as "input" or as a rerank query and documents.
CHAT_EMBEDDINGS = ('openai-embeddings-chat', 'openai-embeddings-clip', 'openai-embeddings-vlm2vec')
POOLING_PATHS = {
    **dict.fromkeys(CHAT_EMBEDDINGS, '/embeddings'),
    'openai-embeddings': '/embeddings', 'infinity-embeddings': '/embeddings',
    'infinity-embeddings-clip': '/embeddings', 'vllm-pooling': '/pooling', 'vllm-rerank': '/rerank',
}


GENERATION_PATHS = {
    'openai': ('/completions',), 'vllm': ('/completions',),
    'openai-chat': ('/chat/completions',), 'openai-audio': ('/transcriptions', '/translations'),
    'openai-responses': ('/responses',),
}


def validate_request_mode(args, *, staged):
    path = urlsplit(args.base_url + args.endpoint).path
    backend = args.backend
    # Only the generation backends accepted by the 0.11 adapter used endpoint-based dispatch.
    if path.endswith('/v1/embeddings') and backend in ('openai', 'vllm', 'openai-chat', 'openai-audio'):
        backend = 'openai-embeddings'
    pooling = backend in POOLING_PATHS
    if staged and pooling:
        raise ValueError('Staged benchmarks require generation requests; use single-run mode for embeddings')
    if pooling and args.goodput:
        raise ValueError('--goodput requires generation requests')
    if backend in ('openai', 'vllm') and path.endswith('/chat/completions'):
        raise ValueError(f'{backend} sends prompt to /completions; use openai-chat for /chat/completions')
    suffixes = (POOLING_PATHS[backend],) if pooling else GENERATION_PATHS[backend]
    if not path.endswith(suffixes):
        raise ValueError(f'{backend} benchmark URL must end with {" or ".join(suffixes)}')
    if getattr(args, 'skip_tokenizer_init', False):
        if staged:
            raise ValueError('--skip-tokenizer-init is incompatible with staged TTFT and TPOT measurement')
        if args.dataset_name not in ('custom', 'custom_image', 'custom_audio'):
            raise ValueError(f'--skip-tokenizer-init is incompatible with the {args.dataset_name} sampler')
    if (args.dataset_name in ('random', 'random-mm', 'random-rerank', 'prefix_repetition')
            and getattr(args, 'dataset_path', None) is not None):
        raise ValueError(f'--dataset-path is incompatible with {args.dataset_name}')
    if args.dataset_name == 'timed_trace' and backend not in ('openai', 'vllm'):
        raise ValueError('timed_trace requires an openai or vllm completions backend')
    if getattr(args, 'self_timed', None) is not None and args.dataset_name != 'timed_trace':
        raise ValueError('--self-timed/--no-self-timed requires timed_trace')
    if args.request_id_prefix and (not args.request_id_prefix.isascii() or
                                   not args.request_id_prefix.isprintable() or args.request_id_prefix[0] == ' '):
        raise ValueError('--request-id-prefix must form a printable ASCII header without leading whitespace')
    num_prompts = getattr(args, 'num_prompts', None)
    if args.dataset_name == 'random-rerank' and args.no_reranker and (
            num_prompts <= 1 or args.random_batch_size <= 1):
        raise ValueError('random-rerank with --no-reranker requires --num-prompts and --random-batch-size '
                         f'both above 1 (got --num-prompts={num_prompts}, --random-batch-size={args.random_batch_size})')
    # These native samplers interpret a nonpositive count as all records.
    full_dataset = args.dataset_name in ('custom', 'custom_audio', 'custom_image', 'spec_bench', 'speed_bench')
    if num_prompts is not None and num_prompts <= 0 and (staged or not full_dataset):
        raise ValueError('--num-prompts must be positive')
    if (getattr(args, 'ready_check_timeout_sec', None) or 0) < 0:
        raise ValueError('--ready-check-timeout-sec must be nonnegative')
    if args.dataset_name in ('random', 'random-mm'):
        ratio = args.random_range_ratio
        if isinstance(ratio, (float, int)):
            ratios = (ratio,)
        else:
            from vllm.benchmarks.datasets.datasets import _parse_range_ratio
            from vllm.benchmarks.datasets.utils import _resolve_range_ratios
            try:
                ratios = _resolve_range_ratios(_parse_range_ratio(ratio) if isinstance(ratio, str) else ratio)
            except (ValueError, TypeError, OverflowError):
                raise ValueError('--random-range-ratio requires a number or numeric input and output values') from None
        if not all(0 <= value < 1 for value in ratios):
            raise ValueError('--random-range-ratio must be in [0, 1)')
        if args.random_input_len < 0 or args.random_prefix_len < 0 or args.random_output_len < 1:
            raise ValueError('Random input and prefix lengths must be nonnegative and output length must be positive')
    if args.random_batch_size < 1:
        raise ValueError('--random-batch-size must be a positive integer')
    if args.random_batch_size > 1 and not (pooling and args.dataset_name in ('random', 'random-rerank')):
        raise ValueError('--random-batch-size above 1 requires a batched pooling workload')
    if backend in CHAT_EMBEDDINGS and (args.random_batch_size > 1 or args.dataset_name == 'random-rerank'):
        raise ValueError(f'{backend} expects a single conversation, not a list of prompts')
    if args.dataset_name == 'random' and backend == 'vllm-rerank':
        # The first prompt in each native random batch is the query, the rest are documents.
        if args.random_batch_size == 1 or num_prompts % args.random_batch_size == 1:
            raise ValueError('random rerank requires a query and at least one document in every batch')
    if args.dataset_name == 'random-mm' and backend != 'openai-chat':
        raise ValueError('random-mm requires the openai-chat backend')
    if args.dataset_name == 'random-mm':
        from vllm.benchmarks.datasets import RandomMultiModalDataset
        limits = args.random_mm_limit_mm_per_prompt
        buckets = args.random_mm_bucket_config
        if (not isinstance(limits, dict) or any(type(v) is not int or v < 0 for v in limits.values())
                or args.random_mm_base_items_per_request < 0):
            raise ValueError('Random multimodal item counts and limits must be nonnegative integers')
        if any(min(shape) < 1 or not math.isfinite(weight) for shape, weight in buckets.items()):
            raise ValueError('Random multimodal buckets require positive dimensions and finite weights')
        # Reuse the pinned sampler's static checks without loading a tokenizer or sampling any media.
        RandomMultiModalDataset(random_seed=args.seed).get_mm_item_sampling_params(
            args.random_mm_base_items_per_request, args.random_mm_num_mm_items_range_ratio, limits, buckets)
    audio_input = args.dataset_name == 'custom_audio' and args.backend == 'openai-audio'
    if args.dataset_name == 'hf':
        from vllm.benchmarks.datasets import ASRDataset
        audio_input = any(value in ASRDataset.SUPPORTED_DATASET_PATHS
                          for value in (args.hf_name, args.dataset_path))
    if audio_input != (backend == 'openai-audio'):
        raise ValueError('Audio requests require the openai-audio backend and an ASR dataset')
    return backend


def prepare_percentiles(args, *, staged):
    default = 'e2el' if args.backend in POOLING_PATHS else 'ttft,tpot,itl'
    metrics = [name.strip() for name in (args.percentile_metrics or default).split(',')]
    allowed = {'ttft', 'tpot', 'itl', 'e2el', 'client_queue_time', 'e2el_including_client_queue'}
    if set(metrics) - allowed:
        raise ValueError('--percentile-metrics must select from ' + ', '.join(sorted(allowed)))

    percentiles = [item.strip() for item in args.metric_percentiles.split(',')]
    try:
        valid = all(0 <= float(item) <= 100 for item in percentiles)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError('--metric-percentiles must be comma-separated numbers within [0, 100]')
    if staged:
        metrics.extend(('ttft', 'tpot'))
        percentiles.append('95')
    args.percentile_metrics = ','.join(dict.fromkeys(metrics))
    args.metric_percentiles = ','.join(dict.fromkeys(percentiles))


def validate_arrival_rate(args):
    if not args.request_rate > 0:
        raise ValueError('--request-rate must be positive (inf for unlimited)')
    if not args.burstiness > 0:
        raise ValueError('--burstiness must be positive (inf for fixed intervals)')
    start, end = args.ramp_up_start_rps, args.ramp_up_end_rps
    if args.ramp_up_strategy is None:
        if start is not None or end is not None:
            raise ValueError('Ramp-up RPS bounds require --ramp-up-strategy')
        return
    if args.request_rate != math.inf:
        raise ValueError('--ramp-up-strategy cannot be combined with a finite --request-rate')
    if start is None or end is None or not 0 < start <= end:
        raise ValueError('Ramp-up requires both RPS bounds with 0 < start <= end')


def run_native(raw, root, stage, validate_only, summary, *, measured_count=None, staged=False):
    from perf_native_stages import positive
    if raw.keys() - {'sample_workers'} != {'vllm_bench_serve'} or stage != 'all':
        raise ValueError('Single runs accept vllm_bench_serve and optional sample_workers, without --stage')
    try:
        installed = version('vllm').split('+')[0]
    except PackageNotFoundError as exc:
        raise ValueError('Native benchmarks require vllm==0.34.0. See README for the native Docker command.') from exc
    if installed != '0.34.0':
        raise ValueError(f'Native benchmarks require vllm==0.34.0, found {installed}')
    from vllm.benchmarks import serve

    try:
        opts = raw['vllm_bench_serve']
        if '_namespace' in opts:
            args = copy(opts['_namespace'])
            for key, value in opts.items():
                if not key.startswith('_'):
                    setattr(args, key, float(value) if key == 'request_rate' else value)
        else:
            args = parse_options(benchmark_parser(serve), opts)
            effective_options(args, opts)
    except SystemExit as exc:
        raise ValueError('Invalid vllm_bench_serve options') from exc
    sample_workers = positive(raw.get('sample_workers', 1), 'sample_workers')
    headers = bench_headers(args.header or ())
    if args.header:
        args.header = [f'{name}={value}' for name, value in headers.items()]
    origin = prepare_benchmark_address(args)
    if not 0 <= args.seed < 2**32:
        raise ValueError('--seed must be an integer in [0, 4294967295]')
    validate_arrival_rate(args)
    if args.max_concurrency is not None and args.max_concurrency < 1:
        raise ValueError('--max-concurrency must be a positive integer')
    backend = validate_request_mode(args, staged=staged)
    args.backend = backend
    prepare_percentiles(args, staged=staged)
    for item in getattr(args, 'metadata', None) or []:
        if '=' not in item or not item.partition('=')[0].strip():
            raise ValueError('vllm_bench_serve.metadata requires KEY=VALUE')
    if getattr(args, 'goodput', None):
        # vLLM folds repeated names into a dict. Validate every supplied SLO
        # before an entry can be replaced by a later threshold.
        for pair in args.goodput:
            thresholds = serve.check_goodput_args(argparse.Namespace(goodput=[pair]))
            if not all(math.isfinite(value) for value in thresholds.values()):
                raise ValueError('--goodput thresholds must be finite')
    if getattr(args, 'plot_timeline', False):
        try:
            first, second = args.timeline_itl_thresholds.split(',')
            float(first)
            float(second)
        except ValueError:
            raise ValueError('--timeline-itl-thresholds requires two comma-separated numbers') from None
    export_dir = Path(args.result_dir or '.')
    export = bool(args.save_result or args.append_result)
    plots = [suffix for flag, suffix in [('plot_timeline', '.timeline.html'), ('plot_dataset_stats', '.dataset_stats.png')]
             if getattr(args, flag, False)]
    export_name = args.result_filename
    single = opts.get('_single', False)
    reserved = set()
    if single:
        from run_inputs import check_output, require_local_output
        directory = (root/export_dir).resolve()
        if export or plots:
            inputs = json.loads(os.environ.get('VLLM_SUITE_INPUTS', '[]'))
            inputs.extend([args.dataset_path, args.tokenizer, args.model, *(args.lora_modules or [])])
            check_output(directory, inputs)
            require_local_output(directory)
            if not directory.is_relative_to(root):
                raise ValueError('result_dir must be inside this run’s perf directory')
            reserved = {root/name for name in ('setup.json', 'summary.json', 'vllm-result.json',
                                                'vllm-report.txt', '.report-rebuild.lock')}
            if any(directory.is_relative_to(path) for path in reserved):
                raise ValueError('Native export directory collides with a suite artifact')
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        if export_dir.is_absolute() or '..' in export_dir.parts:
            raise ValueError('result_dir must be a relative directory inside this run’s exports/')
        directory = root/'exports'/export_dir
    args.result_dir = str(directory)

    # Capture the official generator before installing the plot hook.
    native_filename = getattr(serve, 'compute_result_filename', None)

    plot_paths = []

    def resolve_filename(model_id):
        nonlocal export_name, plot_paths
        if export_name is None:
            naming = copy(args)
            naming.result_dir = None
            naming.save_result = True
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
            export_name = native_filename(naming, model_id, args.label, stamp)
        if export_name in ('', '.', '..') or Path(export_name).name != export_name:
            raise ValueError('result_filename must be a single filename; use result_dir for subdirectories')
        primary = directory/export_name
        plot_paths = [primary.with_suffix(suffix) for suffix in plots]
        if single and (export or plots):
            for path in [primary, primary.with_suffix('.pytorch.json'), *plot_paths]:
                if path in reserved or path.is_symlink() or path.exists():
                    raise ValueError(f'Native export destination is reserved or already exists: {path}')

    if export_name is not None or (export or plots) and args.model is not None:
        resolve_filename(args.model)
    dataset_path = getattr(args, 'dataset_path', None)
    source = None
    if dataset_path and Path(dataset_path).exists():
        from run_inputs import restrict_run_readers
        source = Path(dataset_path).resolve(strict=True)
        restrict_run_readers(root, [dataset_path,source])
        args.dataset_path = str(source)
    options = portable(vars(args))
    # serve.main_async resolves these dataset defaults after parsing. Record them
    # before signing the setup, and let vLLM apply them to its own namespace.
    if args.dataset_name == 'timed_trace' or (args.dataset_name in ('random', 'random-mm')
            and backend in ('openai', 'vllm', 'openai-chat', 'openai-responses')):
        options['ignore_eos'] = True
    if options.get('self_timed') is None:
        options['self_timed'] = args.dataset_name == 'timed_trace'
    if options.get('header'):
        options['header'] = list(headers)
    setup = dict(mode='vllm_bench_serve', vllm_version=installed, api_key_env='OPENAI_API_KEY',
                 options=options, sample_workers=sample_workers)
    if measured_count is not None and (export or plots):
        primary = directory/export_name
        if plot_paths:
            setup['plot_exports'] = [str(path.relative_to(root)) for path in plot_paths]
        setup['primary_export'] = str((primary if export else plot_paths[0]).relative_to(root))
        setup['export_manifest_format'] = 'sha256-v1'
    if options.get('metadata'):
        setup['options'] = dict(options, metadata=['[REDACTED]'] * len(options['metadata']))
    atomic_json(root/'setup.json', setup)
    if measured_count is not None and not validate_only:
        summary['setup_signature'] = artifact_signature(root/'setup.json')
    counts = dict(selected=None, dispatched=0, successful=0)
    artifacts = dict(report='not_generated', result='not_generated',
                     export='not_generated' if export or plots else 'not_requested')
    summary.update(requests=counts, artifacts=artifacts, traffic_status='not_started')
    if validate_only:
        return 'validated'

    summary.update(overall_status='running', traffic_status='running')
    checkpoint = summary
    if measured_count is not None:
        summary['request_count_status'] = 'unknown'
        checkpoint = dict(summary, requests=dict(selected=None, dispatched=None, successful=None))
    atomic_json(root/'summary.json', checkpoint)
    on_discovery = resolve_filename if (export or plots) and export_name is None else None
    with observe_requests(serve, counts, root, summary, measured_count, origin=origin, headers=headers,
                          backend=backend, sample_workers=sample_workers, on_discovery=on_discovery):
        report = NativeReport(root, artifacts, setup['options'])
        args.save_result = args.append_result = False
        if plots:
            def plot_filename(namespace, model_id, label, current_dt):
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                return str(directory/export_name)

            serve.compute_result_filename = plot_filename
        try:
            with redirect_stdout(report), redirect_stderr(ProgressStream(sys.stderr)):
                result = serve.main(args)
        finally:
            if plots:
                serve.compute_result_filename = native_filename
            report.close()
            args.save_result, args.append_result = options['save_result'], options['append_result']
        status = archive_measurement(serve, args, root, result, counts, artifacts, summary,
                                     options, export, export_name, single, measured_count, plot_paths)
    return status


def archive_measurement(serve, args, root, result, counts, artifacts, summary, options,
                        export, export_name, single, measured_count, plot_paths=()):
    publish = bool(export or plot_paths)
    traffic_status = 'failed'
    selected, sent, successful = counts['selected'], counts['dispatched'], counts['successful']
    consistent = (selected is not None and 0 <= successful <= sent <= selected
                  and successful == result.get('completed'))
    if consistent and successful:
        traffic_status = 'complete' if successful == selected else 'incomplete'
    summary['traffic_status'] = traffic_status
    if artifacts['report'] != 'complete':
        raise ValueError('vLLM returned without a complete serving benchmark report')
    if isinstance(result.get('errors'), list):
        secrets = bench_secrets(vars(args))
        result['errors'] = [redact_values(error, secrets) if isinstance(error, str) else error
                            for error in result['errors']]
    artifacts['result'] = 'failed'
    # Keep the suite archive strict JSON and leave native exports in vLLM's format.
    archived = dict(result, burstiness='inf') if result.get('burstiness') == math.inf else result
    atomic_json(root/'vllm-result.json', archived)
    artifacts['result'] = 'complete'
    if not consistent:
        raise ValueError('vLLM request counts could not be reconciled')
    if measured_count is not None:
        summary['metrics'] = result_metrics(result)
        summary['artifact_signatures'] = {key: artifact_signature(root/filename) for key, filename in
                                          [('report', 'vllm-report.txt'), ('result', 'vllm-result.json')]}
        summary['count_sha256'] = count_checksum(summary)
        summary['request_count_status'] = 'final'
    if measured_count is not None or single:
        summary['measurement_status'] = traffic_status
        summary['overall_status'] = 'export_pending' if publish else traffic_status
        artifacts['export'] = 'pending' if publish else 'not_requested'
        atomic_json(root/'summary.json', summary)
    if publish:
        artifacts['export'] = 'failed'
        if single:
            summary['export_dir'] = args.result_dir
        else:
            (root/'exports').mkdir(mode=0o700, exist_ok=True)
        path = Path(args.result_dir)/export_name
        path.parent.mkdir(parents=True, exist_ok=True)
        files = export_result(serve, path, result, options) if export else []
        files.extend(plot_paths)
        summary['export_files'] = {str(f.relative_to(root)): artifact_signature(f) for f in files}
        if measured_count is not None:
            summary['export_manifest_sha256'] = export_manifest_checksum(summary)
        artifacts['export'] = 'complete'
        summary['export_path'] = str(files[0])
    if measured_count is not None:
        if publish:
            summary['overall_status'] = traffic_status
            atomic_json(root/'summary.json', summary)
        return traffic_status
    if not successful:
        raise ValueError('No successful measured requests')
    return traffic_status


def portable(value):
    # Native multimodal defaults contain tuple keys, and unlimited RPS is inf.
    if isinstance(value, dict):
        return {str(key): portable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [portable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@contextmanager
def observe_requests(serve, counts, root, summary, measured_count=None, *, origin, headers=None, backend=None,
                     sample_workers=1, on_discovery=None):
    # Warmups also carry pbar. Only count dispatches after the measured
    # request iterator starts. Readiness, probes and profiler calls omit pbar.
    arrivals = getattr(serve, 'get_request', None)
    measuring = arrivals is None

    async def measured_arrivals(*args, **kwargs):
        nonlocal measuring
        measuring = True
        async for item in arrivals(*args, **kwargs):
            yield item
    native_samples = serve.get_samples
    get_samples = native_samples
    backends = serve.ASYNC_REQUEST_FUNCS
    from multidict import CIMultiDict
    # Upstream removes output_lens from compact JSON after computing its report.
    # Count the lengths it actually used for TPOT before that optional removal.
    def checkpoint():
        snapshot = summary
        if measured_count is not None and summary.get('request_count_status') != 'final':
            snapshot = dict(summary, requests=dict(selected=counts['selected'], dispatched=None, successful=None))
        atomic_json(root/'summary.json', snapshot)

    if measured_count is not None:
        benchmark = serve.benchmark

        async def measured_benchmark(*args, **kwargs):
            result = await benchmark(*args, **kwargs)
            counts['tpot_samples'] = sum(length > 1 for length in result['output_lens'])
            return result

    discovered_model = None
    discover = getattr(serve, 'get_first_model_from_server', None)
    observe_discovery = discover is not None and (sample_workers > 1 or on_discovery is not None)

    async def discover_model(*args, **kwargs):
        nonlocal discovered_model
        model = await discover(*args, **kwargs)
        discovered_model = model[1]  # vLLM uses the returned root to load the tokenizer.
        if on_discovery is not None:
            on_discovery(discovered_model)
        return model

    if sample_workers > 1:
        def get_samples(args, tokenizer):
            if args.dataset_name == 'random' and args.num_prompts > 1 and tokenizer is not None:
                from perf_random_samples import parallel_samples
                tokenizer_id = args.tokenizer if args.tokenizer is not None else (
                    args.model if args.model is not None else discovered_model)
                return parallel_samples(args, tokenizer, sample_workers, tokenizer_id)
            return native_samples(args, tokenizer)

    def selected(*args, **kwargs):
        samples = get_samples(*args, **kwargs)
        counts['selected'] = len(samples)
        checkpoint()
        if measured_count is not None and len(samples) != measured_count:
            raise ValueError(f'vLLM selected {len(samples)} requests; this stage requires {measured_count}')
        if not samples:
            raise ValueError('No benchmark requests selected')
        if backend in ('openai', 'vllm', 'openai-embeddings') and any(
                getattr(sample, 'multi_modal_data', None) for sample in samples):
            raise ValueError(f'{backend} cannot send sampled image, video or audio content')
        return samples

    extra_headers = headers or {}

    # 0.34 also opens sessions for /tokenize, model discovery, metrics and
    # profiler calls. Scope the defaults and redirect guard to this serve module.
    native_http = getattr(serve, 'aiohttp', None)

    class BenchmarkHTTP:
        def __getattr__(self, name):
            return getattr(native_http, name)

        def ClientSession(self, **kwargs):
            from model_http import ModelOriginError

            async def same_origin(request, handler):
                if request.url.origin() != origin:
                    raise ModelOriginError('Cross-origin model redirect refused')
                return await handler(request)

            defaults = CIMultiDict(extra_headers)
            key = os.environ.get('OPENAI_API_KEY')
            if key:
                defaults.setdefault('Authorization', f'Bearer {key}')
            return native_http.ClientSession(**kwargs, headers=defaults, middlewares=(same_origin,))

    class ModelSession:
        # Keep origin validation and dispatch accounting at the HTTP boundary.
        def __init__(self, session, measured):
            self.measured = measured
            self.session = session

        def post(self, *, headers, **kwargs):
            from model_http import model_post
            # Some upstream paths omit extra_headers. Apply configured values,
            # preserving the request ID chosen by the native generation handler.
            merged = CIMultiDict(headers)
            merged.update(extra_headers)
            if 'x-request-id' in headers:
                merged['x-request-id'] = headers['x-request-id']
            return model_post(self.session, origin=origin, headers=merged,
                              on_dispatch=record_dispatch if self.measured else None, **kwargs)

    def record_dispatch():
        counts['dispatched'] += 1

    def observe(fn):
        async def request(*args, **kwargs):
            measured = measuring and 'pbar' in kwargs
            if 'session' in kwargs:
                kwargs['session'] = ModelSession(kwargs['session'], measured)
            if not measured:
                return await fn(*args, **kwargs)
            output = await fn(*args, **kwargs)
            if output.success:
                counts['successful'] += 1
            return output
        return request

    try:
        if observe_discovery:
            serve.get_first_model_from_server = discover_model
        if measured_count is not None:
            serve.benchmark = measured_benchmark
        if native_http is not None:
            serve.aiohttp = BenchmarkHTTP()
        if arrivals is not None:
            serve.get_request = measured_arrivals
        serve.get_samples = selected
        serve.ASYNC_REQUEST_FUNCS = {name: observe(fn) for name, fn in backends.items()}
        yield
    finally:
        if observe_discovery:
            serve.get_first_model_from_server = discover
        if native_http is not None:
            serve.aiohttp = native_http
        if arrivals is not None:
            serve.get_request = arrivals
        serve.get_samples, serve.ASYNC_REQUEST_FUNCS = native_samples, backends
        if measured_count is not None:
            serve.benchmark = benchmark


class NativeReport:
    def __init__(self, root, artifacts, public_options):
        self.console = ProgressStream(sys.stdout)
        self.public_options = public_options
        self.destination = root/'vllm-report.txt'
        self.artifacts = artifacts
        self.pending = ''
        self.file = None

    def write(self, text):
        # vLLM prints its argparse Namespace before starting the benchmark.
        # Use the same sanitized parameters as setup.json for that diagnostic.
        visible = str(argparse.Namespace(**self.public_options)) if text.startswith('Namespace(') else text
        self.console.write(visible)
        self.pending += visible
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            if self.file is None:
                if self.artifacts['report'] == 'complete' or line.strip('= ') != 'Serving Benchmark Result':
                    continue
                self.artifacts['report'] = 'partial'
                self.file = NamedTemporaryFile(mode='w', encoding='utf-8',
                                              dir=self.destination.parent, delete=False)
            try:
                self.file.write(line+'\n')
                if line == '='*50:
                    self.file.close()
                    Path(self.file.name).replace(self.destination)
                    self.artifacts['report'] = 'complete'
                    self.file = None
            except OSError:
                self.artifacts['report'] = 'failed'
                raise
        return len(text)

    def flush(self):
        self.console.flush()
        if self.file:
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
            Path(self.file.name).unlink(missing_ok=True)


def export_result(serve, path, result, options):
    # A new run has no previous records. Both upstream save and append begin
    # with the same first JSON record. Publish only after serialization succeeds.
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp)/path.name
        with staged.open('x', encoding='utf-8') as stream:
            json.dump(result, stream)
        os.link(staged, path)
        published = [path]
        if os.environ.get('SAVE_TO_PYTORCH_BENCHMARK_FORMAT'):
            serve.save_to_pytorch_benchmark_format(argparse.Namespace(**options), result, str(staged))
            sidecar = staged.with_suffix('.pytorch.json')
            if sidecar.is_file():
                destination = path.with_suffix('.pytorch.json')
                os.link(sidecar, destination)
                published.append(destination)
        return published


def inspect_workloads(payload):
    from perf_native_stages import native_inputs
    flags = set()
    parsed = prepare_argv_config(dict(payload), public_flags=flags)
    return dict(inputs=native_inputs(parsed), public_flags=sorted(flags))


if __name__ == '__main__':
    # Native libraries may print to stdout. Keep the preflight reply on its own fd.
    with os.fdopen(int(sys.argv[1]), 'w') as manifest:
        try:
            reply = inspect_workloads(json.load(sys.stdin))
        except BenchmarkArgumentError as exc:
            reply = dict(error=str(exc))
        except ImportError as exc:
            reply = dict(error=f'Cannot load the native benchmark dependency {exc.name}')
        except (ValueError, TypeError, IndexError, KeyError, SystemExit):
            reply = dict(error='Invalid benchmark arguments; check option names, values and grouping')
        json.dump(reply, manifest)
