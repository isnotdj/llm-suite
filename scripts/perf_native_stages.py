"""Sequence independent vLLM bench serve calls. vLLM owns sampling, traffic and metrics."""
import asyncio
import hashlib
import json
import math
import re
import time
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import NamedTuple, Optional
from uuid import uuid4

from model_http import bench_secrets, redact_values
from perf_bench_serve import count_checksum, export_manifest_checksum, portable, result_metrics, run_native
from perf_stage_inputs import freeze_inputs, validate_stage_input_options
from run_inputs import restrict_run_readers
from run_journal import atomic_json


class Selection(NamedTuple):
    status: str
    concurrency: Optional[int]
    rules_status: str

    @property
    def can_assess_soak(self):
        # v1/v2 assessed the executed soak without a persisted scan decision.
        return self.status == 'not_recorded' or (self.status == 'committed' and self.rules_status == 'verified')


def positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return value


def levels(values, name):
    if not isinstance(values, list) or not values:
        raise ValueError(f'{name} must be a nonempty array')
    for value in values:
        positive(value, name)
    if len(set(values)) != len(values):
        raise ValueError(f'{name} contains duplicate levels')
    return values


def options(raw):
    if not isinstance(raw, dict):
        raise ValueError('vllm_bench_serve must be an object')
    result = {key.replace('-', '_'): value for key, value in raw.items()}
    if len(result) != len(raw):
        raise ValueError('Duplicate native option after normalizing hyphens')
    controlled = {'num_prompts', 'max_concurrency', 'request_rate', 'ready_check_timeout_sec',
                  'ramp_up_strategy', 'ramp_up_start_rps', 'ramp_up_end_rps', 'profile'}
    if controlled & result.keys():
        raise ValueError(f'Stage orchestration controls {sorted(controlled & result.keys())}')
    return result


def native_inputs(raw):
    """Include per-profile input overrides when checking output isolation."""
    inputs = list(raw['immutable_snapshots']) if isinstance(raw.get('immutable_snapshots'), list) else []
    blocks = [raw.get('vllm_bench_serve')]
    profiles = raw.get('profiles', [])
    if isinstance(profiles, list):
        blocks.extend(p.get('vllm_bench_serve') for p in profiles if isinstance(p, dict))
    for block in blocks:
        if isinstance(block, dict):
            for key, value in block.items():
                if key.replace('-', '_') in ('model', 'tokenizer', 'dataset_path'):
                    inputs.append(value)
                if key.replace('-', '_') == 'lora_modules' and isinstance(value, list):
                    inputs.extend(value)
    return inputs


def workloads(raw):
    allowed = {'sample_workers', 'vllm_bench_serve', 'profiles', 'concurrency', 'requests_per_concurrency',
               'overload_concurrency', 'soak_requests', 'slo', 'immutable_snapshots'}
    if raw.keys() - allowed:
        raise ValueError(f'Unknown native stage fields: {sorted(raw.keys() - allowed)}')
    base = options(raw['vllm_bench_serve'])
    profiles = raw['profiles']
    if not isinstance(profiles, list) or not profiles:
        raise ValueError('profiles must be a nonempty array')
    result = {}
    parser = None
    seen = set()
    for profile in profiles:
        if not isinstance(profile, dict) or profile.keys() - {'name', 'vllm_bench_serve'}:
            raise ValueError('A profile accepts name and vllm_bench_serve')
        name = profile.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name.casefold() in seen | {'inputs'}:
            raise ValueError(f'Invalid or duplicate profile name: {name!r}')
        seen.add(name.casefold())
        override = options(profile.get('vllm_bench_serve', {}))
        opts = {**base, **override}
        if 'header' in base and 'header' in override:
            if not isinstance(base['header'], list) or not isinstance(override['header'], list):
                raise ValueError(f'{name}: --header requires an array of NAME=VALUE strings')
            opts['header'] = base['header'] + override['header']
        if not opts.get('model') or not opts.get('dataset_name'):
            raise ValueError(f'{name}: set native model and dataset_name')
        if '_namespace' not in opts:
            from vllm.benchmarks import serve
            from perf_bench_serve import benchmark_parser, effective_options, parse_options, profile_options
            if parser is None:
                parser = benchmark_parser(serve)
            namespace = parse_options(parser, opts)
            effective_options(namespace, opts, name)
            opts = profile_options(namespace)
        result[name] = opts
    return result


def valid_slo(slo):
    return (isinstance(slo, dict) and set(slo) == {'ttft_ms', 'tpot_ms'}
            and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in slo.values()))


def assess_point(point, slo):
    """Explain whether a completed scan or soak has usable evidence and meets its SLO."""
    if not point.get('requests', {}).get('tpot_samples'):
        return 'no_tpot_samples'
    metrics = point.get('metrics', {})
    keys = ['p95_ttft_ms', 'p95_tpot_ms']
    if point['phase'].startswith('scan-'):
        keys.append('output_throughput')
    for key in keys:
        value = metrics.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            return f'unusable_{key}'
    if metrics['p95_ttft_ms'] > slo['ttft_ms'] or metrics['p95_tpot_ms'] > slo['tpot_ms']:
        return 'slo_exceeded'
    return 'passed'


def planned_rounds(profiles, stage, scan, factor, overload, soak):
    rounds = []

    def add(name, phase, concurrency, count):
        rounds.append(dict(profile=name, phase=phase, concurrency=concurrency, expected=count,
                           sequence=len(rounds) + 1))

    for name in profiles:
        add(name, 'connectivity', 1, 1)
    if stage in ('all', 'scan', 'soak'):
        for name in profiles:
            for c in scan:
                add(name, f'scan-c{c}', c, c * factor)
    if stage in ('all', 'overload'):
        for name in profiles:
            for c in overload:
                for n in range(1, 4):
                    add(name, f'overload-c{c}-r{n}', c, c)
    if stage in ('all', 'soak'):
        for name in profiles:
            add(name, 'soak', None, soak)

    return rounds


def run_stages(raw, root, stage, validate_only, summary):
    summary.update(operation='validate_config', run_id=uuid4().hex)
    profiles = workloads(raw)
    scan = levels(raw.get('concurrency', [1, 2, 4, 8, 16, 32, 64, 128]), 'concurrency')
    factor = positive(raw.get('requests_per_concurrency', 10), 'requests_per_concurrency')
    overload = raw.get('overload_concurrency')
    if overload is not None or stage in ('all', 'overload'):
        levels(overload, 'overload_concurrency')
    soak = positive(raw.get('soak_requests', 1000), 'soak_requests')
    slo = raw.get('slo', {'ttft_ms': 2000, 'tpot_ms': 50})
    if not valid_slo(slo):
        raise ValueError('slo requires positive ttft_ms and tpot_ms')
    sources = [Path(opts['dataset_path']) for opts in profiles.values()
               if opts.get('dataset_path') and Path(opts['dataset_path']).exists()]
    restrict_run_readers(root, sources)
    summary.update(mode='native_stages', profiles={}, overall_status='preparing',
                   stage=stage, concurrency=scan, overload_concurrency=overload,
                   requests_per_concurrency=factor, soak_requests=soak, slo=slo)
    rounds = planned_rounds(profiles, stage, scan, factor, overload, soak)
    counts = {r['expected'] for r in rounds if r['phase'] != 'connectivity'}

    for name, opts in profiles.items():
        validate_stage_input_options(name, opts)
        folder = root/name
        folder.mkdir()
        try:
            run_native({'sample_workers': raw.get('sample_workers', 1), 'vllm_bench_serve': opts}, folder, 'all', True, {}, staged=True)
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from exc
        if opts['dataset_name'] == 'prefix_repetition':
            prefixes = int(opts.get('prefix_repetition_num_prefixes', 10))
            if prefixes < 1 or any(count % prefixes for count in counts):
                raise ValueError(f'{name}: measured request counts must be multiples of prefix_repetition_num_prefixes ({prefixes})')
        summary['profiles'][name] = {'runs': []}
    snapshots = raw.get('immutable_snapshots', [])
    if not isinstance(snapshots, list) or any(not isinstance(p, str) or not Path(p).is_absolute() for p in snapshots):
        raise ValueError('immutable_snapshots requires absolute snapshot paths')
    if validate_only:
        return 'validated'

    summary['operation'] = 'freeze_inputs'
    inputs = freeze_inputs(root, profiles, snapshots)
    plan = dict(schema='native_stages_v5', run_id=summary['run_id'], profiles=list(profiles), stage=stage,
                concurrency=scan, requests_per_concurrency=factor, overload_concurrency=overload,
                soak_requests=soak, slo=slo, near_peak_ratio=0.95, inputs=inputs, rounds=rounds)
    summary['operation'] = 'commit_plan'
    atomic_json(root/'setup.json', plan)
    used_seeds = set()
    for entry in rounds:
        name, phase = entry['profile'], entry['phase']
        summary.update(active_profile=name, phase=phase, operation='create_stage_directory')
        folder = root/name/phase
        folder.mkdir()
        summary['operation'] = 'prepare_stage'
        c = entry['concurrency']
        identity = dict(run_id=plan['run_id'], sequence=entry['sequence'])
        if phase == 'soak':
            selection_status, c, rule_status = read_selection(root, plan, name)
            if selection_status != 'committed' or rule_status != 'verified':
                raise ValueError(f'{name}: scan selection is {selection_status} (rules: {rule_status}); cannot start soak')
            if c is None:
                atomic_json(folder/'summary.json', dict(identity, overall_status='skipped_no_sweet_spot'))
                continue
        child = dict(identity, mode='vllm_bench_serve', overall_status='preparing', concurrency=c, errors=[])
        atomic_json(folder/'summary.json', child)
        params = dict(profiles[name], num_prompts=entry['expected'], max_concurrency=c,
                      request_rate='inf', ready_check_timeout_sec=0)
        if params['dataset_name'] == 'random':
            seed_params = dict(vars(params['_namespace'])) if '_namespace' in params else {}
            seed_params.update({key: value for key, value in params.items() if key != '_namespace'})
            material = json.dumps([portable(seed_params), time.time_ns()], sort_keys=True, separators=(',', ':'),
                                  ensure_ascii=False).encode('utf-8')
            seed = int.from_bytes(hashlib.sha256(material).digest()[:4], 'big')
            while seed in used_seeds:
                seed = (seed + 1) % (2**32)
            used_seeds.add(seed)
            params['seed'] = seed
        if phase == 'connectivity' and params['dataset_name'] == 'prefix_repetition':
            params['prefix_repetition_num_prefixes'] = 1
        try:
            summary['operation'] = 'run_benchmark'
            status = run_native({'sample_workers': raw.get('sample_workers', 1), 'vllm_bench_serve': params}, folder, 'all', False, child,
                                measured_count=entry['expected'], staged=True)
        except (Exception, KeyboardInterrupt, asyncio.CancelledError) as exc:
            # Base recovery on the last successful write, never on speculative memory.
            saved = json.loads((folder/'summary.json').read_text())
            interrupted = isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
            saved['overall_status'] = 'interrupted' if interrupted else 'failed'
            if not saved.get('measurement_status') and 'requests' in child:
                saved['requests'] = dict(child['requests'])
                saved['request_count_status'] = 'partial'
            if saved.get('traffic_status') == 'running':
                saved['traffic_status'] = saved['overall_status']
            if (saved.get('artifacts', {}).get('export') == 'pending' and not interrupted
                    and child.get('artifacts', {}).get('export') == 'failed'):
                saved['artifacts']['export'] = 'failed'
            detail = redact_values(str(exc), bench_secrets(params))
            saved['errors'] = [{'type': type(exc).__name__, 'detail': detail}]
            try:
                atomic_json(folder/'summary.json', saved)
            except OSError:
                if not interrupted:
                    raise
            raise
        if phase == f'scan-c{scan[-1]}':
            summary['operation'] = 'commit_selection'
            commit_selection(root, plan, name)
        if phase == 'connectivity' and status != 'complete':
            raise ValueError(f'{name}: connectivity failed')
    return 'complete'


def stage_record_error(child, schema):
    if not isinstance(child, dict):
        return 'Unreadable stage summary'
    for field in ('artifacts', 'artifact_signatures', 'metrics', 'requests'):
        if field in child and not isinstance(child[field], dict):
            return f'Invalid stage field: {field}'
    for field in ('overall_status', 'measurement_status'):
        if field in child and not isinstance(child[field], str):
            return f'Invalid stage field: {field}'
    artifacts = child.get('artifacts', {})
    if ('export' in artifacts or (schema in ('native_stages_v4', 'native_stages_v5') and child.get('measurement_status'))) and (
            artifacts.get('export') not in ('complete', 'pending', 'failed', 'not_requested', 'not_generated')):
        return 'Invalid stage field: artifacts.export'
    errors = child.get('errors', [])
    if not isinstance(errors, list) or any(not isinstance(e, dict) for e in errors):
        return 'Invalid stage field: errors'
    return None


def export_integrity(folder, child, schema, setup):
    from perf_report_jobs import _inside
    from perf_resources import artifact_signature
    if 'export_files' not in child:
        if schema == 'native_stages_v5':
            return 'invalid'
        # Older runs recorded an absolute destination without a content signature.
        path = child.get('export_path')
        if isinstance(path, str) and Path(path).is_relative_to(folder/'exports'):
            relative = Path(path).relative_to(folder)
            if not _inside(folder, relative).is_file():
                return 'missing'
        return 'unverified'
    files = child['export_files']
    if not isinstance(files, dict) or not files:
        return 'invalid'
    if schema == 'native_stages_v5' and setup is None:
        return 'invalid'
    if setup is not None:
        primary = (setup['primary_export'] if 'primary_export' in setup
                   else historical_primary_export(folder, setup['options'], child))
        if not isinstance(primary, str) or primary not in files:
            return 'invalid'
        if any(name not in files for name in setup.get('plot_exports', [])):
            return 'invalid'
        if 'export_manifest_format' in setup and (
                setup['export_manifest_format'] != 'sha256-v1' or
                child.get('export_manifest_sha256') != export_manifest_checksum(child)):
            return 'invalid'
    for name, expected in files.items():
        relative = Path(name)
        if not relative.is_relative_to('exports') or '..' in relative.parts:
            return 'invalid'
        path = _inside(folder, relative)
        if not path.is_file():
            return 'missing'
        if artifact_signature(path) != expected:
            return 'corrupt'
    return 'verified'


def read_verified_bytes(path, signature):
    if not isinstance(signature, dict) or signature.get('size') != path.stat().st_size:
        return None
    data = path.read_bytes()
    actual = dict(filename=path.name, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    return data if actual == signature else None


def read_round_setup(path, signature):
    if not isinstance(signature, dict):
        return 'missing_signature', None
    if not path.is_file():
        return 'missing', None
    data = read_verified_bytes(path, signature)
    if data is None:
        return 'corrupt', None
    try:
        setup = json.loads(data)
        options = setup['options']
        save, append = options['save_result'], options['append_result']
    except (ValueError, TypeError, KeyError):
        return 'corrupt', None
    if type(save) is not bool or type(append) is not bool:
        return 'corrupt', None
    return 'verified', setup


def historical_primary_export(folder, options, child):
    # Earlier v5 archives recorded the original absolute destination. Match
    # its round-relative suffix so moving the archive does not break rebuilds.
    destination = child.get('export_path')
    files = child.get('export_files')
    if not isinstance(destination, str) or not isinstance(files, dict):
        return None
    target = Path(destination)
    if (not target.is_absolute() or str(target.parent) != options.get('result_dir')
            or options.get('result_filename') not in (None, target.name)):
        return None
    prefix = f'/{folder.parent.name}/{folder.name}/'
    matches = [name for name in files if destination.endswith(prefix + name)]
    return matches[0] if len(matches) == 1 else None


def read_round(root, entry, plan, selection=None):
    from perf_report_jobs import _inside
    schema = plan['schema']
    relative = Path(entry['profile'])/entry['phase']
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', entry[key]) for key in ('profile', 'phase')):
        raise ValueError('Invalid stage path in run plan')
    record = dict(entry)
    filenames = ['summary.json', 'vllm-report.txt', 'vllm-result.json']
    if schema == 'native_stages_v5':
        filenames.append('setup.json')
    paths = {}
    for filename in filenames:
        try:
            paths[filename] = _inside(root, relative/filename)
        except (ValueError, OSError, RuntimeError) as exc:
            if filename == 'setup.json':
                record['setup_integrity'] = 'invalid'
            return dict(record, status='invalid_stage_record', errors=[dict(detail=str(exc))]), None
    child_file = paths['summary.json']
    folder = child_file.parent
    try:
        child = json.loads(child_file.read_text()) if child_file.is_file() else {}
    except ValueError:
        child = None
    error = stage_record_error(child, schema)
    if error:
        return dict(record, status='invalid_stage_record', errors=[dict(detail=error)]), None
    if 'setup_signature' in child and schema != 'native_stages_v5':
        return dict(record, status='invalid_stage_record',
                    errors=[dict(detail='Stage setup signature conflicts with the saved plan version')]), None
    status = child.get('overall_status')
    if schema in ('native_stages_v3', 'native_stages_v4', 'native_stages_v5') and child_file.is_file():
        mismatch = round_mismatch(plan, entry, child, selection)
        if mismatch:
            return dict(record, status='round_mismatch', errors=[dict(detail=mismatch)]), None
    if schema in ('native_stages_v3', 'native_stages_v4', 'native_stages_v5') and not child_file.is_file():
        return dict(record, status='unconfirmed' if folder.exists() else 'not_started_or_unrecorded',
                    request_count_status='unknown', requests=dict(selected=None, dispatched=None, successful=None)), None
    if status is None:
        status = 'unconfirmed' if folder.exists() else 'not_started_or_unrecorded'
    elif status in ('running', 'preparing', 'export_pending'):
        status = 'unconfirmed'
    record.update(status=status)
    for key in ('measurement_status', 'concurrency', 'requests', 'request_count_status', 'metrics', 'errors'):
        if key in child:
            record[key] = child[key]
    if 'measurement_status' not in record and status not in ('not_started_or_unrecorded', 'skipped_no_sweet_spot'):
        record['measurement_status'] = 'unconfirmed'
    record['export_status'] = child.get('artifacts', {}).get('export', 'unknown')
    if record['export_status'] == 'pending':
        record['export_status'] = 'unconfirmed'
    requires_count_status = schema in ('native_stages_v4', 'native_stages_v5')
    if 'request_count_status' not in record:
        if child.get('measurement_status'):
            record['request_count_status'] = 'unknown' if requires_count_status else 'final'
        else:
            selected = child.get('requests', {}).get('selected')
            record.update(request_count_status='unknown',
                          requests=dict(selected=selected, dispatched=None, successful=None))
    setup = None
    if schema == 'native_stages_v5' and child.get('measurement_status'):
        setup_integrity, setup = read_round_setup(paths['setup.json'], child.get('setup_signature'))
        record['setup_integrity'] = setup_integrity
        if setup is not None:
            options = setup['options']
            requested = options['save_result'] or options['append_result'] or bool(setup.get('plot_exports'))
            record['export_requested'] = requested
            export_state = child['artifacts']['export']
            if not requested:
                allowed = ('not_requested',)
            elif child.get('overall_status') in ('complete', 'incomplete'):
                allowed = ('complete',)
            else:
                allowed = ('complete', 'pending', 'failed')
            if export_state not in allowed:
                record['export_integrity'] = 'invalid'
    if record['export_status'] == 'complete' and 'export_integrity' not in record:
        try:
            record['export_integrity'] = export_integrity(folder, child, schema, setup)
        except (ValueError, OSError, RuntimeError):
            record['export_integrity'] = 'invalid'
    report_text = None
    result = None
    integrity = record['artifact_integrity'] = {}
    for key, filename in [('report', 'vllm-report.txt'), ('result', 'vllm-result.json')]:
        path = paths[filename]
        expected = child.get('artifact_signatures', {}).get(key)
        if path.is_file():
            record[key] = str(relative/filename)
            data = None
            if expected is None:
                integrity[key] = ('missing_signature' if schema != 'native_stages_v1' and child.get('measurement_status')
                                  else 'unverified')
            else:
                data = read_verified_bytes(path, expected)
                integrity[key] = 'verified' if data is not None else 'corrupt'
            if key == 'report':
                if integrity[key] == 'unverified':
                    report_text = path.read_bytes()  # Unsigned historical report.
                elif data is None:
                    report_text = f'[{integrity[key]} vllm-report.txt]\n'.encode()
                else:
                    report_text = data
            elif integrity[key] == 'verified' and child.get('measurement_status'):
                result = json.loads(data)
        elif expected or child.get('measurement_status'):
            integrity[key] = 'missing'
    measurement_complete = False
    if record.get('setup_integrity') in ('corrupt', 'missing_signature') or {'corrupt', 'missing_signature'} & set(integrity.values()):
        record['status'] = 'corrupt_artifact'
    elif record.get('setup_integrity') == 'missing' or 'missing' in integrity.values():
        record['status'] = 'missing_artifact'
    elif integrity.get('result') == 'verified' and child.get('measurement_status'):
        record['metrics'] = result_metrics(result)
        counts = child.get('requests', {})
        coverage = counts.get('tpot_samples') if isinstance(counts, dict) else None
        successful = counts.get('successful') if isinstance(counts, dict) else None
        valid = (type(coverage) is int and type(successful) is int and
                 0 <= coverage <= successful == result.get('completed'))
        if schema in ('native_stages_v4', 'native_stages_v5'):
            valid = valid and child.get('count_sha256') == count_checksum(child)
        measurement_complete = valid and child['measurement_status'] == 'complete'
        if not valid:
            record.update(status='invalid_stage_record', errors=[dict(detail='Invalid measurement counts')])
    elif schema in ('native_stages_v1', 'native_stages_v2') and record['status'] == 'complete':
        # Historical runs may only have the stage summary as measurement evidence.
        measurement_complete = True
    count_status = record['request_count_status']
    committed = bool(child.get('measurement_status')) or measurement_complete
    if (count_status not in ('unknown', 'partial', 'final')
            or (committed and count_status != 'final' and (requires_count_status or 'request_count_status' in child))
            or (requires_count_status and count_status == 'final' and not committed)):
        measurement_complete = False
        record['status'] = 'invalid_stage_record'
        record.setdefault('errors', []).append(dict(detail='Request count status conflicts with the measurement commit'))
    rules_match = selection is None or selection.rules_status != 'mismatch'
    scan = entry['phase'].startswith('scan-') and rules_match
    soak = entry['phase'] == 'soak' and selection is not None and selection.can_assess_soak
    if measurement_complete and (scan or soak) and valid_slo(plan.get('slo')):
        record['acceptance'] = assess_point(record, plan['slo'])
    return record, report_text


def select_sweet(points, plan):
    if (len(points) != len(plan['concurrency']) or
            any(p.get('measurement_status') not in ('complete', 'incomplete', 'failed')
                or p['export_status'] not in ('complete', 'not_requested') for p in points)):
        return None
    eligible = [(p['concurrency'], p['metrics']['output_throughput'])
                for p in points if p.get('acceptance') == 'passed']
    peak = max((rate for _, rate in eligible), default=0)
    return min((c for c, rate in eligible if rate >= plan['near_peak_ratio'] * peak), default=None)


def round_mismatch(plan, entry, child, selection):
    if (child.get('run_id') != plan['run_id'] or type(child.get('sequence')) is not int
            or child['sequence'] != entry['sequence']):
        return 'Stage run_id or sequence does not match the plan'
    expected = entry['concurrency']
    if entry['phase'] == 'soak' and selection and selection.status == 'committed':
        expected = selection.concurrency
        if (child.get('overall_status') == 'skipped_no_sweet_spot') != (expected is None):
            return 'Soak execution conflicts with the committed selection'
    if expected is not None and (type(child.get('concurrency')) is not int or child['concurrency'] != expected):
        return 'Stage concurrency does not match its planned or selected concurrency'
    if child.get('overall_status') == 'complete' and child.get('measurement_status') != 'complete':
        return 'Completed stage has no matching measurement commit'
    if child.get('measurement_status') == 'complete':
        counts = child.get('requests', {})
        for key in ('selected', 'dispatched', 'successful'):
            if not isinstance(counts, dict) or type(counts.get(key)) is not int or counts[key] != entry['expected']:
                return f'Completed stage {key} does not match the planned request count'
    return None


def scan_rounds(plan, name):
    return [r for r in plan['rounds'] if r['profile'] == name and r['phase'].startswith('scan-')]


def selection_checksum(decision):
    payload = json.dumps(decision, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def selection_rules(plan):
    return {'slo': plan.get('slo'), 'near_peak_ratio': plan.get('near_peak_ratio')}


def commit_selection(root, plan, name):
    rounds = scan_rounds(plan, name)
    points = [read_round(root, entry, plan)[0] for entry in rounds]
    if any(p['status'] not in ('complete', 'failed', 'incomplete') or
           p.get('export_integrity') in ('missing', 'invalid', 'corrupt') or
           p.get('measurement_status') != p['status'] for p in points):
        raise ValueError(f'{name}: cannot commit selection from unconfirmed scan results')
    decision = dict(run_id=plan['run_id'], profile=name, scan_sequences=[r['sequence'] for r in rounds],
                    sweet_concurrency=select_sweet(points, plan), rules=selection_rules(plan))
    atomic_json(root/name/'selection.json', dict(decision, sha256=selection_checksum(decision)))


def read_selection(root, plan, name):
    from perf_report_jobs import _inside
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Invalid profile in run plan')
    try:
        file = _inside(root, Path(name)/'selection.json')
        decision = json.loads(file.read_text())
    except FileNotFoundError:
        return Selection('unconfirmed', None, 'unconfirmed')
    except (ValueError, OSError, RuntimeError):
        return Selection('invalid', None, 'unconfirmed')
    if not isinstance(decision, dict):
        return Selection('invalid', None, 'unconfirmed')
    checksum = decision.pop('sha256', None)
    c = decision.get('sweet_concurrency')
    if (checksum != selection_checksum(decision) or decision.get('run_id') != plan['run_id']
            or decision.get('profile') != name or 'sweet_concurrency' not in decision
            or decision.get('scan_sequences') != [r['sequence'] for r in scan_rounds(plan, name)]
            or (c is not None and (type(c) is not int or c not in plan['concurrency']))):
        return Selection('invalid', None, 'unconfirmed')
    if 'rules' not in decision:
        return Selection('committed', c, 'not_recorded')
    rule_status = ('verified' if selection_checksum(decision['rules']) == selection_checksum(selection_rules(plan))
                   else 'mismatch')
    return Selection('committed', c, rule_status)


def publish_reports(root):
    from perf_report_jobs import _inside
    plan = json.loads(_inside(root, 'setup.json').read_text())
    if plan['schema'] not in ('native_stages_v1', 'native_stages_v2', 'native_stages_v3', 'native_stages_v4', 'native_stages_v5'):
        raise ValueError('Unknown native stage plan')
    summary = {key: plan[key] for key in ('stage', 'concurrency', 'requests_per_concurrency',
                                          'overload_concurrency', 'soak_requests')}
    summary['slo'] = plan.get('slo')
    summary.update(mode='native_stages', profiles={n: {'runs': []} for n in plan['profiles']}, errors=[])
    if 'run_id' in plan:
        summary['run_id'] = plan['run_id']
    index = []
    statuses = set()
    if not valid_slo(summary['slo']):
        statuses.add('invalid_stage_record')
        summary['errors'].append(dict(detail='Missing or invalid SLO in the saved run plan'))
    if plan['schema'] in ('native_stages_v3', 'native_stages_v4', 'native_stages_v5'):
        if plan['stage'] not in ('all', 'connectivity', 'scan', 'overload', 'soak'):
            raise ValueError('Unknown stage in saved plan')
        expected = planned_rounds(plan['profiles'], plan['stage'], plan['concurrency'],
                                  plan['requests_per_concurrency'], plan['overload_concurrency'], plan['soak_requests'])
        if not expected or plan.get('rounds') != expected:
            summary['errors'].append(dict(detail='Saved rounds differ from the configured stage plan'))
            statuses.add('invalid_stage_record')
            plan['rounds'] = expected
    selections = {}
    if plan['stage'] in ('all', 'scan', 'soak'):
        for name, state in summary['profiles'].items():
            selection = (read_selection(root, plan, name) if plan['schema'] in ('native_stages_v3', 'native_stages_v4', 'native_stages_v5')
                         else Selection('not_recorded', None, 'not_recorded'))
            selections[name] = selection
            state['selection_status'], state['sweet_concurrency'], state['selection_rules_status'] = selection
            if state['selection_rules_status'] == 'mismatch':
                statuses.add('invalid_selection')
                summary['errors'].append(dict(profile=name, detail='Saved selection rules differ from the run plan'))
            if selection.status in ('invalid', 'unconfirmed'):
                statuses.add('invalid_selection' if selection.status == 'invalid' else 'unconfirmed')
    with NamedTemporaryFile(dir=root, delete=False) as output:
        tmp = Path(output.name)
    try:
        with tmp.open('wb') as output:
            for entry in plan['rounds']:
                name, phase = entry['profile'], entry['phase']
                # Keep round input I/O separate from root report writes. A failed
                # publication must propagate to the caller.
                try:
                    record, report_text = read_round(root, entry, plan, selections.get(name))
                except OSError as exc:
                    record = dict(entry, status='invalid_stage_record',
                                  errors=[dict(type=type(exc).__name__, detail=str(exc))])
                state = summary['profiles'][name]
                state['runs'].append(record)
                status = record['status']
                statuses.add(status)
                if phase == 'soak':
                    soak_status = status
                    if 'acceptance' in record:
                        soak_status = 'complete' if record['acceptance'] == 'passed' else 'failed_acceptance'
                    elif status == 'complete' or (status == 'skipped_no_sweet_spot'
                                                  and not selections[name].can_assess_soak):
                        soak_status = 'unconfirmed'
                    state['soak_status'] = soak_status
                    statuses.add(soak_status)
                if record.get('export_integrity') in ('missing', 'invalid', 'corrupt'):
                    statuses.add('export_artifact_error')
                    summary['errors'].append(dict(profile=name, phase=phase,
                                                  detail='Export archive: ' + record['export_integrity']))
                summary['errors'].extend(dict(error, profile=name, phase=phase) for error in record.get('errors', []))
                if 'report' in record or 'result' in record:
                    item = dict(profile=name, phase=phase, artifact_integrity=record['artifact_integrity'])
                    if 'report' in record:
                        item['text'] = record['report']
                        output.write(f'\n[{name}/{phase}]\n'.encode())
                        output.write(report_text)
                    if 'result' in record:
                        item['json'] = record['result']
                    index.append(item)
        tmp.replace(_inside(root, 'vllm-report.txt'))
    finally:
        tmp.unlink(missing_ok=True)
    for state in summary['profiles'].values():
        if state.get('selection_status') == 'committed':
            scans = [r for r in state['runs'] if r['phase'].startswith('scan-')]
            state['selection_evidence'] = ('verified' if state['selection_rules_status'] == 'verified' and all(
                r.get('artifact_integrity') == {'report': 'verified', 'result': 'verified'}
                and (plan['schema'] != 'native_stages_v5' or r.get('setup_integrity') == 'verified')
                and r.get('export_integrity') not in ('missing', 'invalid', 'corrupt')
                and r['status'] not in ('invalid_stage_record', 'round_mismatch')
                and r.get('measurement_status') in ('complete', 'failed', 'incomplete') for r in scans)
                else 'unconfirmed')
    overall = 'complete' if statuses == {'complete'} else 'incomplete'
    if 'interrupted' in statuses:
        overall = 'interrupted'
    elif statuses & {'failed', 'export_artifact_error', 'missing_artifact', 'corrupt_artifact', 'round_mismatch', 'invalid_selection', 'invalid_stage_record'}:
        overall = 'failed'
    error_file = _inside(root, 'run-error.json')
    if error_file.is_file():
        try:
            error = json.loads(error_file.read_text())
        except ValueError:
            error = None
        if not isinstance(error, dict) or error.get('status') not in ('interrupted', 'failed'):
            summary['errors'].append(dict(detail='Invalid run-error.json'))
            overall = 'failed'
        elif (error.get('run_id') and error['run_id'] != plan.get('run_id')):
            summary['warnings'] = ['Ignored run-error.json from another run']
        elif plan['schema'] in ('native_stages_v4', 'native_stages_v5') and not error.get('run_id'):
            summary['errors'].append(dict(detail='Missing run_id in run-error.json'))
            overall = 'failed'
        else:
            summary['run_error'] = error
            if not any(all(error.get(k) == e.get(k) for k in ('detail', 'type', 'profile', 'phase'))
                       for e in summary['errors']):
                summary['errors'].append(error)
            overall = error['status']
    elif statuses & {'unconfirmed', 'not_started_or_unrecorded'} and not summary['errors']:
        summary['termination_reason'] = 'unconfirmed'
    summary['overall_status'] = overall
    atomic_json(_inside(root, 'vllm-reports.json'), index)
    atomic_json(_inside(root, 'summary.json'), summary)
    return summary
