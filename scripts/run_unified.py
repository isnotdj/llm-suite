#!/opt/venv/bin/python
"""Run the configured remote benchmarks and evaluations in one local UUID directory."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread

from accuracy_output import SuiteInterrupted, interrupt_code
from perf_bench_serve import canonical_option
from uuid import uuid4

import yaml

from run_inputs import check_output, create_private_directory, diagnostic, require_local_output, write_console
from run_journal import atomic_json, compact_accuracy_results

PROJECT = Path(__file__).resolve().parents[1]
STAGES = ('all', 'connectivity', 'scan', 'overload', 'soak', 'single')


class ConfigLoader(yaml.SafeLoader):
    def construct_object(self, node, deep=False):
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, TypeError, KeyError, OverflowError, IndexError, AttributeError):
            # Explicit scalar tags can raise Python exceptions containing their input.
            raise yaml.constructor.ConstructorError(None, None, 'Invalid YAML value', node.start_mark) from None

    def compose_mapping_node(self, anchor):
        node = super().compose_mapping_node(anchor)
        # Check keys before SafeLoader expands YAML merge keys.
        seen = set()
        for key, _ in node.value:
            if key.tag not in ('tag:yaml.org,2002:str', 'tag:yaml.org,2002:merge'):
                raise ValueError(f'Expected a string key at line {key.start_mark.line + 1}')
            name = key.value
            if name in seen:
                raise ValueError(f'Duplicate YAML key at line {key.start_mark.line + 1}')
            seen.add(name)
        return node


def block(value, allowed, name):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f'{name} requires a mapping with fields from {sorted(allowed)}')
    return dict(value)


def role(value, judge=False):
    defaults = dict(temperature=0, timeout=60, max_tokens=1024 if judge else 2048)
    fields = {'name', 'base_url', 'api_key', 'api_key_env', 'headers', 'headers_env', 'opencompass', 'opencompass_generate', *defaults}
    if not judge:
        fields.add('tokenizer')
    conf = block(value, fields, 'judge' if judge else 'model')
    if 'opencompass' not in conf:
        conf = defaults | conf
    for key in ('name', 'base_url', *(k for k in ('api_key_env', 'tokenizer') if k in conf)):
        if not isinstance(conf.get(key), str) or not conf[key].strip():
            raise ValueError(f'Missing or invalid model field {key}')
    from run_suite import api_key
    name = 'judge' if judge else 'model'
    if 'opencompass' not in conf and api_key(conf, name) is None and 'api_key_env' in conf:
        raise ValueError(f'{name}.api_key_env refers to an unset environment variable')
    return conf


def argv(value):
    if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
        raise ValueError('bench requires an array of strings (quote numbers)')
    return value


def performance(value, model):
    from run_suite import accuracy_headers

    defaults = json.loads((PROJECT/'perf.example.json').read_text())
    profile_defaults = defaults.pop('profiles')
    defaults.pop('vllm_bench_serve')
    conf = block(value, {*defaults, 'sample_workers', 'bench', 'profiles', 'stage', 'immutable_snapshots'}, 'perf')
    common = argv(conf.get('bench', []))
    stage = conf.get('stage', 'all')
    if stage not in STAGES:
        raise ValueError(f'Unknown perf stage {stage}')
    if stage == 'single' and conf.keys() - {'stage', 'bench', 'sample_workers'}:
        raise ValueError('single accepts only stage, bench and sample_workers')
    if stage != 'single':
        conf['slo'] = defaults['slo'] | block(conf.get('slo', {}), defaults['slo'], 'perf.slo')
        if 'profiles' not in conf:
            parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
            parser.add_argument('--dataset-name', default='random')
            try:
                dataset, _ = parser.parse_known_args([canonical_option(token) for token in common])
            except argparse.ArgumentError as exc:
                raise ValueError(str(exc)) from exc
            if dataset.dataset_name != 'random':
                raise ValueError('Set perf.profiles explicitly for a staged non-random dataset')
            common_flags = {canonical_option(arg).partition('=')[0] for arg in common if arg.startswith('--')}
            if common_flags & {'--random-input-len', '--input-len'}:
                raise ValueError('Set profiles explicitly to change --random-input-len or --input-len in a staged run')
            profiles = []
            for profile in profile_defaults:
                bench = []
                for key, default in profile['vllm_bench_serve'].items():
                    flag = '--' + key.replace('_', '-')
                    if flag != '--random-output-len' or not common_flags & {flag, '--output-len'}:
                        bench.extend([flag, str(default)])
                profiles.append(dict(name=profile['name'], bench=bench))
            conf['profiles'] = profiles
        conf = defaults | dict(immutable_snapshots=[]) | conf
        if not isinstance(conf['profiles'], list) or not conf['profiles']:
            raise ValueError('perf.profiles requires a nonempty list')
        conf['profiles'] = [block(p, ('name','bench'), 'profile') for p in conf['profiles']]
        for p in conf['profiles']:
            p['bench'] = argv(p.get('bench', []))
            if not isinstance(p.get('name'), str):
                raise ValueError('Every profile requires a name')
    conf['stage'] = stage
    default_args = ['--backend', 'openai-chat', '--dataset-name', 'random', '--seed', '42']
    conf['bench'] = default_args + common
    prefix = ['--model', model['name']]
    if model.get('tokenizer'):
        prefix += ['--tokenizer', model['tokenizer']]
    payload = {k:v for k,v in conf.items() if k != 'stage'}
    payload['model_api_url'] = model['base_url']
    payload['model_headers'] = accuracy_headers(model)
    payload['bench'] = prefix + conf['bench']
    return conf, payload


def inspect_performance(payload):
    worker = Path(__file__).resolve().with_name('perf_bench_serve.py')
    native = Path('/opt/native-bench/bin/python')
    with TemporaryFile() as manifest:
        result = subprocess.run([str(native) if native.is_file() else sys.executable, str(worker), str(manifest.fileno())],
                                input=json.dumps(payload).encode(), pass_fds=(manifest.fileno(),),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode:
            raise ValueError(f'Native performance preflight exited with status {result.returncode}')
        manifest.seek(0)
        reply = json.load(manifest)
        if 'error' in reply:
            raise ValueError(reply['error'])
        return reply


def encode_accuracy(value, field='accuracy', ancestors=()):
    """Use the worker's JSON format and locate invalid YAML values on failure."""
    try:
        return json.dumps(value, allow_nan=False)
    except (ValueError, TypeError):
        if id(value) not in ancestors:
            parents = (*ancestors, id(value))
            if isinstance(value, dict):
                for key, child in value.items():
                    encode_accuracy(child, f'{field}.{key}', parents)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    encode_accuracy(child, f'{field}[{index}]', parents)
        raise ValueError(f'{field} requires a JSON-compatible value (quote date strings)') from None


def accuracy(value, model, config_dir, *, before_perf=False):
    from run_suite import accuracy_headers, input_plan, path_failure, validated_accuracy
    defaults = dict(datasets=['ceval'], concurrency=1, judge_concurrency=1, continue_on_error=True,
                    followbench={'language':'en'}, options={}, dataset_map=str(PROJECT/'dataset-map.default.json'))
    conf = defaults | block(value, {*defaults, 'judge'}, 'accuracy')
    mapping = config_dir / conf['dataset_map']
    conf['dataset_map'] = str(mapping.resolve(strict=True))
    if 'judge' in conf:
        conf['judge'] = role(conf['judge'], True)
    elif isinstance(conf['datasets'], list) and set(conf['datasets']) & {'finsafetybench', 'halluqa', 'followbench'}:
        raise ValueError('Selected dataset requires execution.accuracy.judge')
    def api(item):
        result = {k:v for k,v in item.items() if k != 'name' and (k != 'tokenizer' or 'opencompass' in item)}
        if 'api_key' not in result and 'opencompass' not in item:
            result.setdefault('api_key_env', 'OPENAI_API_KEY')
        return dict(result, model=item['name'])
    for label, item in (('model', model), ('execution.accuracy.judge', conf.get('judge', {}))):
        for key in ('opencompass', 'opencompass_generate'):
            if key in item:
                encode_accuracy(item[key], f'{label}.{key}')
    payload, option_errors = validated_accuracy(dict(conf, target=api(model), judge=api(conf.get('judge', model))))
    conf['options'] = payload['options']
    if 'followbench' not in payload:
        conf.pop('followbench', None)
    for key in ('target', 'judge'):
        if 'opencompass' not in payload[key]:
            accuracy_headers(payload[key])
    plan = input_plan(payload, mapping, option_errors)
    if not conf['continue_on_error']:
        for entry in plan.values():
            if 'error' in entry:
                raise path_failure(entry['error'])
    if before_perf and not conf['continue_on_error']:
        from compass_runner import load_configs
        for name in conf['datasets']:
            opts = dict(conf['options'].get(name, {}))
            if name == 'followbench':
                opts.update(conf['followbench'])
            load_configs(name, plan[name]['path'], opts)
    return conf, payload, plan


def redact(conf, public_flags=()):
    from run_suite import public_role
    safe = deepcopy(conf)
    if 'model' in safe:
        safe['model'] = public_role(safe['model'])
    accuracy_conf = safe['execution'].get('accuracy', {})
    if 'judge' in accuracy_conf:
        accuracy_conf['judge'] = public_role(accuracy_conf['judge'])
    perf = safe['execution'].get('perf', {})
    def redact_bench(part, sensitive):
        for i, token in enumerate(part.get('bench', [])):
            if token.startswith('--'):
                flag, eq, _ = token.partition('=')
                sensitive = canonical_option(flag) not in public_flags
                if sensitive and eq:
                    part['bench'][i] = flag+'=[REDACTED]'
            elif sensitive:
                part['bench'][i] = '[REDACTED]'
        return sensitive

    # Each profile continues the same common argv independently.
    common_sensitive = redact_bench(perf, False)
    for profile in perf.get('profiles', []):
        redact_bench(profile, common_sensitive)
    return safe


class RunInterrupts:
    """Deliver the first stop signal once, after any in-progress worker launch."""

    def __init__(self):
        self.first = None
        self.launching = False

    def handle(self, signum, frame):
        if self.first is None:
            self.first = SuiteInterrupted('SIGTERM') if signum == signal.SIGTERM else KeyboardInterrupt()
            if not self.launching:
                raise self.first

    @contextmanager
    def preserve(self):
        """Cleanup can replace or suppress the exception raised by the signal handler."""
        try:
            yield
        except BaseException as error:
            if self.first is None or error is self.first:
                raise
            self.first.add_note(f'Error during interrupt cleanup: {error}')
        if self.first is not None:
            raise self.first

    @contextmanager
    def launch(self):
        self.launching = True
        try:
            yield
        finally:
            self.launching = False
            if self.first is not None:
                raise self.first


def invoke(command, env, *, launch=nullcontext):
    proc = None
    try:
        # Keep the process handle before acting on a signal received inside Popen.
        with launch():
            proc = subprocess.Popen(command, env=env)
        return proc.wait()
    except KeyboardInterrupt:
        if proc is not None:
            proc.terminate()
            proc.wait()
        raise


def archive_accuracy(child_path, state):
    phase = state['phases']['accuracy']
    selected = state['accuracy_results'].keys()
    errors = []
    try:
        child = json.loads(child_path.read_bytes())
        results = compact_accuracy_results(selected, child, errors=errors, partial_root=child_path.parent)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        results = {name: dict(status='unavailable', scores=[]) for name in selected}
        errors.append(f'{type(exc).__name__}: {exc}')
    else:
        child_status = child.get('overall_status')
        if child_status not in ('complete', 'failed', 'interrupted'):
            errors.append('accuracy worker stopped before publishing a terminal summary')
        elif phase == 'running':
            # A signal can arrive after the child committed and before wait() returned.
            phase = state['phases']['accuracy'] = child_status

        outcome = state['overall_status'] if phase == 'running' else phase
        stopped = 'interrupted' if outcome == 'interrupted' else 'failed'
        for name, result in results.items():
            if result['status'] in ('pending', 'running'):
                errors.append(f"{name}: last checkpoint was {result['status']}")
                result['status'] = 'not_run' if result['status'] == 'pending' else stopped
        if phase == 'complete' and (child_status != 'complete' or
                any(item['status'] != 'complete' for item in results.values())):
            errors.append('worker exited successfully with incomplete results')

    state['accuracy_results'] = results
    if errors:
        state['accuracy_archive_error'] = f'{child_path}: ' + '; '.join(errors)
        if state['overall_status'] == 'complete':
            state['overall_status'] = 'failed'
    else:
        state.pop('accuracy_archive_error', None)


@contextmanager
def root_summary(path, state, interrupts):
    def publish():
        if 'accuracy_results' in state and state['phases']['accuracy'] != 'not_started':
            archive_accuracy(path.parent/'accuracy'/'summary.json', state)
        for phase, current in state['phases'].items():
            if current == 'running':
                state['phases'][phase] = state['overall_status']
        atomic_json(path, state)

    def stop(status):
        state['overall_status'] = status
        publish()

    def terminal_published():
        try:
            published = json.loads(path.read_bytes())
        except FileNotFoundError:
            return False
        return published['overall_status'] != 'running'

    try:
        try:
            with interrupts.preserve():
                atomic_json(path, state)
                yield
        except BaseException as exc:
            if not isinstance(exc, KeyboardInterrupt):
                stop('failed')
            raise
        publish()
    except KeyboardInterrupt as interruption:
        # The signal may have arrived on either side of the final atomic replace.
        try:
            if not terminal_published():
                stop('interrupted')
        except Exception as error:
            interruption.add_note(f'Could not finalize {path}: {error}')
        raise


def execute(args, *, run_phase=None, interrupts=None):
    from run_suite import api_key, archived_accuracy, validate_config
    if interrupts is None:
        interrupts = RunInterrupts()
    if run_phase is None:
        run_phase = invoke
    source = args.config.resolve(strict=True)
    cfg = block(yaml.load(source.read_text(), Loader=ConfigLoader), ('model','execution'), 'config')
    model = role(cfg.get('model'))
    tasks = block(cfg.get('execution'), ('perf','accuracy'), 'execution')
    if not tasks:
        raise ValueError('Enable execution.perf or execution.accuracy')
    effective = dict(model=model, execution={})
    payloads = {}
    inputs = [source, model.get('tokenizer')]
    public_flags = set()
    protected = []
    if 'perf' in tasks:
        shared = {k: v for k, v in model.items() if k not in ('opencompass', 'opencompass_generate')}
        if api_key(shared, 'model') is None and 'api_key_env' in shared:
            raise ValueError('model.api_key_env refers to an unset environment variable')
        validate_config(dict(target=shared, judge=shared))
        effective['execution']['perf'], payloads['perf'] = performance(tasks['perf'], model)
        inspected = inspect_performance(payloads['perf'])
        inputs.extend(inspected['inputs'])
        public_flags = set(inspected['public_flags'])
    if 'accuracy' in tasks:
        conf, payloads['accuracy'], plan = accuracy(tasks['accuracy'], model, source.parent, before_perf='perf' in tasks)
        effective['execution']['accuracy'] = conf
        from compass_model import tokenizer_inputs
        inputs.append(conf['dataset_map'])
        protected = [path for item in plan.values() for path in item['protected']]
        protected.extend(tokenizer_inputs(payloads['accuracy']))
    root = args.output.resolve()/str(uuid4())
    if 'accuracy' in payloads:
        snapshot = root/'dataset-map.json'
        payloads['accuracy']['dataset_map'] = str(snapshot)
        accuracy_json = encode_accuracy(payloads['accuracy'])
    require_local_output(root)
    check_output(root, inputs, protected=protected)
    if 'accuracy' in payloads:
        create_private_directory(root, parents=True)
    else:
        root.mkdir(parents=True, mode=0o700)
    state = dict(run_id=root.name, overall_status='running', phases=dict.fromkeys(payloads, 'not_started'))
    if 'accuracy' in payloads:
        state['accuracy_results'] = {name: dict(status='not_started', scores=[]) for name in plan}
    summary_path = root/'summary.json'
    with root_summary(summary_path, state, interrupts):
        write_console(sys.stdout, f'Run directory: {root}\n')
        if 'accuracy' in payloads:
            atomic_json(snapshot, dict(version=1, root='/', datasets={
                item['key']: item['path'] for item in plan.values() if 'path' in item}))
            atomic_json(root/'accuracy-input-plan.json', plan)
            effective['execution']['accuracy'] = archived_accuracy(effective['execution']['accuracy'], plan, snapshot)
        (root/'effective-config.yaml').write_text(yaml.safe_dump(redact(effective, public_flags), sort_keys=False, allow_unicode=True))
        with TemporaryDirectory() as tmp:
            for name, data in payloads.items():
                path = Path(tmp)/(name+'.json')
                path.write_text(accuracy_json if name == 'accuracy' else json.dumps(data))
                cmd = ['perf-suite' if name=='perf' else 'eval-suite','--config',str(path),
                       '--output',str(root.parent),'--group-id',root.name]
                env = os.environ.copy()
                if name == 'perf':
                    env['VLLM_SUITE_INPUTS'] = json.dumps([str(p) for p in inputs if p])
                    cmd += ['--existing-group']
                    stage = effective['execution'][name]['stage']
                    if stage != 'single':
                        cmd += ['--stage',stage]
                    key = api_key(model)
                    if key:
                        env['OPENAI_API_KEY'] = key
                else:
                    cmd += ['--input-plan', str(root/'accuracy-input-plan.json')]
                state['phases'][name] = 'running'
                atomic_json(summary_path, state)
                code = run_phase(cmd, env)
                status = 'complete' if code == 0 else 'interrupted' if code in (130,143,-2,-15) else 'failed'
                state['phases'][name] = status
                if code:
                    state['overall_status'] = status
                    return code if code > 0 else 128-code
        state['overall_status'] = 'complete'
    return int(state['overall_status'] != 'complete')


def main(*, exit_on_interrupt=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('.vllm.conf'))
    parser.add_argument('--output', type=Path, default=Path('/tmp/vllm-suite'))
    args = parser.parse_args()
    interrupts = RunInterrupts()
    try:
        with ExitStack() as handlers:
            for sig in (signal.SIGTERM, signal.SIGINT):
                if sig == signal.SIGINT and signal.getsignal(sig) == signal.SIG_IGN:
                    continue
                previous = signal.signal(sig, interrupts.handle)
                handlers.callback(signal.signal, sig, previous)
            try:
                with interrupts.preserve():
                    return execute(args, interrupts=interrupts, run_phase=partial(invoke, launch=interrupts.launch))
            except KeyboardInterrupt as exc:
                code = interrupt_code(exc)
                try:
                    notes = getattr(exc, '__notes__', ())
                    if notes:
                        writer = Thread(target=diagnostic, args=('\n'.join(notes),), daemon=True)
                        writer.start()
                        writer.join(timeout=1.0)
                finally:
                    if exit_on_interrupt:
                        # Resource cleanup is complete. Interpreter shutdown could
                        # otherwise flush a blocked stream again or wait on its lock.
                        os._exit(code)
                return code
    except yaml.YAMLError as exc:
        mark = getattr(exc, 'problem_mark', None)
        position = f' at line {mark.line + 1}, column {mark.column + 1}' if mark else ''
        print(f'vllm-suite: invalid YAML ({type(exc).__name__}){position}', file=sys.stderr)
        return 1
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f'vllm-suite: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main(exit_on_interrupt=True))
