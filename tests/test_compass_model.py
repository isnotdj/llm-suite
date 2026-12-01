import os
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import run_suite
from compass_model import CompassModel, halluqa_protocol, longbench_protocol, model_identity, specification, tokenizer_inputs


class MockBase:
    pass


class Streaming(MockBase):
    def __init__(self, path, key, openai_api_base, tokenizer_path=None, stream=True,
                 retry=2, timeout=3600, temperature=None, http_client_cfg=None, openai_extra_kwargs=None, extra_body=None, status_code_mappings=None, openai_proxy_url=None, mode="none", max_seq_len=4096):
        self.settings = locals().copy()

    def generate(self, inputs, max_out_len=512, temperature=0.7):
        self.last = (inputs, max_out_len, temperature)
        return ['answer'] * len(inputs)


class BindOfficialModel(unittest.TestCase):
    def setUp(self):
        modules = {name: ModuleType(name) for name in ('opencompass', 'opencompass.models',
                   'opencompass.utils', 'opencompass.utils.prompt', 'opencompass.models.openai_api', 'opencompass.models.base_api')}
        self.prompt_class = type('PromptList', (list,), {})
        modules['opencompass.utils.prompt'].PromptList = self.prompt_class
        modules['opencompass'].models = modules['opencompass.models']
        modules['opencompass.models.base_api'].BaseAPIModel = MockBase
        modules['opencompass.models.openai_api'].OAI_REASONING_MODEL_LIST = ['o1']
        modules['opencompass.models.openai_api'].OpenAI = Streaming
        modules['opencompass.models.openai_api'].OPENAI_API_BASE = 'https://example.org/v1/chat/completions'
        modules['opencompass.models'].OpenAISDKStreaming = Streaming
        modules['opencompass.models'].Streaming = Streaming
        self.enterContext(patch.dict(sys.modules, modules))
        self.role = dict(model='shared', base_url='http://test/v1', api_key='shared-key',
                         opencompass={'type':'Streaming'})

    def test_official_defaults_and_overrides(self):
        wrapper = CompassModel(self.role)
        messages = [dict(role='user', content='hello')]
        self.assertEqual(wrapper.texts(messages), ['answer'])
        expected = [[dict(role='HUMAN', prompt='hello')]]
        self.assertIsInstance(wrapper.model.last[0][0], self.prompt_class)
        self.assertEqual(wrapper.model.last, (expected, 512, 0.7))
        self.assertEqual(wrapper.model.settings['timeout'], 3600)
        self.assertTrue(wrapper.model.settings['stream'])
        self.role.update(max_tokens=40, timeout=30, headers={'X-Tenant':'shared'},
                         opencompass_generate={'max_out_len':11, 'temperature':0.3})
        self.role['opencompass'].update(path='native', key='native-key', stream=False, timeout=12,
                                        retry=9, extra_body={'top_p':0.4})
        wrapper = CompassModel(self.role)
        wrapper.texts(messages)
        settings = wrapper.model.settings
        self.assertEqual((settings['path'], settings['key'], settings['retry'], settings['timeout']),
                         ('native', 'native-key', 9, 12))
        self.assertFalse(settings['stream'])
        self.role['opencompass']['status_code_mappings'] = {'429':'rate limited'}
        self.assertEqual(specification(self.role)[1]['status_code_mappings'], {429:'rate limited'})
        self.assertEqual(settings['openai_extra_kwargs']['extra_headers'], {'X-Tenant':'shared'})
        self.assertEqual(wrapper.model.last, (expected, 11, 0.3))

    def test_invalid_arguments_and_redaction(self):
        self.role['opencompass'].update(key=['one-secret', 'two-secret'],
                                        http_client_cfg={'headers':{'X-Test':'header-secret'}})
        safe = run_suite.public_role(self.role)
        detail = run_suite.failure_details(ValueError('two-secret header-secret'),
                                           dict(target=self.role, judge=self.role))
        for secret in ('two-secret', 'header-secret'):
            self.assertNotIn(secret, repr(safe))
            self.assertNotIn(secret, detail)
        self.role['opencompass']['unsupported'] = True
        with self.assertRaisesRegex(TypeError, 'unsupported'):
            specification(self.role)

    def test_shared_credentials_follow_the_bound_origin(self):
        class Provider(Streaming):
            def __init__(self, path, base_url, key, extra_headers=None):
                pass

        sys.modules['opencompass.models'].Provider = Provider
        self.role.update(headers={'X-Route': 'shared'})
        self.role['opencompass'] = dict(type='Provider', extra_headers={'x-route': 'native'})
        with self.assertRaisesRegex(ValueError, 'cannot inherit api_key'):
            specification(self.role)
        self.role['opencompass']['key'] = 'provider-key'
        self.role['opencompass']['base_url'] = 'https://another.example'
        self.assertEqual(specification(self.role)[1]['key'], 'provider-key')

    def test_unknown_provider_credentials_are_private(self):
        self.role['opencompass'].update(accesskey='opaque-secret',
                                        extra_body={'private': {'auth': ['deep-secret']}})
        config = dict(target=self.role, judge=self.role)
        for value in ('opaque-secret', 'deep-secret'):
            self.assertNotIn(value, repr(run_suite.public_role(self.role)))
            self.assertNotIn(value, run_suite.failure_details(ValueError(value), config))

    def test_votes_call_generate_individually_with_reported_arguments(self):
        self.role['opencompass_generate'] = dict(max_out_len=19, temperature=0.25)
        wrapper = CompassModel(self.role, halluqa=True)
        protocol = halluqa_protocol(self.role)
        self.assertEqual(protocol['generate_kwargs'], self.role['opencompass_generate'])
        with patch.object(wrapper.model, 'generate', wraps=wrapper.model.generate) as generate:
            self.assertEqual(wrapper.texts([dict(role='user', content='vote')], count=5), ['answer'] * 5)
        self.assertEqual(generate.call_count, 5)
        for call in generate.call_args_list:
            self.assertEqual(len(call.args[0]), 1)
            self.assertEqual(call.kwargs, protocol['generate_kwargs'])

    def test_shared_credentials_restrict_only_the_inheriting_transport(self):
        self.role['headers'] = {'X-Tenant': 'shared'}
        spec = self.role['opencompass']
        spec.update(key='provider', openai_api_base='https://elsewhere.example/v1')
        with self.assertRaisesRegex(ValueError, 'matching OpenCompass endpoint'):
            specification(self.role)
        spec['http_client_cfg'] = {'headers': {'x-tenant': 'override'}, 'follow_redirects': True}
        self.assertEqual(specification(self.role)[1]['http_client_cfg'], spec['http_client_cfg'])
        spec.pop('key')
        spec['openai_api_base'] = self.role['base_url']
        with self.assertRaisesRegex(ValueError, 'http_client_cfg'):
            specification(self.role)

    def test_protocol_lengths_and_nonstream_temperature(self):
        class Nonstream(Streaming):
            def __init__(self, path, key, openai_api_base, temperature=None, openai_extra_kwargs=None, http_client_cfg=None):
                pass

        sys.modules['opencompass.models'].OpenAISDK = Nonstream
        self.role['opencompass'] = {'type':'OpenAISDK'}
        for shared, native, expected in [(None, None, 10), (64, None, 64), (64, 19, 19)]:
            if shared:
                self.role['max_tokens'] = shared
            if native:
                self.role['opencompass_generate'] = dict(max_out_len=native)
            _, params, generation = specification(self.role, halluqa=True)
            self.assertEqual(generation['max_out_len'], expected)
            self.assertEqual(params['temperature'], 0)
            self.assertEqual(params['openai_extra_kwargs']['top_p'], 0.5)

    def test_raw_output_and_split_credentials(self):
        import subprocess
        program = """
import os, time
from accuracy_output import AccuracyOutput
with AccuracyOutput() as output:
    output.protect(['test-header', 'test-token'])
    for fd in (1, 2):
        os.write(fd, b'progress\\rtest-')
        time.sleep(.02)
        os.write(fd, b'header test-token\\n')
"""
        result = subprocess.run([sys.executable, '-c', program], cwd=Path(run_suite.__file__).parent,
                                capture_output=True, check=True, timeout=10)
        for output in (result.stdout, result.stderr):
            self.assertEqual(output, b'progress\r[REDACTED] [REDACTED]\n')

    def test_missing_inherited_env_never_falls_back(self):
        self.role.pop('api_key')
        self.role['api_key_env'] = 'MISSING'
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'unrelated'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'unset'):
                run_suite.validate_config(dict(target=self.role, judge=self.role))

    def test_native_env_rotation_is_redacted_with_separate_perf_key(self):
        self.role.pop('api_key')
        self.role.update(api_key_env='PERF_KEY')
        self.role['opencompass']['key'] = 'ENV'
        with patch.dict(os.environ, PERF_KEY='perf-only', OPENAI_API_KEY='rotation-one,rotation-two'):
            config, _ = run_suite.validated_accuracy(dict(target=self.role, judge=self.role, datasets=['ceval']))
            self.assertIn('rotation-one', config['target'].secrets)
            self.assertNotIn('rotation-two', run_suite.failure_details(ValueError('rotation-two'), config))

    def test_native_header_and_generation_override_unneeded_shared_fields(self):
        self.role.update(headers_env={'X-Tenant':'UNSET'}, temperature=0,
                         opencompass_generate={'temperature':0.8})
        self.role['opencompass']['http_client_cfg'] = {'headers':{'x-tenant':'test-value'}}
        with patch.dict(os.environ, {}, clear=True):
            _, params, generation = specification(self.role)
        self.assertEqual(params['http_client_cfg']['headers'], {'x-tenant':'test-value'})
        self.assertNotIn('temperature', params)
        self.assertEqual(generation['temperature'], 0.8)

    def test_output_closes_while_child_holds_stderr(self):
        import subprocess
        program = """
import os
from multiprocessing import resource_tracker
from accuracy_output import AccuracyOutput
with AccuracyOutput() as output:
    output.protect(['test-token'])
    resource_tracker.ensure_running()
    os.write(2,b'test-token tail')
"""
        result = subprocess.run([sys.executable, '-c', program], cwd=Path(run_suite.__file__).parent,
                                capture_output=True, check=True, timeout=4)
        self.assertEqual(result.stderr, b'[REDACTED] tail')

    def test_request_headers_override_sdk_auth_and_preserve_native_precedence(self):
        self.role.update(headers={'Authorization':'Custom auth', 'X-Route':'shared', 'X-ID':'shared'})
        self.role['opencompass'].update(http_client_cfg={'headers':{'X-ROUTE':'transport', 'X-Id':'client'}},
            openai_extra_kwargs={'top_p':0.75, 'extra_headers':{'x-id':'request'}})
        _, params, _ = specification(self.role)
        self.assertEqual(params['openai_extra_kwargs'], {'top_p':0.75, 'extra_headers':{
            'Authorization':'Custom auth', 'X-ROUTE':'transport', 'x-id':'request'}})
        self.assertEqual(params['http_client_cfg']['headers']['X-Id'], 'client')

    def test_native_env_preflight_checks_target_and_judge(self):
        native = dict(self.role, opencompass={'type':'Streaming', 'key':'ENV'})
        with patch.dict(os.environ, {}, clear=True):
            for name in ('target', 'judge'):
                config = dict(target=self.role, judge=self.role, datasets=['ceval'])
                config[name] = native
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name + r'.*OPENAI_API_KEY'):
                    run_suite.validated_accuracy(config)

    def test_escaped_secrets_in_worker_diagnostics(self):
        import json
        value = """probe\\secret'"end"""
        self.role['headers'] = {'X-Probe': value}
        config = dict(target=self.role, judge=self.role)
        for logged in (str({'key': value}), json.dumps({'key': value}), value):
            detail = run_suite.failure_details(ValueError(logged), config, traceback_detail=False)
            self.assertIn('[REDACTED]', detail)
            self.assertNotIn('probe', detail)

    def test_both_entries_protect_final_target_and_judge_tokenizers(self):
        import argparse
        import json
        from tempfile import TemporaryDirectory
        import run_unified
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'dataset'
            data.mkdir()
            mapping = root / 'mapping.json'
            mapping.write_text(json.dumps(dict(version=1, datasets={'ceval': str(data)})))
            opts = dict(dataset_map=str(mapping), datasets=['ceval'])
            roles = []
            for name in ('target', 'judge'):
                path = root / name
                path.mkdir()
                roles.append(dict(self.role, opencompass=dict(type='Streaming', tokenizer_path=str(path))))
            target, judge = roles
            def unified_role(item):
                return {**{k:v for k,v in item.items() if k != 'model'}, 'name':item['model']}
            config = root / 'config'
            for path in (root / 'target', root / 'judge'):
                output = path / 'out'
                config.write_text(json.dumps(dict(model=unified_role(target), execution=dict(
                    accuracy=dict(opts, judge=unified_role(judge)), perf={}))))
                with patch.object(run_unified, 'inspect_performance', return_value=dict(inputs=[], public_flags=[])), patch.object(
                        run_unified, 'invoke') as invoke, self.assertRaisesRegex(ValueError, 'overlaps input'):
                    run_unified.execute(argparse.Namespace(config=config, output=output))
                invoke.assert_not_called()
                config.write_text(json.dumps(dict(opts, target=target, judge=judge)))
                with patch.object(sys, 'argv', ['eval-suite','--config',str(config),'--output',str(output)]), self.assertRaisesRegex(
                        ValueError, 'overlaps input'):
                    run_suite.main()
                self.assertFalse(output.exists())

    def test_invalid_native_yaml_stops_before_perf(self):
        import argparse
        import datetime
        from tempfile import TemporaryDirectory
        import run_unified
        import yaml
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for invalid in (datetime.date(2026, 11, 30), float('nan')):
                model = dict(name='mock', base_url=self.role['base_url'], opencompass={
                    'type':'Streaming', 'extra_body':{'items':[invalid]}})
                config = root / 'config'
                output = root / 'out'
                config.write_text(yaml.safe_dump(dict(model=model, execution=dict(perf={}, accuracy={}))))
                with patch.object(run_unified, 'inspect_performance', return_value=dict(inputs=[], public_flags=[])), patch.object(
                        run_unified, 'invoke') as invoke, self.assertRaisesRegex(ValueError, r'model\.opencompass\.extra_body\.items\[0\]'):
                    run_unified.execute(argparse.Namespace(config=config, output=output))
                invoke.assert_not_called()
                self.assertFalse(output.exists())

    def test_halluqa_uses_effective_request_body(self):
        spec = self.role['opencompass']
        spec.update(extra_body={'top_p':0.7}, openai_extra_kwargs={'extra_body':{'marker':True}})
        _, params, _ = specification(self.role, halluqa=True)
        self.assertEqual(params['openai_extra_kwargs'], {'top_p':0.5, 'extra_body':{'marker':True}})
        spec.update(path='o1', openai_extra_kwargs={'extra_body':{'temperature':1, 'top_p':0.3}})
        _, params, _ = specification(self.role, halluqa=True)
        self.assertEqual(params['openai_extra_kwargs'], spec['openai_extra_kwargs'])
        spec.update(extra_body={'temperature':1}, openai_extra_kwargs={'extra_body':None})
        with self.assertRaisesRegex(ValueError, 'temperature'):
            specification(self.role, halluqa=True)

    def test_native_proxy_env_preflight(self):
        role = dict(self.role, opencompass=dict(type='Streaming', key='native', openai_proxy_url='ENV'))
        with patch.dict(os.environ, {}, clear=True):
            for name in ('target', 'judge'):
                config = dict(target=self.role, judge=self.role)
                config[name] = role
                with self.assertRaisesRegex(ValueError, name + r'.*OPENAI_PROXY_URL'):
                    run_suite.validate_config(config)
            os.environ['OPENAI_PROXY_URL'] = 'http://proxy.example:8080'
            self.assertEqual(specification(role)[1]['openai_proxy_url'], 'ENV')

    def test_halluqa_child_resolves_tokenizer_from_launch_directory(self):
        from contextlib import chdir
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            stage = root / 'stage'
            stage.mkdir()
            (root / 'tokenizer').mkdir()
            data = root / 'data.json'
            data.write_text('[{"question_id": 1}]')
            judge = dict(self.role, opencompass=dict(type='Streaming', tokenizer_path='./tokenizer'))
            # Exercise the real child launch and artifact paths using a small scorer.
            (root / 'halluqa_eval.py').write_text("""
import json, sys
from pathlib import Path
args = sys.argv
role = json.loads(Path(args[args.index('--model-config') + 1]).read_text())
assert Path(role['opencompass']['tokenizer_path']).is_dir()
out = Path(args[args.index('--output-dir') + 1])
out.mkdir()
(out / 'run.json').write_text(json.dumps(dict(status='complete', non_hallucination_rate=100)))
print('scored')
""")
            with chdir(root), patch.object(run_suite, 'SCRIPTS', root), patch.object(run_suite, 'resolve', return_value=str(data)):
                rows = run_suite.hallu(dict(judge=judge), stage, {}, ['A'])
            self.assertEqual(rows[0][3], 100)
            self.assertEqual((stage / 'commands.log').read_text().strip(), 'scored')

    def test_longbench_reports_target_constructor_policy(self):
        self.assertEqual(longbench_protocol({}), 'v1 raw chat prompts; no truncation')
        self.assertIn('mode=none, max_seq_len=4096', longbench_protocol(self.role))
        self.role['opencompass'].update(mode='rear', max_seq_len=512)
        self.assertIn('mode=rear, max_seq_len=512', longbench_protocol(self.role))
        self.assertEqual(run_suite.public_role(self.role)['opencompass']['mode'], 'rear')
        self.role['opencompass']['mode'] = 'private-provider-value'
        self.assertNotIn('private-provider-value', longbench_protocol(self.role))

    def test_halluqa_reports_effective_sampling_without_opaque_fields(self):
        spec = self.role['opencompass']
        def sampling():
            return halluqa_protocol(self.role)['effective_sampling']
        self.assertEqual(sampling(), {'temperature':0, 'top_p':0.5})
        self.role['opencompass_generate'] = {'temperature':0.9}
        self.assertEqual(sampling()['temperature'], 0.9)
        spec.update(temperature=0.6)
        self.assertEqual(sampling()['temperature'], 0.6)
        spec.update(path='o1', extra_body={'top_p':0.7}, openai_extra_kwargs={
            'top_p':0.8, 'extra_body':{'temperature':1, 'top_p':0.3, 'seed':19,
                                       'private':'mock-secret', 'top_k':'mock-secret'}})
        self.assertEqual(sampling(), {'temperature':1, 'top_p':0.3, 'seed':19, 'top_k':'[REDACTED]'})
        self.assertNotIn('mock-secret', str(halluqa_protocol(self.role)))

    def test_halluqa_null_containers_and_null_sampling_value(self):
        for options, expected in [
            ({}, 0.5),
            ({'extra_body':None, 'openai_extra_kwargs':None}, 0.5),
            ({'extra_body':{'top_p':None}, 'openai_extra_kwargs':None}, None),
            ({'openai_extra_kwargs':{'extra_body':{'top_p':None}}}, None),
        ]:
            with self.subTest(options=options):
                role = dict(self.role, opencompass={'type':'Streaming', **options})
                self.assertEqual(halluqa_protocol(role)['effective_sampling']['top_p'], expected)
                self.assertEqual(role['opencompass'], {'type':'Streaming', **options})

    def test_missing_explicit_local_tokenizer_and_remote_id(self):
        from contextlib import chdir
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            launch = root/'launch'
            launch.mkdir()
            with chdir(launch):
                for name in ('target', 'judge'):
                    for value, expected in [('./missing', {launch/'missing'}),
                                            ('../missing', {root/'missing'}),
                                            ('org/model', set())]:
                        with self.subTest(role=name, value=value):
                            config = dict(target={}, judge={})
                            config[name] = dict(self.role, opencompass=dict(type='Streaming', tokenizer_path=value))
                            self.assertEqual(tokenizer_inputs(config), expected)
                self.assertFalse((launch/'missing').exists())
                self.assertFalse((root/'missing').exists())

    def test_effective_model_uses_sdk_request_precedence(self):
        cases = [
            ({}, 'shared'),
            ({'path':'native'}, 'native'),
            ({'path':'native', 'openai_extra_kwargs':{'model':'named'}}, 'named'),
            ({'extra_body':{'model':'body'}, 'openai_extra_kwargs':{'model':'named'}}, 'body'),
            ({'extra_body':{'model':'body'}, 'openai_extra_kwargs':{'extra_body':None}}, 'shared'),
            ({'extra_body':{'model':'body'}, 'openai_extra_kwargs':{
                'model':'named', 'extra_body':{'model':'final', 'opaque':'private'}}}, 'final'),
        ]
        for options, expected in cases:
            with self.subTest(options=options):
                role = dict(self.role, opencompass={'type':'Streaming', **options})
                self.assertEqual(model_identity(role, specification(role)), {'effective_model':expected})
                self.assertEqual(halluqa_protocol(role)['effective_model'], expected)
        self.assertEqual(model_identity({}, (MockBase, {'path':'provider-value'}, {})), {})
        self.assertEqual(model_identity({}, (Streaming, {'path':'base', 'extra_body':{
            'model':{'opaque':'private'}}}, {})), {'effective_model':'[REDACTED]'})

    def test_effective_model_hides_credentials_in_setup_and_judge_protocol(self):
        role = dict(self.role, headers_env={'X-Shared':'TEST_SHARED_HEADER'})
        cases = [
            ({'path':'prefix-shared-key'}, 'shared-key'),
            ({'key':['native-one', 'native-two'], 'path':'native-two'}, 'native-two'),
            ({'key':'ENV', 'openai_extra_kwargs':{'model':'prefix-key-two'}}, 'key-two'),
            ({'extra_body':{'model':'shared-header-suffix'}}, 'shared-header'),
            ({'openai_extra_kwargs':{'extra_headers':{'X-Key':'native-header'},
                                     'extra_body':{'model':'native-header'}}}, 'native-header'),
        ]
        with patch.dict(os.environ, OPENAI_API_KEY='key-one,key-two', TEST_SHARED_HEADER='shared-header'):
            for options, secret in cases:
                with self.subTest(options=options):
                    item = dict(role, opencompass={'type':'Streaming', **options})
                    config, _ = run_suite.validated_accuracy(dict(target=item, judge=item, datasets=['halluqa']))
                    snapshot = run_suite.setup_snapshot(config, {})
                    for report in (snapshot['target'], snapshot['judge'], snapshot['halluqa'],
                                   halluqa_protocol(config['judge'])):
                        self.assertEqual(report['effective_model'], '[REDACTED]')
                    self.assertNotIn(secret, str(snapshot))

    def test_response_header_aliases_protect_archived_model_names(self):
        from run_unified import redact
        options = dict(type='OpenAISDKResponse',
                       response_kwargs={'extra_headers': {'X-Route': 'first-route'}},
                       openai_extra_kwargs={'extra_headers': {'X-Route': 'second-route'}})
        for value in ('first-route', 'second-route', 'public'):
            with self.subTest(value=value):
                model = f'model-{value}'
                expected = model if value == 'public' else '[REDACTED]'
                role = dict(name=model, opencompass=options)
                public = redact(dict(model=role, execution=dict(accuracy=dict(judge=role))))
                self.assertEqual(public['model']['name'], expected)
                self.assertEqual(public['execution']['accuracy']['judge']['name'], expected)
                self.assertEqual(run_suite.public_role(dict(model=model, opencompass=options))['model'], expected)
                self.assertEqual(role['name'], model)

    def test_shared_model_name_has_one_archive_policy_for_both_roles(self):
        import run_unified
        target = dict(self.role, model='target-shared-key')
        judge = dict(self.role, model='judge-env-secret', opencompass=dict(type='Streaming', key='ENV'))
        with patch.dict(os.environ, OPENAI_API_KEY='first,env-secret'):
            config, _ = run_suite.validated_accuracy(dict(target=target, judge=judge, datasets=['halluqa']))
            snapshot = run_suite.setup_snapshot(config, {})
            unified = dict(model=dict(target, name=target['model']), execution=dict(
                accuracy=dict(judge=dict(judge, name=judge['model']))))
            del unified['model']['model'], unified['execution']['accuracy']['judge']['model']
            public = run_unified.redact(unified)
            for name in ('target', 'judge'):
                self.assertEqual(snapshot[name]['model'], '[REDACTED]')
                self.assertEqual(snapshot[name]['effective_model'], '[REDACTED]')
                self.assertEqual(run_suite.public_role(config[name])['model'], '[REDACTED]')
                self.assertEqual(specification(config[name])[1]['path'], config[name]['model'])
            self.assertEqual(public['model']['name'], '[REDACTED]')
            self.assertEqual(public['execution']['accuracy']['judge']['name'], '[REDACTED]')
            self.assertEqual(unified['model']['name'], target['model'])
            with self.assertRaisesRegex(ValueError, 'Restore the original value'):
                run_suite.validate_config(dict(target=dict(target, model='[REDACTED]'), judge=judge))
