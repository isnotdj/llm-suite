"""Bind a configured remote OpenCompass model to its public generate API."""
from copy import deepcopy
import os
from pathlib import Path
from importlib import import_module
from inspect import isclass, signature

from eval_concurrency import check_cancelled
from model_http import REDACTED_VALUE, parse_base_url


# Only publish scalar settings whose meaning and type are known. Provider-specific
# config, including nested HTTP options, is opaque and may contain credentials.
PUBLIC_NUMBERS = {'max_seq_len', 'max_out_len', 'max_tokens', 'max_completion_tokens', 'query_per_second',
                  'retry', 'timeout', 'max_workers', 'temperature', 'top_p', 'stream_chunk_size'}
TRUNCATION_MODES = {'none', 'front', 'mid', 'rear'}
PUBLIC_SWITCHES = {'stream', 'verbose', 'rpm_verbose', 'finish_reason_confirm', 'logprobs'}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            yield from strings(child)


def public_options(options, secrets=None):
    if not isinstance(options, dict):
        if secrets is not None:
            secrets.extend(strings(options))
        return REDACTED_VALUE
    result = {}
    for key, value in options.items():
        if key == 'type' and isinstance(value, str) and all(s.isidentifier() for s in value.split('.')):
            result[key] = value
        elif key == 'mode' and isinstance(value, str) and value in TRUNCATION_MODES:
            result[key] = value
        elif ((key in PUBLIC_NUMBERS and type(value) in (int, float))
              or (key in PUBLIC_SWITCHES and type(value) is bool)):
            result[key] = value
        elif key in ('openai_extra_kwargs', 'extra_body') and isinstance(value, dict):
            # Preserve public sampling settings without archiving opaque nested data.
            result[key] = public_options({k:v for k,v in value.items() if k in PUBLIC_NUMBERS or k in PUBLIC_SWITCHES}, secrets)
            for k, v in value.items():
                if k not in result[key]:
                    result[key][k] = REDACTED_VALUE
                    if secrets is not None:
                        secrets.extend(strings(v))
        else:
            result[key] = REDACTED_VALUE
            if secrets is not None:
                secrets.extend(strings(value))
    return result


def origin(url):
    parsed = parse_base_url(url, 'OpenCompass endpoint')
    return parsed.scheme, parsed.hostname, parsed.port if parsed.port is not None else (443 if parsed.scheme == 'https' else 80)


def is_chat_sdk(cls):
    import opencompass.models as exports
    return cls in (getattr(exports, 'OpenAISDK', None), getattr(exports, 'OpenAISDKStreaming', None))


def bind_connection(cls, params, role, sdk):
    fields = signature(cls).parameters
    from run_suite import api_key, accuracy_headers
    from opencompass.models.openai_api import OPENAI_API_BASE

    endpoint = next((key for key in ('openai_api_base', 'base_url', 'api_base', 'url') if key in fields), None)
    base = role['base_url']
    if endpoint and endpoint != 'url':
        default = base
        if endpoint == 'openai_api_base' and fields[endpoint].default == OPENAI_API_BASE:
            default = base.rstrip('/') + '/chat/completions'
        params.setdefault(endpoint, default)
    # A provider-specific 'url' may name any API operation. Only use it as
    # evidence of the destination when the operator supplied it explicitly.
    # Only explicit suite credentials are inherited. A provider's ENV default
    # (including native key rotation) belongs to the provider.
    key = None
    if 'key' in fields and 'key' not in params and ('api_key' in role or 'api_key_env' in role):
        key = api_key(role)
        if key is None:
            raise ValueError('api_key_env refers to an unset environment variable')
    http = params.get('http_client_cfg', {})
    native_headers = (http.get('headers', {}) if isinstance(http, dict) and 'http_client_cfg' in fields
                      else params.get('extra_headers', {}))
    if (role.get('headers') or role.get('headers_env')) and not isinstance(native_headers, dict):
        raise ValueError(f'{cls.__name__}: native headers must be a mapping to inherit headers')
    extra = params.get('openai_extra_kwargs')
    request_headers = extra.get('extra_headers') if sdk and isinstance(extra, dict) else None
    overridden = {name.lower() for name in native_headers} if isinstance(native_headers, dict) else set()
    if isinstance(request_headers, dict):
        overridden.update(name.lower() for name in request_headers)
    headers = accuracy_headers(role, overridden=overridden)

    if sdk and (role.get('headers') or role.get('headers_env')):
        if (extra is not None and not isinstance(extra, dict)
                or request_headers is not None and not isinstance(request_headers, dict)):
            raise ValueError('Combining shared headers requires mappings for openai_extra_kwargs and extra_headers')
        # The SDK writes its authentication after httpx client defaults. Bind
        # shared names at request scope, retaining any explicit native override.
        shared_names = {name.lower() for field in ('headers', 'headers_env') for name in role.get(field, {})}
        request_names = {name.lower() for name in (request_headers or {})}
        request_defaults = dict(headers)
        for name, value in native_headers.items():
            if name.lower() in shared_names and name.lower() not in request_names:
                request_defaults[name] = value
        if request_defaults:
            params['openai_extra_kwargs'] = {
                **(extra or {}), 'extra_headers': {**request_defaults, **(request_headers or {})},
            }
    if key is None and not headers:
        return
    inherited = 'api_key' if key is not None else 'headers'
    if not sdk:
        raise ValueError(f'{cls.__name__}: cannot inherit {inherited}; configure native credentials or headers')
    urls = params.get(endpoint)
    urls = urls if isinstance(urls, list) else [urls]
    if not urls or not all(isinstance(url, str) and origin(url) == origin(base) for url in urls):
        raise ValueError(f'{cls.__name__}: {inherited} requires a matching OpenCompass endpoint')
    # The pinned SDK builds httpx.Client from this dict, including on retries.
    # Its default redirect policy is off. Limit transport customization only
    # when this adapter is responsible for supplying shared credentials.
    safe_fields = {'headers', 'follow_redirects', 'trust_env', 'verify', 'http1', 'http2'}
    if (not isinstance(http, dict) or http.keys() - safe_fields or http.get('follow_redirects', False)
            or http.get('trust_env', False) or params.get('openai_proxy_url')):
        raise ValueError(f'{cls.__name__}: {inherited} conflicts with http_client_cfg or openai_proxy_url')
    params['http_client_cfg'] = dict(http, trust_env=False)
    if key is not None:
        params['key'] = key


class NativeRole(dict):
    """JSON serializes only the original config. Bindings live in this process."""
    def __init__(self, role):
        super().__init__(role)
        self.bindings = {}
        self.secrets = set()

    @classmethod
    def prepare(cls, role):
        return cls(role) if 'opencompass' in role and not isinstance(role, cls) else role


def base_binding(role):
    import opencompass.models as exports
    models = exports
    from opencompass.models.base_api import BaseAPIModel

    spec = role['opencompass']
    if not isinstance(spec, dict) or not isinstance(spec.get('type'), str):
        raise ValueError('opencompass requires type and native constructor arguments')
    name = spec['type'].removeprefix('opencompass.models.')
    if '.' in name:
        if not spec['type'].startswith('opencompass.models.') or not all(part.isidentifier() for part in name.split('.')):
            raise ValueError('Expected an OpenCompass model class')
        module, name = name.rsplit('.', 1)
        try:
            models = import_module('opencompass.models.' + module)
        except ImportError as exc:
            raise ValueError(f'Cannot load OpenCompass model module {module}') from exc
    cls = getattr(models, name, None)
    if not isclass(cls) or not issubclass(cls, BaseAPIModel) or cls is BaseAPIModel:
        raise ValueError('opencompass.type must name a remote model exported by opencompass.models')
    params = {k: deepcopy(v) for k, v in spec.items() if k != 'type'}
    if REDACTED_VALUE in strings(spec) or REDACTED_VALUE in strings(role.get('opencompass_generate', {})):
        raise ValueError('Restore redacted OpenCompass options before running')
    fields = signature(cls).parameters
    sdk = is_chat_sdk(cls)
    bind_connection(cls, params, role, sdk)

    def inherit(key, value):
        if key in fields and value is not None:
            params.setdefault(key, value)

    inherit('path', role.get('model', role.get('name')))
    inherit('tokenizer_path', role.get('tokenizer'))
    inherit('timeout', role.get('timeout'))
    # YAML/JSON suite mappings use string keys; upstream looks up integer HTTP status codes.
    codes = params.get('status_code_mappings')
    if isinstance(codes, dict):
        params['status_code_mappings'] = {int(k) if isinstance(k, str) and k.isascii() and k.isdecimal() else k: v
                                          for k, v in codes.items()}
    values = role.get('opencompass_generate', {})
    if not isinstance(values, dict):
        raise ValueError('opencompass_generate requires a mapping of generate() keyword arguments')
    if 'temperature' not in values:
        inherit('temperature', role.get('temperature'))
    generation = {'max_out_len': role['max_tokens']} if 'max_tokens' in role else {}
    generation.update(values)
    signature(cls).bind(**params)
    signature(cls.generate).bind(None, [], **generation)
    env_secrets = []
    if 'key' in fields and params.get('key', fields['key'].default) == 'ENV':
        if sdk or cls.__module__.startswith('opencompass.models.openai'):
            value = os.environ.get('OPENAI_API_KEY')
            if not value:
                raise ValueError(f'{cls.__name__} requires environment variable OPENAI_API_KEY')
            env_secrets.extend(value.split(','))
        elif cls is getattr(exports, 'ClaudeSDK', None):
            value = os.environ.get('ANTHROPIC_API_KEY')
            if not value:
                raise ValueError('ClaudeSDK requires environment variable ANTHROPIC_API_KEY')
            env_secrets.append(value)
    if params.get('openai_proxy_url') == 'ENV':
        from opencompass.models.openai_api import OpenAI
        if issubclass(cls, OpenAI):
            if 'OPENAI_PROXY_URL' not in os.environ:
                raise ValueError(f'{cls.__name__} requires environment variable OPENAI_PROXY_URL')
            env_secrets.append(os.environ['OPENAI_PROXY_URL'])
    if isinstance(role, NativeRole):
        sensitive = []
        public_options(role['opencompass'], sensitive)
        sensitive.extend(strings(params.get('key')))
        if isinstance(params.get('http_client_cfg'), dict):
            sensitive.extend(strings(params['http_client_cfg'].get('headers')))
        if isinstance(params.get('openai_extra_kwargs'), dict):
            sensitive.extend(strings(params['openai_extra_kwargs'].get('extra_headers')))
        public_options(generation, sensitive)
        sensitive.extend(env_secrets)
        role.secrets.update(filter(None, sensitive))
    return cls, params, generation


def chat_request_overrides(params):
    """Match the pinned SDK's create() kwargs and final HTTP body precedence."""
    extra = params.get('openai_extra_kwargs')
    if extra is not None and not isinstance(extra, dict):
        return None
    kwargs = extra or {}
    body = kwargs.get('extra_body', params.get('extra_body'))
    if body is not None and not isinstance(body, dict):
        return None
    return {**kwargs, **(body or {})}


def role_credentials(role):
    """Credential values are distinct from opaque options such as model paths."""
    yield from strings(role.get('headers'))
    key_env = role.get('api_key_env', 'OPENAI_API_KEY')
    shared_key = role.get('api_key')
    if 'api_key' not in role and isinstance(key_env, str) and '\0' not in key_env:
        shared_key = os.environ.get(key_env)
    yield from strings(shared_key)
    for name in role.get('headers_env', {}).values():
        if isinstance(name, str) and name and '\0' not in name:
            yield from strings(os.environ.get(name))
    params = role.get('opencompass')
    if not isinstance(params, dict):
        return
    # The native SDK rotates comma-separated keys only in ENV mode. With
    # no explicit shared key the adapter leaves the class default in place.
    implicit_env = 'api_key' not in role and 'api_key_env' not in role
    if params.get('key', 'ENV' if implicit_env else shared_key) == 'ENV':
        yield from os.environ.get('OPENAI_API_KEY', '').split(',')
        if str(params.get('type', '')).rsplit('.', 1)[-1] == 'ClaudeSDK':
            yield from strings(os.environ.get('ANTHROPIC_API_KEY'))
    else:
        yield from strings(params.get('key'))
    yield from strings(params.get('extra_headers'))
    http = params.get('http_client_cfg')
    if isinstance(http, dict):
        yield from strings(http.get('headers'))
        yield from strings(http.get('auth'))
    # Archive protection covers both configured sources, even if one overrides the other.
    for field in ('response_kwargs', 'openai_extra_kwargs'):
        extra = params.get(field)
        if isinstance(extra, dict):
            yield from strings(extra.get('extra_headers'))


def public_model_name(role, model):
    if model is None:
        return None
    if not isinstance(model, str) or any(value and value in model for value in role_credentials(role)):
        return REDACTED_VALUE
    return model


def model_identity(role, binding):
    cls, params, _ = binding
    if not is_chat_sdk(cls):
        return {}
    overrides = chat_request_overrides(params)
    if overrides is None:
        return {}
    model = overrides.get('model', params.get('path'))
    return {'effective_model': public_model_name(role, model)}


def halluqa_sampling(cls, params, generation):
    import opencompass.models as exports
    from opencompass.models.openai_api import OAI_REASONING_MODEL_LIST
    body = params.get('extra_body')
    overrides = chat_request_overrides(params)
    if overrides is None or (body is not None and not isinstance(body, dict)):
        raise ValueError('HalluQA request overrides and extra_body must be mappings or null')
    reasoning = any(model in params.get('path', '') for model in OAI_REASONING_MODEL_LIST)
    request = {}
    if not reasoning:
        temperature = params.get('temperature')
        if temperature is None and cls is exports.OpenAISDKStreaming:
            temperature = generation['temperature']
        request['temperature'] = temperature
    request.update(overrides)
    if reasoning and 'temperature' not in request:
        raise ValueError('Reasoning model omits HalluQA temperature; set a supported request temperature')
    # Archive only known sampling fields. Provider options and headers stay opaque.
    fields = ('temperature', 'top_p', 'top_k', 'min_p', 'seed', 'frequency_penalty', 'presence_penalty')
    return {key: value if value is None or type(value) in (int, float) else REDACTED_VALUE
            for key, value in request.items() if key in fields}


def halluqa_binding(binding):
    import opencompass.models as exports
    cls, constructor, method = binding
    params, generation = deepcopy(constructor), dict(method)
    if not is_chat_sdk(cls):
        raise ValueError(f'{cls.__name__} has no verified HalluQA temperature and top_p binding')
    generation.setdefault('max_out_len', 10)
    # OpenAISDK reads its constructor temperature even when generate()
    # receives one. Streaming honors both, with constructor precedence.
    if cls is getattr(exports, 'OpenAISDK', None):
        params.setdefault('temperature', generation.get('temperature', 0))
    elif params.get('temperature') is None:
        generation.setdefault('temperature', 0)
    request = halluqa_sampling(cls, params, generation)
    if 'top_p' not in request:
        kwargs = params.get('openai_extra_kwargs') or {}
        params['openai_extra_kwargs'] = {**kwargs, 'top_p': 0.5}
    signature(cls).bind(**params)
    signature(cls.generate).bind(None, [], **generation)
    return cls, params, generation


def specification(role, *, halluqa=False):
    if isinstance(role, NativeRole) and halluqa in role.bindings:
        return role.bindings[halluqa]
    binding = halluqa_binding(specification(role)) if halluqa else base_binding(role)
    if isinstance(role, NativeRole):
        role.bindings[halluqa] = binding
    return binding


def tokenizer_inputs(config):
    paths = set()
    for name in ('target', 'judge'):
        role = config[name]
        if 'opencompass' in role:
            _, params, _ = specification(role)
            value = params.get('tokenizer_path') or params.get('path')
            if isinstance(value, str) and value:
                path = Path(value).expanduser()
                if path.is_absolute() or value.startswith(('./', '../')) or path.exists():
                    paths.add(path.resolve())
    return paths


def longbench_protocol(target):
    prompt = 'v1 raw chat prompts'
    if 'opencompass' not in target:
        return prompt + '; no truncation'
    cls, params, _ = specification(target)
    bound = signature(cls).bind(**params)
    bound.apply_defaults()
    settings = public_options({key: bound.arguments[key] for key in ('mode', 'max_seq_len')
                               if key in bound.arguments})
    details = ', '.join(f'{key}={value}' for key, value in settings.items())
    description = f'{prompt}; input handling by {cls.__name__}'
    return f'{description} ({details})' if details else description


def halluqa_protocol(role, binding=None):
    report = dict(votes=5, judge_invalid_attempts=5)
    if 'opencompass' not in role:
        return dict(report, temperature=0, top_p=0.5, max_tokens=10)
    binding = binding if binding is not None else specification(role, halluqa=True)
    cls, params, generation = binding
    return dict(report, **model_identity(role, binding), model_class=cls.__name__, constructor=public_options(params),
                generate_kwargs=public_options(generation), effective_sampling=halluqa_sampling(cls, params, generation))


class CompassModel:
    def __init__(self, role, *, halluqa=False):
        binding = specification(role, halluqa=halluqa)
        if halluqa:
            self.protocol = halluqa_protocol(role, binding)
        cls, params, self.generation = binding
        self.model = cls(**deepcopy(params))

    def texts(self, messages, count=1):
        from opencompass.utils.prompt import PromptList
        roles = {'user': 'HUMAN', 'assistant': 'BOT', 'system': 'SYSTEM'}
        outputs = []
        for _ in range(count):
            check_cancelled()
            prompt = PromptList([dict(role=roles[msg['role']], prompt=deepcopy(msg['content'])) for msg in messages])
            # One admitted sample owns at most one in-flight generation, including
            # HalluQA's five votes. The worker pool owns request concurrency.
            result = self.model.generate([prompt], **self.generation)
            if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], str):
                raise ValueError('Expected one text per input from OpenCompass generate()')
            outputs.extend(result)
        return outputs
