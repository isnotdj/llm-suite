"""Send model requests only to the origin selected for that model."""
import os
import re
from urllib.parse import urlsplit


REDACTED_VALUE = '[REDACTED]'


def require_original_value(value, field):
    if value == REDACTED_VALUE:
        raise ValueError(f'{field} contains the archive placeholder {REDACTED_VALUE}. Restore the original value before running.')


def validated_api_key(key, field):
    if not isinstance(key, str) or not key or not key.isascii() or not key.isprintable() or key != key.strip():
        raise ValueError(f'{field} requires a nonempty printable ASCII key without surrounding whitespace')
    require_original_value(key, field)
    return key


def validate_header_name(name, field):
    if not isinstance(name, str) or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name):
        raise ValueError(f'Invalid HTTP header name in {field}')


def bench_headers(entries):
    """Resolve case-insensitive overrides before validating the effective values."""
    merged = {}
    for entry in entries:
        if not isinstance(entry, str) or '=' not in entry:
            raise ValueError('--header requires NAME=VALUE')
        name, value = entry.split('=', 1)
        name = name.strip(' \t')
        validate_header_name(name, '--header')
        merged[name.lower()] = (name, value)
    for name, value in merged.values():
        # aiohttp encodes field values as UTF-8. Reject control characters
        # and unencodable surrogates before applying the native CLI's strip().
        if re.search(r'[\x00-\x08\x0a-\x1f\x7f\ud800-\udfff]', value):
            raise ValueError(f'Invalid HTTP header value for {name} in --header')
    return {name: value.strip() for name, value in merged.values()}


def bench_secrets(*blocks):
    # Error handling may see a partially validated configuration.
    values = {os.environ.get('OPENAI_API_KEY')}
    for block in blocks:
        if not isinstance(block, dict) or not isinstance(block.get('header'), list):
            continue
        for entry in block['header']:
            try:
                values.update(bench_headers([entry]).values())
            except ValueError:
                continue  # Invalid entries cannot have reached the transport.
    return sorted(filter(None, values), key=len, reverse=True)


def redact_values(text, secrets):
    for value in secrets:
        text = text.replace(value, '[REDACTED]')
    return text


class ModelOriginError(ValueError):
    """A model request would leave its configured origin."""


def parse_base_url(value, field):
    """Validate the service root before appending model or control paths."""
    message = f'{field} must be an HTTP(S) base URL without credentials, query or fragment'
    if not isinstance(value, str):
        raise ValueError(message)
    try:
        url = urlsplit(value)
        _ = url.port  # Access validates the port, including its range.
        host = url.hostname
    except ValueError:
        raise ValueError(message) from None
    if (url.scheme not in ('http', 'https') or not host or url.username is not None
            or '?' in value or '#' in value):
        raise ValueError(message)
    return url


def openai_client(*, base_url, api_key, timeout, default_headers):
    from openai import DefaultHttpxClient, OpenAI

    base_url = base_url or os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1'
    parse_base_url(base_url, 'Model base URL')

    def check_origin(request):
        url = request.url
        if (url.scheme, url.raw_host, url.port) != (base.scheme, base.raw_host, base.port):
            raise ModelOriginError('Cross-origin model redirect refused')

    transport = DefaultHttpxClient(base_url=base_url, event_hooks={'request': [check_origin]})
    base = transport.base_url
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0,
                  http_client=transport,
                  default_headers=default_headers)


def model_post(session, *, origin, url, on_dispatch=None, **kwargs):

    async def check_origin(request, handler):
        nonlocal on_dispatch
        if request.url.origin() != origin:
            raise ModelOriginError('Cross-origin model redirect refused')
        if on_dispatch is not None:
            on_dispatch()
            on_dispatch = None  # Redirects belong to the same measured request.
        return await handler(request)

    # aiohttp invokes request middleware before sending each redirect hop.
    return session.post(url=url, middlewares=(check_origin,), **kwargs)
