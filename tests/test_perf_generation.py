import unittest
from pathlib import Path
import sys
from types import SimpleNamespace

from aiohttp import ClientSession, web
from yarl import URL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from perf_bench_serve import observe_requests
from perf_vendor.endpoint_request_func import ASYNC_REQUEST_FUNCS, RequestFuncInput


class NativeRequestParity(unittest.IsolatedAsyncioTestCase):
    async def test_chat_uses_native_streams_ids_and_profiler_requests(self):
        calls = []

        async def endpoint(request):
            calls.append((request.path, request.headers.get('x-request-id'), await request.json()))
            if request.path.endswith('_profile'):
                return web.Response(status=403)
            return web.Response(status=200, content_type='text/event-stream', body=b'')

        app = web.Application()
        app.router.add_post('/{path:.*}', endpoint)
        runner = web.AppRunner(app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        origin = URL.build(scheme='http', host='127.0.0.1', port=runner.addresses[0][1])
        serve = SimpleNamespace(get_samples=None, ASYNC_REQUEST_FUNCS=ASYNC_REQUEST_FUNCS)
        counts = dict(dispatched=0, successful=0)

        async def run(handler, session):
            outcomes = []
            for path, measured in [('v1/chat/completions', False), ('start_profile', False),
                                   ('v1/chat/completions', True), ('stop_profile', False)]:
                item = RequestFuncInput('hello', str(origin / path), 1, 2, 'model',
                                        extra_headers={'x-request-id': 'configured'},
                                        request_id='trial-0' if measured else None)
                result = await handler(request_func_input=item, session=session,
                                       **({'pbar': None} if measured else {}))
                outcomes.append((result.success, result.generated_text, result.error, result.output_tokens))
            return outcomes

        async with ClientSession() as session:
            expected = await run(ASYNC_REQUEST_FUNCS['openai-chat'], session)
            with observe_requests(serve, counts, None, {}, origin=origin, headers={'x-request-id': 'configured'}):
                actual = await run(serve.ASYNC_REQUEST_FUNCS['openai-chat'], session)
        self.assertEqual(actual, expected)
        self.assertEqual(calls[:4], calls[4:])
        self.assertEqual(counts, dict(dispatched=1, successful=int(expected[2][0])))
        self.assertIs(serve.ASYNC_REQUEST_FUNCS, ASYNC_REQUEST_FUNCS)
