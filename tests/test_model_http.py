import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
import sys
from threading import Thread
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from yarl import URL
from model_http import model_post, openai_client


class RedirectTests(unittest.TestCase):
    def setUp(self):
        self.received = []
        def listen():
            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            return f'http://127.0.0.1:{server.server_port}'

        class Handler(BaseHTTPRequestHandler):
            def do_POST(handler):
                handler.rfile.read(int(handler.headers.get('Content-Length', 0)))
                self.received.append((handler.path, handler.headers.get('X-Route')))
                if handler.path.endswith('/chat/completions'):
                    handler.send_response(307)
                    handler.send_header('Location', self.destination)
                    handler.end_headers()
                else:
                    handler.send_response(200)
                    handler.send_header('Content-Type', 'application/json')
                    handler.end_headers()
                    handler.wfile.write(json.dumps(dict(id='mock', choices=[])).encode())

            def log_message(handler, *args):
                pass
        self.origin = listen()
        self.other = listen()

    def test_perf_checks_every_redirect_hop(self):
        from aiohttp import ClientSession
        async def run():
            async with ClientSession() as session:
                dispatches = []
                def record_dispatch():
                    dispatches.append(True)

                async def post(base=self.origin):
                    async with model_post(session, origin=URL(self.origin), url=base+'/chat/completions',
                                          headers={'X-Route': 'test'}, on_dispatch=record_dispatch) as response:
                        self.assertEqual(response.status, 200)
                with self.assertRaisesRegex(ValueError, 'Cross-origin'):
                    await post(self.other)
                with self.assertRaises(TypeError):
                    async with model_post(session, origin=URL(self.origin), url=self.origin+'/result',
                                          json=object(), on_dispatch=record_dispatch):
                        pass
                self.assertEqual(dispatches, [])
                self.destination = '/result'
                await post()
                self.assertEqual(len(dispatches), 1)
                self.destination = self.other+'/other'
                with self.assertRaisesRegex(ValueError, 'Cross-origin'):
                    await post()
                self.assertEqual(len(dispatches), 2)
        asyncio.run(run())
        self.assertEqual(self.received, [('/chat/completions', 'test'), ('/result', 'test'), ('/chat/completions', 'test')])

    @unittest.skipUnless(find_spec('openai'), 'requires accuracy SDK')
    def test_accuracy_checks_every_redirect_hop(self):
        with openai_client(base_url=self.origin, api_key='mock', timeout=2,
                           default_headers={'X-Route': 'test'}) as client:
            self.destination = '/result'
            client.chat.completions.create(model='mock', messages=[])
            self.destination = self.other+'/other'
            with self.assertRaisesRegex(ValueError, 'Cross-origin'):
                client.chat.completions.create(model='mock', messages=[])
        self.assertEqual(self.received, [('/chat/completions', 'test'), ('/result', 'test'), ('/chat/completions', 'test')])

    @unittest.skipUnless(find_spec('openai'), 'requires accuracy SDK')
    def test_judge_cross_origin_is_a_dataset_configuration_error(self):
        from halluqa_eval import judge, JudgeConfigurationError
        self.destination = self.other + '/other'
        with openai_client(base_url=self.origin, api_key='mock', timeout=2,
                           default_headers={'X-Route': 'test'}) as client:
            with self.assertRaisesRegex(JudgeConfigurationError, 'cross_origin_request'):
                judge(client, dict(model='mock', messages=[]), sleep=lambda _: self.fail('unexpected retry'))
        self.assertEqual(self.received, [('/chat/completions', 'test')])
