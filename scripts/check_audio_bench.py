"""Verify offline WAV decoding, ASR sampling and multipart transcription in the native client."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import wave

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from vllm.benchmarks import serve
from perf_bench_serve import parse_options
from run_perf import main as run_perf


def main():
    uploads = []

    class Transcription(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            if (self.path != '/v1/audio/transcriptions' or
                    self.headers.get_content_type() != 'multipart/form-data' or
                    b'name="file"' not in body or b'RIFF' not in body or b'WAVE' not in body):
                self.send_error(400)
                return
            uploads.append(len(body))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                             b'data: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')

    with TemporaryDirectory() as temp, ThreadingHTTPServer(('127.0.0.1', 0), Transcription) as server:
        root = Path(temp)
        audio = root/'clips'
        audio.mkdir()
        with wave.open(str(audio/'sample.wav'), 'wb') as clip:
            clip.setparams((1, 2, 16000, 0, 'NONE', ''))
            clip.writeframes(bytes(3200))
        tokenizer = root/'tokenizer'
        PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'[UNK]': 0}, unk_token='[UNK]')),
                                unk_token='[UNK]').save_pretrained(tokenizer)
        opts = dict(model='mock', tokenizer=str(tokenizer), dataset_name='hf', dataset_path=str(audio),
                    hf_name='openslr/librispeech_asr', backend='openai-audio', endpoint='/v1/audio/transcriptions',
                    base_url=f'http://127.0.0.1:{server.server_port}', num_prompts=1, ready_check_timeout_sec=0,
                    save_detailed=True)
        config = root/'config.json'
        config.write_text(json.dumps(dict(vllm_bench_serve=opts)))
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            parser = argparse.ArgumentParser()
            serve.add_cli_args(parser)
            baseline = serve.main(parse_options(parser, opts))
            code = run_perf(['--config', str(config), '--output', str(root/'out')])
        finally:
            server.shutdown()
            worker.join()
        result = next((root/'out').glob('*/vllm-result.json'), None)
        saved = json.loads(result.read_text()) if result else {}
        fields = ('completed', 'generated_texts', 'output_lens')
        if len(uploads) != 2 or any(saved.get(k) != baseline[k] for k in fields):
            raise RuntimeError(f'Offline ASR results differ from native vLLM (uploads={len(uploads)})')
        if baseline['completed'] == 1:
            if code or saved['generated_texts'] != ['hello']:
                raise RuntimeError('Offline ASR did not return the mock transcription')
        else:
            # v0.11.0 attempts to decode an already decoded SSE message.
            for result in (baseline, saved):
                if len(result['errors']) != 1 or "'str' object has no attribute 'decode'" not in result['errors'][0]:
                    raise RuntimeError(f"Unexpected ASR failure: {result['errors']}")
            if code != 1:
                raise RuntimeError('Failed ASR request did not fail suite traffic acceptance')


if __name__ == '__main__':
    main()
