"""Run a real FastAPI child process and production performance CLI on localhost."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def make_tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    vocab = {'[UNK]': 0, **{chr(i): i - 31 for i in range(32, 127)}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    raw.pre_tokenizer = pre_tokenizers.Split('', behavior='isolated')
    raw.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]')
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message.role }}:"
        "{% if message.content is string %}{{ message.content }}"
        "{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %};"
        "{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
    )
    tokenizer.save_pretrained(path)
    return tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    make_tokenizer(root / 'discovered-model')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, MOCK_TOKENIZER=str(root / 'discovered-model'), TOKENIZERS_PARALLELISM='false')
    base = f'http://127.0.0.1:{port}'
    config = json.loads((REPO/'perf.example.json').read_text())
    config['vllm_bench_serve'].update(base_url=base, tokenizer=str(root/'discovered-model'),
                                     random_range_ratio={'input': '0.25', 'output': '0'})
    config.update(profiles=[{'name':'tiny', 'vllm_bench_serve':{'random_input_len':64,'random_output_len':16}}],
                  concurrency=[1, 2], requests_per_concurrency=2, overload_concurrency=[3], soak_requests=7,
                  slo={'ttft_ms':5000, 'tpot_ms':1000})
    with (root/'server.log').open('w') as log:
        server = subprocess.Popen([sys.executable,'-m','uvicorn','server:app','--app-dir',str(Path(__file__).parent),
                                   '--host','127.0.0.1','--port',str(port),'--log-level','warning'],env=env,stdout=log,stderr=log)
        try:
            # Importing torch and transformers under amd64 emulation can take over a minute.
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(base+'/health',timeout=1): break
                except OSError:
                    if server.poll() is not None: raise RuntimeError('Mock exited; see server.log')
                    time.sleep(.1)
            else: raise RuntimeError('Mock startup timeout')
            print(f'Mock ready: {base}; artifacts: {root}',flush=True)
            cfg = root/'perf.json'
            write(cfg, config)
            env['OPENAI_API_KEY'] = 'unused'
            subprocess.run([sys.executable, str(REPO/'scripts/run_perf.py'), '--config', str(cfg),
                            '--output',str(root/'outputs')], env=env, check=True, timeout=300)
            run = next((root/'outputs').iterdir())
            state = json.loads((run/'summary.json').read_text())['profiles']['tiny']
            measured = [point['expected'] for point in state['runs']]
            assert measured == [1, 2, 4, 3, 3, 3, 7], measured
            for point in state['runs']:
                setup = json.loads((run/point['result']).with_name('setup.json').read_text())
                assert setup['options']['ignore_eos'] is True
                result = json.loads((run/point['result']).read_text())
                assert result['completed'] == point['expected']
                assert len(result['generated_texts']) == point['expected']
                assert 'Serving Benchmark Result' in (run/point['report']).read_text()
            with urllib.request.urlopen(base+'/health') as response:
                stats = json.load(response)
            assert stats['ignore_eos'] == stats['requests'] == sum(measured), stats
            # In 0.34 warmups also receive pbar, including when tqdm is disabled.
            single = dict(config['vllm_bench_serve'], random_input_len=64, num_prompts=3,
                          num_warmups=2, disable_tqdm=True, ready_check_timeout_sec=0,
                          header=['X-Test-Route=single'])
            del single['model'], single['tokenizer']
            single.update(save_result=True, plot_timeline=True, input_len=48)
            write(cfg, dict(sample_workers=2, vllm_bench_serve=single))
            subprocess.run([sys.executable, str(REPO/'scripts/run_perf.py'), '--config', str(cfg),
                            '--output', str(root/'single')], env=env, check=True, timeout=180)
            summary = json.loads(next((root/'single').glob('*/summary.json')).read_text())
            assert summary['requests'] == dict(selected=3, dispatched=3, successful=3), summary
            with urllib.request.urlopen(base+'/health') as response:
                single_stats = json.load(response)
            assert single_stats['requests'] - stats['requests'] == 5, single_stats
            assert single_stats['routed'] == 5 and single_stats['tokenize_routed'] == 1, single_stats
            assert single_stats['discoveries'] == 1, single_stats
            single_dir = next((root/'single').iterdir())
            assert json.loads((single_dir/'setup.json').read_text())['options']['random_input_len'] == 48
            saved = next((single_dir/'exports').glob('*discovered-model*.json'))
            timeline = saved.with_suffix('.timeline.html')
            assert summary['artifacts']['export'] == 'complete', summary
            assert set(summary['export_files']) == {str(p.relative_to(single_dir)) for p in (saved, timeline)}
            assert timeline.is_file(), timeline
            write(cfg, dict(vllm_bench_serve=dict(single, save_result=False, num_warmups=0, num_prompts=1)))
            subprocess.run([sys.executable, str(REPO/'scripts/run_perf.py'), '--config', str(cfg),
                            '--output', str(root/'plot-only')], env=env, check=True, timeout=180)
            plotted_dir = next((root/'plot-only').iterdir())
            plotted = json.loads((plotted_dir/'summary.json').read_text())
            timeline = next((plotted_dir/'exports').glob('*.timeline.html'))
            assert plotted['artifacts']['export'] == 'complete' and Path(plotted['export_path']) == timeline
            assert list(plotted['export_files']) == [str(timeline.relative_to(plotted_dir))]
            rerank = dict(model='fixture', tokenizer=str(root/'discovered-model'), base_url=base,
                          backend='vllm-rerank', endpoint='/v1/rerank', dataset_name='random-rerank',
                          random_batch_size=4, num_prompts=4, random_input_len=32)
            write(cfg, dict(vllm_bench_serve=rerank))
            subprocess.run([sys.executable, str(REPO/'scripts/run_perf.py'), '--config', str(cfg),
                            '--output', str(root/'rerank')], env=env, check=True, timeout=180)
            ranked = json.loads(next((root/'rerank').glob('*/summary.json')).read_text())
            assert ranked['requests'] == dict(selected=1, dispatched=1, successful=1), ranked
            batched = dict(rerank, dataset_name='random', random_batch_size=2, ready_check_timeout_sec=0,
                           header=['X-Test-Route=batched-random'])
            write(cfg, dict(vllm_bench_serve=batched))
            subprocess.run([sys.executable, str(REPO/'scripts/run_perf.py'), '--config', str(cfg),
                            '--output', str(root/'batched-rerank')], env=env, check=True, timeout=180)
            ranked = json.loads(next((root/'batched-rerank').glob('*/summary.json')).read_text())
            assert ranked['requests'] == dict(selected=2, dispatched=2, successful=2), ranked
            pooling = dict(rerank, backend='vllm-pooling', endpoint='/pooling', dataset_name='random',
                           random_batch_size=2, ready_check_timeout_sec=0)
            write(cfg, dict(vllm_bench_serve=pooling))
            subprocess.run([sys.executable, str(REPO/'scripts/run_perf.py'), '--config', str(cfg),
                            '--output', str(root/'pooling')], env=env, check=True, timeout=180)
            pooled = json.loads(next((root/'pooling').glob('*/summary.json')).read_text())
            assert pooled['requests'] == dict(selected=2, dispatched=2, successful=2), pooled
            write(root/'verification.json', dict(counts=measured, server=stats))
        finally:
            server.terminate()
            try: server.wait(timeout=5)
            except subprocess.TimeoutExpired: server.kill();server.wait()

if __name__=='__main__': main()
