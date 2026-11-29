"""Exercise the pinned vLLM dataset adapters during the offline fat image build."""
import argparse
from pathlib import Path

from perf_stage_inputs import validate_sharegpt_media

from transformers import AutoTokenizer
from vllm.benchmarks import serve


TOKENIZER = '/opt/tokenizers/deepseek-v4.1-flash-1017'
DATASET_ARGS = {
    'sharegpt': ['--backend', 'openai-chat', '--dataset-name', 'sharegpt',
                 '--dataset-path', '/nas/perf-data/sharegpt/sharegpt.json', '--sharegpt-output-len', '128'],
    'instructcoder': ['--backend', 'openai', '--dataset-name', 'hf',
                      '--dataset-path', '/nas/perf-data/instructcoder', '--hf-name', 'likaixin/InstructCoder',
                      '--hf-output-len', '128'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASET_ARGS)
    name = parser.parse_args().dataset
    bench = argparse.ArgumentParser(allow_abbrev=False)
    serve.add_cli_args(bench)
    args = bench.parse_args(['--model', TOKENIZER, '--num-prompts', '1', '--no-oversample', '--seed', '42',
                             *DATASET_ARGS[name]])
    if name == 'sharegpt':
        # The bundled text dataset must also work without any external snapshot.
        validate_sharegpt_media(Path(args.dataset_path), ())
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True, trust_remote_code=False)
    samples = serve.get_samples(args, tokenizer)
    if len(samples) != 1 or not samples[0].prompt or samples[0].prompt_len <= 0:
        raise ValueError(f'{name}: expected one usable request from the vLLM adapter')
    print(f'{name}: sampled one request ({samples[0].prompt_len} input tokens)')


if __name__ == '__main__':
    main()
