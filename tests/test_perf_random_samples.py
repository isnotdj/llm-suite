import argparse
from importlib.util import find_spec
from pathlib import Path
from multiprocessing import get_context
import os
import signal
import time
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def stalled_prompts(directory, worker, mode):
    # Ignore graceful termination to simulate a tokenizer stuck in native code.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    root = Path(directory)
    (root / str(worker)).write_text(str(os.getpid()))
    if worker == 1 and mode != 'interrupt':
        while not (root / '0').exists():
            time.sleep(.01)
        if mode == 'crash':
            os._exit(7)
        raise ValueError('tokenizer failed')
    time.sleep(60)
    yield worker, 'prompt', 1


def run_stalled_sampling(directory, mode):
    from perf_random_samples import collect_prompts

    def interrupt(signum, frame):
        raise KeyboardInterrupt('SIGTERM')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        collect_prompts(get_context('forkserver'), stalled_prompts,
                        [(directory, n, mode) for n in range(2)], [None, None], [1, 1], '', dict)
    except (KeyboardInterrupt, ValueError, RuntimeError) as exc:
        (Path(directory) / 'outcome').write_text(f'{type(exc).__name__}: {exc}')


class SamplingShutdown(unittest.TestCase):
    def test_workers_are_reaped_on_interrupt_error_and_crash(self):
        for mode, outcome in [('interrupt', 'KeyboardInterrupt: SIGTERM'), ('error', 'ValueError: tokenizer failed'),
                              ('crash', 'RuntimeError: Sampling worker exited before completing its prompts')]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                parent = get_context('spawn').Process(target=run_stalled_sampling, args=(tmp, mode))
                parent.start()
                try:
                    deadline = time.monotonic() + 10
                    while not all((root / str(n)).is_file() for n in range(2)):
                        self.assertLess(time.monotonic(), deadline, 'workers failed to start')
                        time.sleep(.02)
                    if mode == 'interrupt':
                        os.kill(parent.pid, signal.SIGTERM)
                    parent.join(5)
                    self.assertEqual(parent.exitcode, 0, 'sampling did not stop promptly')
                    self.assertEqual((root / 'outcome').read_text(), outcome)
                    for n in range(2):
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int((root / str(n)).read_text()), 0)
                finally:
                    if parent.is_alive():
                        parent.kill()
                    parent.join()
                    parent.close()


@unittest.skipUnless(find_spec('vllm'), 'requires native vLLM')
class ParallelRandomSamples(unittest.TestCase):
    def test_native_equivalence(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        from vllm.benchmarks.datasets import get_samples
        from vllm.transformers_utils.tokenizer import get_tokenizer
        from perf_random_samples import parallel_samples

        with tempfile.TemporaryDirectory() as tmp:
            path = os.environ.get('TEST_RANDOM_TOKENIZER', tmp)
            if path == tmp:
                vocab = {'[UNK]': 0, **{str(i): i + 1 for i in range(99)}}
                backend = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
                PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]').save_pretrained(tmp)
            tokenizer = get_tokenizer(path)
            args = argparse.Namespace(dataset_name='random', dataset_path=None, tokenizer=path,
                                      tokenizer_mode='auto', trust_remote_code=False, seed=317,
                                      num_prompts=9, random_prefix_len=32, random_input_len=64,
                                      random_output_len=16, random_range_ratio=0.3, no_oversample=False,
                                      request_id_prefix='test-', random_batch_size=1)
            for batch in (1, 4):
                args.random_batch_size = batch
                with self.subTest(batch=batch):
                    self.assertEqual(get_samples(args, tokenizer), parallel_samples(args, tokenizer, 8))


if __name__ == '__main__':
    unittest.main()
