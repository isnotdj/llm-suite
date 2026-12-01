"""Accelerate the deterministic per-prompt work of vLLM RandomDataset.sample."""
from multiprocessing import get_context
from multiprocessing.connection import wait


class NeedsRandomDraw(Exception):
    """The native generator needs the parent dataset's current RNG state."""


class DeferredRandom:
    def integers(self, *args, **kwargs):
        raise NeedsRandomDraw


def generate_prompts(tokenizer_id, mode, trust_remote_code, prefix, prefix_len, allowed, start, stride, lengths, offsets):
    from vllm.benchmarks.datasets import RandomDataset
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(tokenizer_id, tokenizer_mode=mode, trust_remote_code=trust_remote_code)
    dataset = RandomDataset()
    dataset._rng = DeferredRandom()
    for position, (length, offset) in enumerate(zip(lengths, offsets)):
        index = start + position * stride
        try:
            result = dataset.generate_token_sequence(
                index=index, input_len=int(length), offset=int(offset), tokenizer=tokenizer,
                vocab_size=tokenizer.vocab_size, prefix_token_ids=prefix, prefix_len=prefix_len,
                allowed_tokens=allowed)
        except NeedsRandomDraw:
            result = None
        yield index, result


def send_prompts(connection, generate, arguments):
    with connection:
        # A signal may interrupt Process.start() before the parent has a PID.
        # Wait for the parent's acknowledgement before doing any tokenizer work.
        try:
            connection.recv_bytes()
        except EOFError:
            return
        try:
            for item in generate(*arguments):
                connection.send(item)
        except Exception as exc:
            try:
                connection.send(exc)
            except Exception:
                connection.send(RuntimeError(f'{type(exc).__name__}: {exc}'))
            return
        connection.send(None)


def collect_prompts(context, generate, jobs, samples):
    # Each child owns one pipe. Observe whichever child is ready, even when an
    # earlier prompt is blocked. Only the destination index determines order.
    processes = []
    readers = set()
    try:
        for arguments in jobs:
            reader, child = context.Pipe()
            readers.add(reader)
            with child:
                process = context.Process(target=send_prompts, args=(child, generate, arguments))
                processes.append(process)
                process.start()
                reader.send_bytes(b'')

        while readers:
            for reader in wait(readers):
                try:
                    item = reader.recv()
                except EOFError as exc:
                    raise RuntimeError('Sampling worker exited before completing its prompts') from exc
                if item is None:
                    readers.remove(reader)
                    reader.close()
                elif isinstance(item, BaseException):
                    raise item
                else:
                    index, result = item
                    samples[index] = result
        for process in processes:
            process.join()
            if process.exitcode:
                raise RuntimeError(f'Sampling worker exited with status {process.exitcode}')
    finally:
        # Workers only construct in-memory prompts. Kill before joining so even
        # a tokenizer blocked in native code cannot hold up cancellation.
        for process in processes:
            if process.pid is not None and process.is_alive():
                process.kill()
        for process in processes:
            if process.pid is not None:
                process.join()
            process.close()
        for reader in readers:
            reader.close()


def parallel_samples(args, tokenizer, workers):
    from copy import deepcopy
    from vllm.benchmarks.datasets import RandomDataset
    from vllm.benchmarks.datasets.datasets import _parse_range_ratio
    from vllm.benchmarks.datasets.utils import get_sampling_params

    count = args.num_prompts
    workers = min(workers, count)
    ratio = args.random_range_ratio
    if isinstance(ratio, str):
        ratio = _parse_range_ratio(ratio)

    dataset = RandomDataset(random_seed=args.seed, dataset_path=args.dataset_path,
                            disable_shuffle=args.disable_shuffle)
    # Preview only the small arrays. The native sample loop owns the real RNG,
    # including prefix adjustment and any per-prompt draws during retries.
    lengths, _, offsets = get_sampling_params(
        deepcopy(dataset._rng), count, ratio, args.random_input_len, args.random_output_len, tokenizer)
    native_generate = dataset.generate_token_sequence
    prepared = [None] * count
    tokenizer_id = args.tokenizer or args.model

    def generate(**params):
        index = params['index']
        if index == 0:
            context = get_context('forkserver')
            context.set_forkserver_preload(['vllm.benchmarks.datasets'])
            jobs = ((tokenizer_id, args.tokenizer_mode, args.trust_remote_code, params['prefix_token_ids'],
                     params['prefix_len'], params['allowed_tokens'], worker, workers,
                     lengths[worker::workers], offsets[worker::workers]) for worker in range(workers))
            collect_prompts(context, generate_prompts, jobs, prepared)
        result = prepared[index]
        prepared[index] = None
        return native_generate(**params) if result is None else result

    dataset.generate_token_sequence = generate
    return dataset.sample(tokenizer=tokenizer, num_requests=count, prefix_len=args.random_prefix_len,
                          input_len=args.random_input_len, output_len=args.random_output_len,
                          range_ratio=ratio, request_id_prefix=args.request_id_prefix,
                          batchsize=args.random_batch_size, no_oversample=args.no_oversample)
