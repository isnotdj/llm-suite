"""Parallelize the per-prompt step of vLLM 0.11.0 RandomDataset.sample."""
from multiprocessing import get_context
from multiprocessing.connection import wait


def generate_prompts(tokenizer_id, mode, trust_remote_code, prefix, start, stride, lengths, offsets):
    from vllm.benchmarks.datasets import RandomDataset
    from vllm.transformers_utils.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(tokenizer_id, tokenizer_mode=mode, trust_remote_code=trust_remote_code)
    dataset = RandomDataset()
    for position, (length, offset) in enumerate(zip(lengths, offsets)):
        index = start + position * stride
        text, size = dataset.generate_token_sequence(
            index=index, input_len=int(length), offset=int(offset), tokenizer=tokenizer,
            vocab_size=tokenizer.vocab_size, prefix_token_ids=prefix, prefix_len=len(prefix))
        yield index, text, size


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


def collect_prompts(context, generate, jobs, samples, outputs, request_id_prefix, sample_type):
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
                    index, text, size = item
                    samples[index] = sample_type(prompt=text, prompt_len=size, expected_output_len=int(outputs[index]),
                                                 request_id=request_id_prefix + str(index))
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
    from vllm.benchmarks.datasets import RandomDataset, SampleRequest

    dataset = RandomDataset(random_seed=args.seed, dataset_path=args.dataset_path)
    count = args.num_prompts
    lengths, outputs, offsets = dataset.get_sampling_params(
        count, args.random_range_ratio, args.random_input_len, args.random_output_len, tokenizer)
    prefix = dataset.get_prefix(tokenizer, args.random_prefix_len)
    workers = min(workers, count)
    # Start from a clean interpreter, sharing the heavy vLLM imports among workers.
    context = get_context('forkserver')
    context.set_forkserver_preload(['vllm.benchmarks.datasets'])
    tokenizer_id = args.tokenizer if args.tokenizer is not None else args.model
    jobs = ((tokenizer_id, args.tokenizer_mode, args.trust_remote_code, prefix, worker, workers,
             lengths[worker::workers], offsets[worker::workers]) for worker in range(workers))
    samples = [None] * count
    collect_prompts(context, generate_prompts, jobs, samples, outputs, args.request_id_prefix, SampleRequest)

    batch_size = args.random_batch_size
    if batch_size == 1:
        return samples
    batches = []
    for start in range(0, count, batch_size):
        batch = samples[start:start + batch_size]
        batches.append(SampleRequest(prompt=[s.prompt for s in batch],
                                     prompt_len=sum(s.prompt_len for s in batch), expected_output_len=0,
                                     request_id=args.request_id_prefix + str(start // batch_size)))
    return batches
