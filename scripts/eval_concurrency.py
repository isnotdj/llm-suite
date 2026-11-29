"""Stream completed API records to disk, then publish them in input order."""
import json
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Lock, local

# A third-party loader/scorer may call sys.exit(). At a work-item boundary this
# is a failed item, including exit(0). Operator interrupts still propagate.
WORK_ERRORS = (Exception, SystemExit)
_worker = local()


class _BatchStopped(InterruptedError):
    """Another worker already reported the reason this batch stopped."""


class Batch:
    def __init__(self):
        self._lock = Lock()
        self._closed = False

    def admit(self):
        """An attempt admitted here may finish even if another worker closes the batch."""
        with self._lock:
            return not self._closed

    def close(self):
        with self._lock:
            first = not self._closed
            self._closed = True
            return first


def check_cancelled():
    stop = getattr(_worker, 'stop', None)
    if stop is not None and not stop.admit():
        raise _BatchStopped('Evaluation interrupted')


def _call(function, item, ordinal, stop, skip_errors):
    _worker.stop = stop
    check_cancelled()
    try:
        record = function(item)
        return (json.dumps(dict(ordinal=ordinal, record=record), ensure_ascii=False) + '\n').encode()
    except WORK_ERRORS as exc:
        if not isinstance(exc, skip_errors) and not stop.close():
            raise _BatchStopped() from None
        raise


class JudgeError(ValueError):
    """A classified judge failure safe to include in public run artifacts."""

    def __init__(self, reason, status_code=None):
        self.reason = reason
        self.status_code = status_code
        super().__init__(f'{reason} (HTTP {status_code})' if status_code else reason)


class JudgeFailure(JudgeError):
    """Failure of one sample after any applicable retries."""


class JudgeConfigurationError(JudgeError):
    """The configured judge cannot serve this dataset."""


def failure_record(phase, ordinal, error):
    record = dict(phase=phase, ordinal=ordinal, error_type=type(error).__name__)
    if isinstance(error, JudgeError):
        record['reason'] = error.reason
        if error.status_code is not None:
            record['http_status'] = error.status_code
    return record


def _record_failure(path, phase, ordinal, error):
    error.add_note(f'{path}: {phase} ordinal={ordinal}')
    from run_journal import atomic_json
    atomic_json(path.with_suffix('.failure.json'), failure_record(phase, ordinal, error))


class IncompleteJudgments(ValueError):
    """All available samples were attempted, but the batch is incomplete."""


class SkippedRecords(IncompleteJudgments):
    """Every input was visited, with one or more skipped records."""

    def __init__(self, message, offsets):
        super().__init__(message)
        self.offsets = offsets


def ordered_records(stream, offsets):
    for ordinal in sorted(offsets):
        stream.seek(offsets[ordinal])
        entry = json.loads(stream.readline())
        if entry['ordinal'] != ordinal:
            raise ValueError(f'Invalid record order for {stream.name}')
        yield ordinal, entry['record']


def write_records(path, function, items, concurrency, expected, *, skip_errors=(),
                  progress_label=None, progress_stream=None):
    from tqdm import tqdm
    from run_inputs import ProgressStream

    partial = path.with_suffix('.partial.jsonl')
    temporary = path.with_suffix('.ordered.tmp')
    offsets = {}
    stop = Batch()
    pool = ThreadPoolExecutor(max_workers=concurrency)
    pending = {}
    count = 0
    source = iter(items)
    exhausted = False
    failure = None
    failed_requests = 0
    interrupted = False
    try:
        with partial.open('xb+') as output, tqdm(
            total=expected, desc=progress_label, unit='sample', file=ProgressStream(progress_stream or sys.stderr),
            disable=progress_label is None, mininterval=0.5, miniters=1,
        ) as progress:
            while True:
                while not exhausted and failure is None and stop.admit() and len(pending) < concurrency:
                    try:
                        item = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    except WORK_ERRORS as exc:
                        exhausted = True
                        if stop.close():
                            failure = exc
                            _record_failure(path, 'input', count, exc)
                        break
                    pending[pool.submit(_call, function, item, count, stop, skip_errors)] = count
                    count += 1
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    ordinal = pending.pop(future)
                    try:
                        line = future.result()
                    except _BatchStopped:
                        # The originating worker still supplies the fatal error and ordinal.
                        continue
                    except skip_errors as exc:
                        if failed_requests == 0 and failure is None:
                            _record_failure(path, 'request', ordinal, exc)
                        with path.with_suffix('.failures.jsonl').open('a') as errors:
                            errors.write(json.dumps(failure_record('request', ordinal, exc)) + '\n')
                        failed_requests += 1
                    except WORK_ERRORS as exc:
                        if failure is None:
                            failure = exc
                            _record_failure(path, 'request', ordinal, exc)
                        failed_requests += 1
                    else:
                        offsets[ordinal] = output.tell()
                        output.write(line)
                        output.flush()
                    if failed_requests:
                        progress.set_postfix(failed=failed_requests, refresh=False)
                    progress.update()
            if failure is not None:
                # An input/transport OSError is local to this dataset. OSErrors
                # from artifact writes are handled at the enclosing work boundary.
                if isinstance(failure, OSError):
                    raise RuntimeError('Dataset input or request failed') from failure
                raise failure
            if len(offsets) + failed_requests != expected or count != expected:
                raise ValueError(f'Incomplete record coverage for {path}')
            if failed_requests:
                raise SkippedRecords(f'{path}: {failed_requests} of {expected} samples failed', offsets)
            with temporary.open('xb') as ordered:
                for _, record in ordered_records(output, offsets):
                    ordered.write((json.dumps(record, ensure_ascii=False) + '\n').encode())
            temporary.replace(path)
        partial.unlink()
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        stop.close()
        pool.shutdown(wait=not interrupted, cancel_futures=True)
        try:
            temporary.unlink(missing_ok=True)
        except OSError as exc:
            if not interrupted:
                raise
            print(f'Could not clean up {temporary}: {exc}', file=sys.stderr, flush=True)


def records(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def scoring_records(path, *args, **kwargs):
    """Return successful (input ordinal, record) pairs after an exhaustive batch."""
    try:
        write_records(path, *args, **kwargs)
    except SkippedRecords as skipped:
        if not kwargs.get('skip_errors'):
            raise
        offsets = skipped.offsets
    else:
        yield from enumerate(records(path))
        return
    with path.with_suffix('.partial.jsonl').open('rb') as stream:
        yield from ordered_records(stream, offsets)
