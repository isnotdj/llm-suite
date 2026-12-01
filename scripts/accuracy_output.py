"""Filter known config values at the process output boundary, before forwarding."""
from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
import json
import os
import re
import sys
import socket
import signal
from threading import Thread

from model_http import REDACTED_VALUE
from run_inputs import deferred_console, send_console


def secret_spellings(secrets):
    """Representations used by Python logging and JSON diagnostics."""
    forms = set()
    for value in secrets:
        if isinstance(value, str) and value:
            forms.update((value, repr(value)[1:-1], json.dumps(value)[1:-1],
                          json.dumps(value, ensure_ascii=False)[1:-1]))
    return sorted(forms, key=len, reverse=True)


def _forward(source, destination, values):
    # Keep only a suffix that could be the beginning of a split secret.
    # Progress bars and writes without newlines otherwise pass immediately.
    pattern = re.compile(b'|'.join(re.escape(value) for value in values))
    pending = b''
    connected = True
    with os.fdopen(source, 'rb', buffering=0) as reader, os.fdopen(destination, 'wb', buffering=0) as writer:
        while True:
            chunk = reader.read(65536)
            data = pending + chunk
            end = len(data)
            if chunk:
                for value in values:
                    pos = data.find(value[:1], max(0, len(data) - len(value) + 1), end)
                    while pos >= 0:
                        if value.startswith(data[pos:]):
                            end = pos
                            break
                        pos = data.find(value[:1], pos + 1, end)
            # A complete match starting before the retained suffix takes
            # precedence over an overlapping partial match.
            output = bytearray()
            start = 0
            for match in pattern.finditer(data):
                if match.start() >= end:
                    break
                output.extend(data[start:match.start()])
                output.extend(REDACTED_VALUE.encode())
                start = match.end()
            end = max(start, end)
            output.extend(data[start:end])
            if connected:
                try:
                    remaining = memoryview(output)
                    while remaining:
                        remaining = remaining[writer.write(remaining):]
                except OSError:
                    connected = False
            pending = data[end:]
            if not chunk:
                return


class SuiteInterrupted(KeyboardInterrupt):
    """The suite received SIGTERM."""


def interrupt_code(exc):
    return 143 if isinstance(exc, SuiteInterrupted) else 130


@contextmanager
def accuracy_output(*, exit_on_interrupt, handle_term=False):
    output = AccuracyOutput(exit_on_interrupt=exit_on_interrupt)

    def interrupt(signum, frame):
        if exit_on_interrupt:
            if deferred_console.get() is not None:
                return
            # Switch policy before raising: tqdm and journal cleanup can both
            # write while the exception is unwinding.
            deferred_console.set(output.final_messages)
        if signum == signal.SIGTERM:
            raise SuiteInterrupted('SIGTERM')
        raise KeyboardInterrupt

    with ExitStack() as scope:
        if exit_on_interrupt:
            token = deferred_console.set(None)
            scope.callback(deferred_console.reset, token)
            if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:
                previous = signal.signal(signal.SIGINT, interrupt)
                scope.callback(signal.signal, signal.SIGINT, previous)
        if exit_on_interrupt or handle_term:
            previous = signal.signal(signal.SIGTERM, interrupt)
            scope.callback(signal.signal, signal.SIGTERM, previous)
        yield scope.enter_context(output)


class AccuracyOutput(ExitStack):
    """Own the CLI output descriptors through journal finalization and exit."""

    def __init__(self, *, exit_on_interrupt=False):
        super().__init__()
        self.exit_on_interrupt = exit_on_interrupt
        self.final_messages = deque(maxlen=64)
        self.restore = self.enter_context(ExitStack())
        self.drain = self.enter_context(ExitStack())

    def protect(self, secrets):
        values = [s.encode('utf-8', 'surrogatepass') for s in secret_spellings(secrets)]
        if not values:
            return
        for fd, stream in ((1, sys.stdout), (2, sys.stderr)):
            stream.flush()
            original = os.dup(fd)
            self.restore.callback(os.close, original)
            reader, writer = socket.socketpair()
            self.restore.callback(writer.close)
            thread = Thread(target=_forward, args=(reader.detach(), os.dup(original), values), daemon=True)
            thread.start()
            self.drain.callback(thread.join)
            # Shutdown also covers duplicate descriptors inherited by helpers.
            self.drain.callback(writer.shutdown, socket.SHUT_WR)
            os.dup2(writer.fileno(), fd)
            self.restore.callback(os.dup2, original, fd)
            self.drain.callback(stream.flush)

    def __exit__(self, exc_type, exc, traceback):
        if not self.exit_on_interrupt:
            return super().__exit__(exc_type, exc, traceback)

        code = interrupt_code(exc) if isinstance(exc, KeyboardInterrupt) else None
        finished = Future()
        # A single worker owns cleanup. Signals go to the main thread and
        # cannot unwind one stream's callbacks while the other still blocks.
        normal_exit = super().__exit__

        def cleanup():
            try:
                if isinstance(exc, KeyboardInterrupt):
                    # In-flight request threads may still write until process exit.
                    try:
                        for stream, text in self.final_messages:
                            send_console(stream, text)
                    finally:
                        self.drain.close()
                else:
                    normal_exit(exc_type, exc, traceback)
            except BaseException as error:
                finished.set_exception(error)
            else:
                finished.set_result(None)

        try:
            Thread(target=cleanup, name='accuracy-output-cleanup', daemon=True).start()
            if code is None:
                return finished.result()
        except KeyboardInterrupt as signal_error:
            if code is None:
                code = interrupt_code(signal_error)
        # Both an interrupted evaluation and a signal received during normal
        # cleanup share one deadline. Never join a blocked log consumer on exit.
        try:
            finished.result(timeout=1.0)
        finally:
            os._exit(code)
