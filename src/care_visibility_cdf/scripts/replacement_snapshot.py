"""Keep transport and trace I/O outside the recursive replacement owner lock."""

import threading
from contextlib import contextmanager


class SnapshotOwnerLock:
    def __init__(self):
        self.inner = threading.RLock()
        self.local = threading.local()

    def _enter_batch(self):
        self.local.depth = getattr(self.local, "depth", 0) + 1
        if self.local.depth == 1:
            self.local.commands = []
            self.local.events = []

    def _exit_batch(self):
        self.local.depth -= 1
        if self.local.depth:
            return
        events = self.local.commands + self.local.events
        del self.local.commands
        del self.local.events
        # Publish the reserve/finish at the first unlocked opportunity. Slow
        # disk/ROS diagnostics must not delay another callback's authorization.
        for action, args, fields in events:
            action(*args, **fields)

    def after_unlock(self, action, *args, **fields):
        if getattr(self.local, "depth", 0):
            self.local.events.append((action, args, fields))
        else:
            action(*args, **fields)

    def send_after_unlock(self, send, text):
        if getattr(self.local, "depth", 0):
            self.local.commands.append((send, (text,), {}))
        else:
            send(text)

    @contextmanager
    def batch(self):
        self._enter_batch()
        try:
            yield
        finally:
            self._exit_batch()

    def acquire(self, *args, **kwargs):
        if not self.inner.acquire(*args, **kwargs):
            return False
        self._enter_batch()
        return True

    def release(self):
        self.inner.release()
        self._exit_batch()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
