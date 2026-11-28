"""Optional in-process measurements for the ROS grant subscriber and dedicated timer."""

import json
import sys
import threading
import time


def union_seconds(intervals, lo, hi):
    total = 0.0
    cursor = lo
    for a, b in sorted(intervals):
        a = max(a, cursor)
        b = min(b, hi)
        if b > a:
            total += b - a
            cursor = b
    return total


def phases(row, end):
    wire = row["deserialize_mono_s"]
    callback = row["callback_mono_s"]
    issue_ns = int(row["deadline_wall_ns"]) - 10_000_000_000
    transport = (row["deserialize_unix_ns"] - issue_ns) * 1e-9
    queue = callback - wire
    returned = row.get("callback_return_s")
    tick = row.get("first_tick_s")
    phase = (
        max(0.0, min(end, tick) - returned)
        if tick is not None and returned is not None and tick > returned
        else 0.0
    )
    waits = list(row["waits"])
    wait_s = union_seconds(waits, callback, end)
    # Callback and timer may overlap. Count an overlapping wait once.
    both = union_seconds(
        waits + ([(returned, min(end, tick))] if phase else []), callback, end
    )
    phase = both - wait_s
    return dict(
        ros_transport_s=transport,
        receiver_queue_s=queue,
        tick_phase_wall_s=phase,
        lock_wait_s=wait_s,
        handler_work_s=end - callback - both,
        native_to_first_s=transport + end - wire,
        receiver_to_first_s=end - callback,
    )


class MeasuredLock:
    def __init__(self, lock, clock, name):
        self.inner = lock
        self.clock = clock
        self.name = name
        self.owner = None
        self.depth = 0

    def acquire(self, *args, **kwargs):
        row = getattr(self.clock.active, "row", None)
        if row is None and not self.clock.snapshot_io:
            return self.inner.acquire(*args, **kwargs)
        current = threading.get_ident()
        owner = self.owner
        holder = []
        if row is not None and owner is not None and owner != current:
            frame = sys._current_frames().get(owner)
            while frame:
                holder.append(frame.f_code.co_name)
                frame = frame.f_back
        start = time.monotonic()
        result = self.inner.acquire(*args, **kwargs)
        end = time.monotonic()
        if self.clock.snapshot_io:
            if result:
                self.owner = current
                self.depth += 1
            if row is not None and (holder or end - start >= .001):
                row["actual_lock_acquisitions"].append(dict(
                    lock=self.name, holder=holder[:14], start=start, end=end, acquired=bool(result)))
        if row is not None:
            row["waits"].append((start, end))
        return result

    def release(self):
        if self.clock.snapshot_io:
            self.depth -= 1
            if not self.depth:
                self.owner = None
        return self.inner.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def attach(runtime, string_type, path):
    """Instrument this subscriber instance on its normal TCPROS deserialization path."""

    class TimestampedString(string_type):
        __slots__ = ("_grant_wire_wall_ns", "_grant_wire_mono")

        def deserialize(self, payload):
            self._grant_wire_mono = time.monotonic()
            self._grant_wire_wall_ns = time.time_ns()
            return super().deserialize(payload)

    clock = GrantPhaseClock(runtime, path)
    return TimestampedString, clock.receive


class GrantPhaseClock:
    def __init__(self, runtime, path):
        self.runtime = runtime
        self.path = path
        self.rows = {}
        self.active = threading.local()
        self.snapshot_io = getattr(runtime, "snapshot_io", None)
        self.original_process = runtime.process
        self.original_log = runtime.log
        runtime.lock = MeasuredLock(runtime.lock, self, "replacement")
        runtime.seed_gate.lock = MeasuredLock(runtime.seed_gate.lock, self, "seed_gate")
        runtime.process = self.tick
        runtime.log = self.log

    def receive(self, msg):
        entry = time.monotonic()
        fields = dict(word.split("=", 1) for word in msg.data.split() if "=" in word)
        rid = fields.get("request_id", "")
        if (
            fields.get("granted") != "1"
            or not rid.isdigit()
            or not fields.get("deadline_wall_ns", "").isdigit()
            or not hasattr(msg, "_grant_wire_mono")
        ):
            return self.runtime.receive(msg.data)
        row = self.rows.setdefault(
            int(rid),
            dict(
                deserialize_mono_s=msg._grant_wire_mono,
                deserialize_unix_ns=msg._grant_wire_wall_ns,
                callback_mono_s=entry,
                deadline_wall_ns=fields["deadline_wall_ns"],
                waits=[],
                actual_lock_acquisitions=[],
            ),
        )
        self.active.row = row
        try:
            return self.runtime.receive(msg.data)
        finally:
            row["callback_return_s"] = time.monotonic()
            self.active.row = None
            # The protocol only has one outstanding grant. Bound diagnostic state
            # if a stale grant is discarded without a first-processing event.
            if len(self.rows) > 16:
                self.rows.pop(min(self.rows), None)

    def tick(self):
        pending = self.runtime.pending
        row = self.rows.get(pending.get("request_id")) if pending else None
        if row is None:
            return self.original_process()
        now = time.monotonic()
        row.setdefault("first_tick_s", now)
        since = row.pop("contended_since", None)
        if since is not None:
            row["waits"].append((since, now))
        self.active.row = row
        try:
            return self.original_process()
        finally:
            self.active.row = None
            if getattr(self.runtime, "tick_skip_reason", "none") in (
                "replacement_lock",
                "obligation_lock",
                "publication_lock",
                "model_lock",
            ):
                row["contended_since"] = time.monotonic()

    def log(self, event, **fields):
        if event == "grant_first_processed":
            rid = fields["request_id"]
            row = self.rows.pop(rid, None)
            if row is not None:
                end = fields["grant_received_wall"] + fields["processing_delay_wall_s"]
                summary = dict(
                    event="grant_phase_intervals",
                    request_id=rid,
                    monotonic_s=end,
                    ros_s=self.runtime.now(),
                    first_mono_s=end,
                    **phases(row, end),
                )
                if self.snapshot_io:
                    summary['actual_lock_acquisitions'] = list(row['actual_lock_acquisitions'])
                    self.snapshot_io.after_unlock(self._write, summary)
                else:
                    self._write(summary)
        return self.original_log(event, **fields)

    def _write(self, summary):
        with self.path.open("a") as f:
            f.write(json.dumps(summary, separators=(",", ":")) + "\n")
