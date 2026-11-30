"""A 100 ms simulation-time planning demand deadline, independent of safety verdicts."""

from collections import OrderedDict
import math

NS = 1_000_000_000
WATCH_NS = 100_000_000
FRESH_NS = 50_000_000


def tokens(data):
    return dict(pair.split("=", 1) for pair in data.split() if "=" in pair)


class RequestDeadline:
    """Count an uninterrupted absence once, and retry through the existing admission path."""

    def __init__(self):
        self.begin = None
        self.failed = False
        self.uncertain_sent = False
        self.confirmed_since = None
        self.last_ns = None
        self.goal = None
        self.violations = 0
        self.early_requests = 0
        self.evidence_gaps = 0
        self.unconfirmed_deadlines = 0
        self.clock_epoch = 0

    def sample(self, t, goal, eligible, processing, preempt=True):
        if self.last_ns is not None and t < self.last_ns:
            self.begin = None
            self.clock_epoch += 1
        self.last_ns = t
        if (
            eligible is not True
            or goal != self.goal
            or processing is True
            or (processing is None and not preempt)
        ):
            self.begin = None
        self.goal = goal
        if (
            eligible is not True
            or processing is True
            or (processing is None and not preempt)
        ):
            if eligible is None or processing is None:
                self.evidence_gaps += 1
            return None
        if self.begin is None:
            self.begin = t
            self.failed = False
            self.uncertain_sent = False
            self.confirmed_since = t if processing is False else None
            if preempt:
                self.early_requests += 1
                return (
                    "requested_before_deadline"
                    if processing is False
                    else "unconfirmed_processing_requested"
                )
        if processing is None:
            self.evidence_gaps += 1
            self.confirmed_since = None
        elif self.confirmed_since is None:
            self.confirmed_since = t
        if (
            self.confirmed_since is not None
            and t - self.confirmed_since >= WATCH_NS
            and not self.failed
        ):
            self.violations += 1
            self.failed = True
            return "violated_and_requested"
        if (
            t - self.begin >= WATCH_NS
            and not self.failed
            and not self.uncertain_sent
            and (self.confirmed_since is None or self.confirmed_since > self.begin)
        ):
            self.unconfirmed_deadlines += 1
            self.uncertain_sent = True
            return "unconfirmed_deadline_and_requested"
        return None


class Successors:
    def __init__(self):
        self.commits = OrderedDict()
        self.verdicts = OrderedDict()
        self.refused = set()
        self.last_consumed = 0
        self.candidates = {}
        self.terminal = set()
        self.leases = {}

    def transfer(self, now, action, session, sequence, raw_ns, remaining, deadline_ns=None):
        key = (str(session), str(sequence), str(raw_ns))
        if not session or sequence <= 0 or raw_ns <= 0:
            return
        if action == "cancel":
            self.candidates.pop(key, None)
            self.leases.pop(key, None)
            self.terminal.add(key)
        elif (
            action in ("offer", "deliver")
            and key not in self.terminal
            and math.isfinite(remaining)
            and remaining > 0
        ):
            # Only the historical relative protocol needs this local upper bound.
            # The sim protocol carries an immutable source deadline on every retry.
            end = now + int(remaining * NS) if deadline_ns is None else deadline_ns
            self.leases[key] = min(self.leases.get(key, end), end)

    def reviewing(self, now):
        unbound = False
        active = False
        for key in tuple(self.candidates):
            until = self.leases.get(key)
            cap = self.candidates[key]
            if until is not None and cap is not None:
                until = min(until, cap)
            if until is None:
                unbound = True
            elif now < until:
                active = True
            else:
                self.candidates.pop(key, None)
                self.leases.pop(key, None)
                self.terminal.add(key)
        return True if active else None if unbound else False

    def trajectory(self, owner, t, motion_s):
        if owner > 0 and math.isfinite(motion_s) and motion_s >= 0:
            self.commits[owner] = (t, motion_s)
            while len(self.commits) > 256:
                self.commits.popitem(last=False)

    def verdict(self, t, row):
        try:
            owner = int(row["execution_stamp_ns"])
            p = float(row["task_execution_prefix_s"])
        except (KeyError, ValueError):
            return
        if (
            owner > 0
            and row.get("committed") == "1"
            and row.get("result") == "safe"
            and math.isfinite(p)
            and p >= 0
        ):
            self.verdicts[owner] = (t, p)
            while len(self.verdicts) > 256:
                self.verdicts.popitem(last=False)

    def admission(self, row):
        key = tuple(
            row.get(k) for k in ("session", "sequence", "raw_candidate_stamp_ns")
        )
        if not all(key):
            return
        stage = row.get("admission_stage")
        if stage in ("terminal", "cancelled", "retired", "rejected", "expired"):
            self.candidates.pop(key, None)
            self.leases.pop(key, None)
            self.terminal.add(key)
        elif (
            stage in ("offered", "received", "gcdf", "vbc") and key not in self.terminal
        ):
            cap = self.candidates.get(key)
            if row.get('lease_deadline_ros_ns', '').isdigit():
                received_cap = int(row['lease_deadline_ros_ns'])
                cap = received_cap if cap is None else min(cap, received_cap)
            self.candidates[key] = cap

    def tracker(self, row):
        owner = int(row.get("execution_stamp_ns", "0"))
        self.last_consumed = max(self.last_consumed, owner)
        if owner and (
            row.get("execution_aborted") == "1"
            or row.get("execution_state") in ("STOPPING", "STOPPED_HOLD")
        ):
            self.refused.add(owner)

    def after_brake(self, now, tracker):
        owner = int(tracker.get("execution_stamp_ns", "0"))
        phase = float(tracker.get("phase_s", "0"))
        active = (
            owner > 0
            and tracker.get("execution_state") == "EXECUTING"
            and tracker.get("source") == "active_trajectory"
            and tracker.get("execution_aborted") != "1"
        )
        if active and owner not in self.verdicts:
            return None
        brake = (
            now + int(max(0.0, self.verdicts[owner][1] - phase) * NS) if active else now
        )
        for candidate, (pub, moving_until) in reversed(self.commits.items()):
            if (
                candidate <= self.last_consumed
                or candidate in self.refused
                or candidate not in self.verdicts
            ):
                continue
            emitted, prefix = self.verdicts[candidate]
            # Until a tracker acceptance, publication is a conservative (earliest)
            # possible start. Certified stationary tails never stand in for forward motion.
            end = max(pub, emitted) + int(min(prefix, moving_until) * NS)
            if end > brake:
                return True
        return False


def actuator_ready(now, stamp, mode, clock_fault=False):
    if now < stamp or now - stamp > FRESH_NS:
        return None
    return mode == 1 and not clock_fault


def qualify(ready, after_brake, outside):
    if False in (ready, outside) or after_brake is True:
        return False
    if None in (ready, after_brake, outside):
        return None
    return True
