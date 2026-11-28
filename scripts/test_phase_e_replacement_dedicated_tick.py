#!/usr/bin/env python3
"""Dedicated replacement scheduling exercises the production callback and wall-lease runtime."""

import math
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import test_phase_e_candidate_replacement_runtime as runtime_fixtures
from test_phase_e_dependency_publish_chain import production_class
from candidate_replacement_runtime import GenerationOverride
from replacement_execution_runtime import ReplacementExecution


def loop_fixture():
    source = (
        Path(__file__).resolve().parents[1]
        / "src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py"
    )
    ros = SimpleNamespace(
        Time=SimpleNamespace(now=lambda: SimpleNamespace(to_sec=time.monotonic))
    )
    cls = production_class(
        source,
        {"_replacement_tick", "_process_new_active_set"},
        object,
        dict(time=time, rospy=ros, math=math, np=np),
    )
    node = cls()
    node._shutdown_requested = lambda: False
    node._replacement_tick_lock = threading.Lock()
    node._replacement_tick_counts_lock = threading.Lock()
    node.replacement_tick_skipped = 0
    node.rate = 50.0
    node._last_r1_cycle = None
    node._c49_ready = True
    node._coherent_bundle_enabled = False
    node._schedule_publish_lock = threading.RLock()
    node._obligation_lock = threading.RLock()
    node._lock = threading.Lock()
    node._raw_active_set = np.empty((0, 3))
    node._raw_active_set_serial = node._processed_active_set_serial = 1
    node._sweep_time_s = 0.1
    node._process_final_recovery = node._process_gcdf_recovery_event = lambda: None
    trace = []
    node._trace_observation = lambda stage, **data: trace.append((stage, data))
    return node, trace


class DedicatedTickTests(unittest.TestCase):
    def test_disabled_runs_inline_and_enabled_keeps_r1_cycling_during_300ms_solve(self):
        n, trace = loop_fixture()
        calls = []
        n._candidate_replacement = SimpleNamespace(
            process=lambda: calls.append(threading.get_ident())
        )
        n._replacement_dedicated_tick = False

        def ten_cycles():
            start = time.monotonic()
            for _ in range(10):
                n._process_new_active_set()
                time.sleep(0.014)
            return time.monotonic() - start

        baseline = ten_cycles()
        self.assertEqual(calls, [threading.get_ident()] * 10)
        self.assertFalse(trace)
        entered = threading.Event()

        def slow():
            entered.set()
            time.sleep(0.300)

        n._candidate_replacement.process = slow
        n._replacement_dedicated_tick = True
        worker = threading.Thread(target=n._replacement_tick, args=(None,), daemon=True)
        worker.start()
        self.assertTrue(entered.wait(1.0))
        n._replacement_tick(None)  # A second caller must not wait for the solve.
        elapsed = ten_cycles()
        self.assertLessEqual(elapsed, 1.2 * baseline)
        self.assertTrue(worker.is_alive())
        worker.join(2.0)
        ticks = [e for name, e in trace if name == "replacement_tick"]
        self.assertEqual(sorted(e["skip_reason"] for e in ticks), ["none", "tick_lock"])
        self.assertEqual(n.replacement_tick_skipped, 1)
        self.assertGreaterEqual(max(e["tick_wall_s"] for e in ticks), 0.300)
        self.assertEqual(sum(name == "r1_cycle_timing" for name, _ in trace), 9)

    def test_contended_node_lock_retries_the_same_grant_and_counts_skip(self):
        n, trace = loop_fixture()
        n._replacement_dedicated_tick = True
        log = []
        runtime = ReplacementExecution(
            n,
            time.monotonic,
            lambda _text: None,
            lambda name, **data: log.append((name, data)),
        )
        n._candidate_replacement = runtime
        runtime.pending = dict(
            request_id=1, offered_wall=time.monotonic(), operation="replace"
        )
        runtime.receive("request_id=1 granted=1")
        ready, release = threading.Event(), threading.Event()

        def other_callback():
            with n._obligation_lock:
                ready.set()
                release.wait(2.0)

        holder = threading.Thread(target=other_callback, daemon=True)
        holder.start()
        try:
            self.assertTrue(ready.wait(1.0))
            n._replacement_tick(None)
            self.assertEqual(n.replacement_tick_skipped, 1)
            self.assertEqual(trace[-1][1]["skip_reason"], "obligation_lock")
            self.assertIsNotNone(runtime.grant)
            self.assertFalse(any(k == "grant_first_processed" for k, _ in log))
            # The failed transaction also released the publication lock.
            self.assertTrue(n._schedule_publish_lock.acquire(False))
            n._schedule_publish_lock.release()
        finally:
            release.set()
            holder.join(1.0)
        # Stop at seed validation for this deliberately incomplete synthetic grant.
        runtime._finish_generation = lambda *args: None
        n._replacement_tick(None)
        self.assertEqual(trace[-1][1]["skip_reason"], "none")
        self.assertEqual(
            [e["request_id"] for k, e in log if k == "grant_first_processed"], [1]
        )

    def test_solved_candidate_survives_publication_contention_without_duplicate_inference(
        self,
    ):
        fixture = runtime_fixtures.RuntimeReplacementTests()
        n, old, event, sent, events, clock, _ = fixture.fixture()
        n._replacement_dedicated_tick = True
        n._obligation_lock = threading.RLock()
        runtime = ReplacementExecution(n, old.now, old.send, old.log)
        runtime.test_clock = clock
        runtime.offer(event)
        fixture.grant(
            runtime,
            deadline_wall_ns=time.time_ns() + 6_000_000_000,
            wait_budget_s=3,
            generation_budget_s=6,
            lease_timing="wall_v2",
        )
        locked, release = threading.Event(), threading.Event()
        calls = []

        def blocker():
            with n._schedule_publish_lock:
                locked.set()
                release.wait(2.0)

        def compute(*args):
            calls.append(1)
            holder.start()
            self.assertTrue(locked.wait(1.0))
            return dict(per_sensor_hybrid=dict(accepted=False, attempts=[]))

        holder = threading.Thread(target=blocker, daemon=True)
        n._generate_active_set_waypoint = compute
        try:
            runtime.process()
            self.assertEqual(runtime.tick_skip_reason, "publication_lock")
            self.assertIn("application", runtime.pending)
        finally:
            release.set()
            if holder.ident is not None:
                holder.join(1.0)
        runtime.process()
        self.assertEqual(calls, [1])
        self.assertIsNone(runtime.pending)
        self.assertEqual(sum(e["event"] == "no_geometric_candidate" for e in events), 1)
        self.assertEqual(sum(e["event"] == "grant_first_processed" for e in events), 1)

    def test_simultaneous_model_contexts_keep_each_threads_seed_and_options(self):
        class Model:
            _seed_override = GenerationOverride()
            _candidate_replacement_override = GenerationOverride()

        n = Model()
        n._replacement_model_context = threading.local()
        n._seed_override, n._candidate_replacement_override = "r1", None
        output = []

        def model():
            n._seed_override, n._candidate_replacement_override = (
                "replacement",
                {"excluded": [3]},
            )
            output.append((n._seed_override, n._candidate_replacement_override))

        thread = threading.Thread(target=model)
        thread.start()
        thread.join()
        self.assertEqual(
            (n._seed_override, n._candidate_replacement_override), ("r1", None)
        )
        self.assertEqual(output, [("replacement", {"excluded": [3]})])


if __name__ == "__main__":
    unittest.main()
