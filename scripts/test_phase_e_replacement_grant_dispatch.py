#!/usr/bin/env python3
"""Exercise the ROS grant callback and dedicated tick with real seed and lease gates."""

import os
import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import test_phase_e_candidate_replacement_runtime as fixtures
from replacement_execution_runtime import ReplacementExecution


class CountingRLock:
    def __init__(self):
        self.inner = threading.RLock()
        self.attempts = []

    def acquire(self, blocking=True):
        self.attempts.append(threading.get_ident())
        return self.inner.acquire(blocking=blocking)

    def release(self):
        self.inner.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


@contextmanager
def held_by_other(lock):
    held, release = threading.Event(), threading.Event()

    def hold():
        with lock:
            held.set()
            release.wait(3.0)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    if not held.wait(1.0):
        raise RuntimeError("test holder could not take lock")
    try:
        yield
    finally:
        release.set()
        thread.join(1.0)


class GrantDispatchTests(unittest.TestCase):
    def fixture(self, dedicated=True, dispatch=True, reserve=True):
        n, old, event, sent, events, clock, _ = (
            fixtures.RuntimeReplacementTests().fixture()
        )
        n._replacement_dedicated_tick = dedicated
        n._schedule_publish_lock = CountingRLock()
        if dedicated:
            n._obligation_lock = CountingRLock()
        with patch.dict(
            os.environ, {"CARE_REPLACEMENT_GRANT_DISPATCH": str(dispatch).lower()}
        ):
            r = ReplacementExecution(n, old.now, old.send, old.log)
        n._candidate_replacement = r
        if reserve:
            r.offer(event)
        self.calls = []

        def generate(*args):
            self.calls.append(1)
            return dict(
                q_zero=np.zeros(7),
                per_sensor_hybrid=dict(
                    accepted=True,
                    selected_sensor_id=7,
                    selected_sensor_frame="EE_sensor2_tof_link",
                    selected_rank=7,
                    selected_q_vis=[0.4] * 7,
                    attempts=[dict(sensor_id=7)],
                ),
            )

        n._generate_active_set_waypoint = generate
        self.geometry_calls = []
        self.geometry_accepts = True

        def geometry(points, q, sensor, minimum_conservative_g):
            self.geometry_calls.append(sensor)
            return dict(accepted=self.geometry_accepts)

        n._per_sensor_runtime = SimpleNamespace(_candidate_geometry=geometry)
        return n, r, sent, events, clock

    @staticmethod
    def grant(r, **overrides):
        data = dict(
            request_id=r.serial,
            granted=1,
            mode_epoch=3,
            query_stamp_ns=1_000_000_000,
            attempts=2,
            segments=3,
            deadline_ns=2_000_000_000,
            lease_timing="wall_v2",
            wait_budget_s=3,
            generation_budget_s=6,
            deadline_wall_ns=time.time_ns() + 6_000_000_000,
        )
        data.update(overrides)
        return " ".join(f"{k}={v}" for k, v in data.items())

    @staticmethod
    def ack(r, clock):
        r.seed_gate.observe_commit_ack(
            f"request_id={r.serial} mode_epoch=3 query_stamp_ns=1000000000 "
            "deadline_ns=2000000000 confirmed=1 last_execution_stamp_ns=0",
            clock.now,
        )

    @staticmethod
    def measurements(r, clock, active=False):
        for _ in range(6):
            clock.now += 0.025
            r.seed_gate.observe_measured(np.zeros(7), clock.now)
            r.node._trace_measured = (np.zeros(7), clock.now)
            r.seed_gate.observe_tracker(
                f"active={int(active)} execution_stamp_ns=0", clock.now
            )

    @staticmethod
    def events(rows, event):
        return [row for row in rows if row["event"] == event]

    def test_callback_processes_under_busy_publish_lock_and_waits_for_real_seed(self):
        n, r, sent, log, clock = self.fixture()
        grant = self.grant(r)
        with held_by_other(n._schedule_publish_lock):
            attempts = len(n._schedule_publish_lock.attempts)
            r.receive(grant)
            r.receive(grant)
            (state,) = self.events(log, "grant_first_processed")
            self.assertEqual(state["dispatch_stage"], "waiting_for_seed")
            self.assertEqual(state["seed_check"], "waiting_for_commit_confirmation")
            self.assertIsNone(r.grant)
            self.assertEqual(int(r.pending["generation_grant"]["request_id"]), r.serial)
            self.ack(r, clock)
            self.measurements(r, clock, active=True)
            for _ in range(4):
                r.process()
            self.assertEqual(len(n._schedule_publish_lock.attempts), attempts)
            self.assertFalse(self.events(log, "grant_first_publication_lock"))
            self.assertFalse(self.events(log, "grant_first_stable_seed"))
            self.assertFalse(self.calls)
            self.measurements(r, clock)
            r.process()
            self.assertEqual(r.tick_skip_reason, "publication_lock")
            (seed,) = self.events(log, "grant_first_stable_seed")
            self.assertEqual(seed["reason"], "stable_seed_ready")
            self.assertGreaterEqual(
                seed["window_end"] - seed["window_start"], 0.1 - 1e-9
            )
            self.assertFalse(self.events(log, "grant_first_publication_lock"))
        r.process()
        (commit,) = self.events(log, "grant_first_publication_lock")
        self.assertGreaterEqual(
            commit["processing_delay_wall_s"], seed["processing_delay_wall_s"]
        )
        self.assertGreaterEqual(
            seed["processing_delay_wall_s"], state["processing_delay_wall_s"]
        )
        self.assertEqual(self.calls, [1])
        self.assertEqual(self.geometry_calls, [7])
        self.assertEqual(len(self.events(log, "applied_requires_existing_gates")), 1)
        self.assertEqual(len(self.events(log, "grant_first_processed")), 1)
        self.assertEqual(len([m for m in sent if "action=finish" in m]), 1)

    def test_failed_application_geometry_still_rejects_after_fast_dispatch(self):
        n, r, sent, log, clock = self.fixture()
        self.geometry_accepts = False
        token = n._trace_published_target["observation_token"]
        r.receive(self.grant(r))
        self.ack(r, clock)
        self.measurements(r, clock)
        r.process()
        self.assertEqual(self.calls, [1])
        self.assertEqual(self.geometry_calls, [7])
        self.assertEqual(len(self.events(log, "application_geometry_changed")), 1)
        self.assertEqual(n._trace_published_target["observation_token"], token)

    def test_malformed_expired_or_already_replaced_grant_cannot_publish(self):
        for fields, changed, reason in (
            ({"deadline_wall_ns": time.time_ns() - 1}, False, "generation_expired"),
            ({"mode_epoch": 4}, False, "generation_error"),
            ({"query_stamp_ns": 22}, False, "generation_error"),
            ({"owner_promotion": 1}, False, "generation_error"),
            ({"wait_budget_s": 10}, False, "generation_error"),
            ({}, True, "context_changed"),
        ):
            with self.subTest(fields=fields, changed=changed):
                n, r, sent, log, _ = self.fixture()
                if changed:
                    n._trace_published_target = dict(
                        n._trace_published_target, observation_token="new"
                    )
                with held_by_other(n._schedule_publish_lock):
                    grant = self.grant(r, **fields)
                    r.receive(grant)
                    r.receive(grant)
                    r.process()
                self.assertFalse(self.calls)
                self.assertIsNone(r.pending)
                self.assertFalse(self.events(log, "grant_first_processed"))
                (rejection,) = self.events(log, "grant_dispatch_rejected")
                self.assertEqual(rejection["reason"], reason)
                self.assertEqual(len([m for m in sent if "action=finish" in m]), 1)

    def test_wait_timeout_and_changed_token_or_region_rechecked_at_execution(self):
        for change, expected in (
            ("wait", "generation_expired"),
            ("token", "context_changed"),
            ("region", "context_changed"),
            ("stack", "context_changed"),
        ):
            with self.subTest(change=change):
                n, r, sent, log, clock = self.fixture()
                r.receive(self.grant(r))
                self.ack(r, clock)
                self.measurements(r, clock)
                if change == "wait":
                    r.pending["grant_received_wall"] -= 3.1
                elif change == "token":
                    n._trace_published_target = dict(
                        n._trace_published_target, observation_token="new"
                    )
                elif change == "region":
                    n._obligations[1]["points"] = np.array([[2.0, 0.0, 0.6]])
                else:
                    n._repair_stack.append(3)
                r.process()
                self.assertFalse(self.calls)
                self.assertIsNone(r.pending)
                self.assertEqual(len(self.events(log, expected)), 1)
                self.assertEqual(len(self.events(log, "grant_first_processed")), 1)
                self.assertEqual(len([m for m in sent if "action=finish" in m]), 1)

    def test_transport_latency_includes_owner_contention_and_duplicate_delivery(self):
        n, r, sent, log, clock = self.fixture()
        text = self.grant(r)
        start = threading.Event()
        clock_now = r.now

        def callback_time():
            start.set()
            return clock_now()

        r.now = callback_time
        with r.lock:
            callback = threading.Thread(target=r.receive, args=(text,), daemon=True)
            callback.start()
            self.assertTrue(start.wait(1.0))
            time.sleep(0.035)
            self.assertTrue(callback.is_alive())
        callback.join(1.0)
        self.assertFalse(callback.is_alive())
        (state,) = self.events(log, "grant_first_processed")
        self.assertGreaterEqual(state["processing_delay_wall_s"], 0.025)
        threads = [
            threading.Thread(target=r.receive, args=(text,), daemon=True)
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(1.0)
        self.assertEqual(len(self.events(log, "grant_received")), 1)
        self.assertEqual(len(self.events(log, "grant_first_processed")), 1)
        self.assertFalse(self.calls)

    def test_owner_promotion_waits_for_actual_locked_approval_and_does_not_infer(self):
        for expired in (False, True):
            with self.subTest(expired=expired):
                n, r, sent, log, clock = self.fixture(reserve=False)
                n._repair_stack = [1]
                n._publish_schedule()
                other = next(ob for ob in n._obligations if int(ob["id"]) == 2)
                repeated = ",".join(str(float(v)) for v in other["points"][0])
                trigger = fixtures.RuntimeReplacementTests().final_trigger(
                    n, clock, repeated_points=repeated
                )
                r.offer_final_vbc(trigger)
                self.assertEqual(r.pending["operation"], "promote_owner")
                grant = self.grant(
                    r,
                    owner_promotion=1,
                    attempts=0,
                    deadline_ns=999999999 if expired else 2000000000,
                )
                with held_by_other(n._schedule_publish_lock):
                    r.receive(grant)
                    r.process()
                    self.assertFalse(self.events(log, "grant_first_processed"))
                r.process()
                self.assertIsNone(r.pending)
                self.assertFalse(self.calls)
                if expired:
                    (rejected,) = self.events(log, "grant_dispatch_rejected")
                    self.assertEqual(rejected["reason"], "owner_promotion_expired")
                    self.assertFalse(self.events(log, "grant_first_processed"))
                else:
                    (state,) = self.events(log, "grant_first_processed")
                    self.assertEqual(state["dispatch_stage"], "owner_validated")
                    self.assertEqual(n._repair_stack, [1, 2])

    def test_unanswered_foreign_denied_and_disabled_grants(self):
        for dedicated, enabled in ((True, False), (False, True)):
            n, r, sent, log, clock = self.fixture(dedicated=dedicated, dispatch=enabled)
            r.receive(self.grant(r))
            self.assertFalse(r.grant_dispatch)
            self.assertIsNotNone(r.grant)
            self.assertFalse(self.events(log, "grant_first_processed"))
        n, r, sent, log, clock = self.fixture()
        with held_by_other(n._schedule_publish_lock):
            r.receive(self.grant(r, request_id=1000))
            r.process()
            self.assertFalse(self.events(log, "grant_received"))
            self.assertIsNotNone(r.pending)
            r.receive(self.grant(r, granted=0))
            self.assertEqual(len(self.events(log, "reservation_denied")), 1)
            self.assertIsNone(r.pending)
        n, r, sent, log, clock = self.fixture()
        with held_by_other(n._schedule_publish_lock):
            r.pending["offered_wall"] -= 3.1
            r.process()
        self.assertEqual(len(self.events(log, "reservation_timeout")), 1)
        self.assertIsNone(r.pending)


if __name__ == "__main__":
    unittest.main()
