#!/usr/bin/env python3
"""Dedicated scheduling for the ROS-time/2.5s legacy reservation."""

import threading
import unittest
from contextlib import contextmanager

import numpy as np

import test_phase_e_candidate_replacement_runtime as fixtures
from candidate_replacement_runtime import CandidateReplacement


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
        raise RuntimeError("holder missed the lock")
    try:
        yield
    finally:
        release.set()
        thread.join(1.0)


class LegacyDedicatedTests(unittest.TestCase):
    def fixture(self):
        fixtures_case = fixtures.RuntimeReplacementTests()
        n, old, event, sent, rows, clock, _ = fixtures_case.fixture()
        n._replacement_dedicated_tick = True
        n._obligation_lock = threading.RLock()
        r = CandidateReplacement(n, old.now, old.send, old.log)
        r.test_clock = clock
        n._candidate_replacement = r
        r.offer(event)
        fixtures_case.grant(r)
        model_entered, finish_model = threading.Event(), threading.Event()
        calls = []

        def generate(*args):
            calls.append(1)
            model_entered.set()
            if not finish_model.wait(2.0):
                raise RuntimeError("fixture hung")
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
        return n, r, clock, sent, rows, model_entered, finish_model, calls

    def test_model_releases_all_scheduling_locks_while_native_grant_stays_single_use(
        self,
    ):
        n, r, clock, sent, rows, entered, finish, calls = self.fixture()
        worker = threading.Thread(target=r.process, daemon=True)
        worker.start()
        try:
            self.assertTrue(entered.wait(1.0))
            for lock in (n._schedule_publish_lock, n._obligation_lock, r.lock):
                self.assertTrue(lock.acquire(blocking=False))
                lock.release()
            self.assertFalse(n._progressive_shared_lock.acquire(blocking=False))
            n._publish_schedule()
            r.process()
            self.assertEqual(calls, [1])
            self.assertEqual(len(sent), 1)
        finally:
            finish.set()
            worker.join(2.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(rows[-1]["event"], "applied_requires_existing_gates")
        self.assertEqual(len(sent), 2)

    def test_lock_contention_retains_one_solve_and_rechecks_legacy_application_contract(
        self,
    ):
        for change, reason in (
            ("none", "applied_requires_existing_gates"),
            ("token", "context_changed"),
            ("region", "context_changed"),
            ("motion", "measured_state_changed"),
            ("old_sample", "measured_state_changed"),
            ("ros", "generation_expired"),
            ("wall", "generation_expired"),
        ):
            with self.subTest(change=change):
                n, r, clock, sent, rows, entered, finish, calls = self.fixture()
                worker = threading.Thread(target=r.process, daemon=True)
                worker.start()
                try:
                    self.assertTrue(entered.wait(1.0))
                    with n._schedule_publish_lock:
                        finish.set()
                        worker.join(2.0)
                        self.assertFalse(worker.is_alive())
                        self.assertEqual(r.tick_skip_reason, "publication_lock")
                        self.assertIn("legacy_application", r.pending)
                        self.assertEqual(len(sent), 1)
                        if change == "token":
                            n._trace_published_target = dict(
                                n._trace_published_target, observation_token="new"
                            )
                        elif change == "region":
                            n._obligations[1]["points"] = np.array([[2.0, 0.0, 0.6]])
                        elif change == "motion":
                            n._trace_measured = (np.full(7, 0.01001), clock.now)
                        elif change == "old_sample":
                            n._trace_measured = (np.zeros(7), clock.now - 0.201)
                        elif change == "ros":
                            clock.now = 2.0
                        elif change == "wall":
                            r.pending["offered_wall"] -= 2.501
                finally:
                    finish.set()
                    worker.join(2.0)
                r.process()
                self.assertEqual(rows[-1]["event"], reason, rows[-1])
                self.assertEqual(calls, [1])
                self.assertIsNone(r.pending)
                self.assertEqual(len(sent), 2)
                if change != "none":
                    self.assertIn("new_token=none", sent[-1])

    def test_model_busy_tick_retries_the_same_seed_gate_and_budget(self):
        n, r, clock, sent, rows, entered, finish, calls = self.fixture()
        finish.set()
        with held_by_other(n._progressive_shared_lock):
            r.process()
            self.assertEqual(r.tick_skip_reason, "model_lock")
            self.assertFalse(calls)
            self.assertEqual(len(sent), 1)
            self.assertEqual(int(r.pending["generation_grant"]["request_id"]), 1)
        r.process()
        self.assertEqual(calls, [1])
        self.assertEqual(rows[-1]["event"], "applied_requires_existing_gates")
        self.assertEqual(len(sent), 2)


if __name__ == "__main__":
    unittest.main()
