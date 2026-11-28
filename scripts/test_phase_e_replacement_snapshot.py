#!/usr/bin/env python3
"""Exercise the production grant, snapshot and application paths under contention."""

import os
import threading
import unittest
from unittest.mock import patch

import test_phase_e_candidate_replacement_runtime as base
import test_phase_e_replacement_grant_dispatch as dispatch
from replacement_execution_runtime import ReplacementExecution


FLAG = "CARE_REPLACEMENT_SNAPSHOT_COMPUTE"


class SnapshotTests(unittest.TestCase):
    def fixture(self):
        self.dispatch = dispatch.GrantDispatchTests()
        with patch.dict(os.environ, {FLAG: "true"}):
            n, r, sent, logs, clock = self.dispatch.fixture()
        r.receive(self.dispatch.grant(r))
        self.dispatch.ack(r, clock)
        self.dispatch.measurements(r, clock)
        return n, r, sent, logs

    def test_reservation_log_does_not_block_a_real_grant(self):
        node, old, event, sent, logs, _, _ = base.RuntimeReplacementTests().fixture()
        node._replacement_dedicated_tick = True
        node._obligation_lock = threading.RLock()
        writing, release = threading.Event(), threading.Event()

        def log(event, **fields):
            if event == "requested":
                writing.set()
                release.wait(2)
            old.log(event, **fields)

        with patch.dict(
            os.environ, {FLAG: "true", "CARE_REPLACEMENT_GRANT_DISPATCH": "true"}
        ):
            r = ReplacementExecution(node, old.now, old.send, log)
        node._candidate_replacement = r
        offer = threading.Thread(target=r.offer, args=(event,))
        offer.start()
        try:
            self.assertTrue(writing.wait(1))
            self.assertEqual(len(sent), 1)
            callback = threading.Thread(
                target=r.receive, args=(dispatch.GrantDispatchTests.grant(r),)
            )
            callback.start()
            callback.join(0.5)
            self.assertFalse(callback.is_alive())
            (processed,) = [x for x in logs if x["event"] == "grant_first_processed"]
            self.assertEqual(processed["seed_check"], "waiting_for_commit_confirmation")
            self.assertFalse(processed["seed_ready"])
        finally:
            release.set()
            offer.join(1)

    def test_schedule_changed_and_restored_during_inference_discards_solution(self):
        n, r, sent, logs = self.fixture()
        compute, release = threading.Event(), threading.Event()
        generate = n._generate_active_set_waypoint

        def model(*args):
            compute.set()
            release.wait(2)
            return generate(*args)

        n._generate_active_set_waypoint = model
        thread = threading.Thread(target=r.process)
        thread.start()
        try:
            self.assertTrue(compute.wait(1))
            original = n._trace_published_target["observation_token"]
            with n._schedule_publish_lock, n._obligation_lock:
                ob = n._obligations[0]
                old_q = ob["q_vis"].copy()
                ob["q_vis"] = old_q + 0.11
                n._traced_waypoint(ob, ob["q_vis"])
                ob["q_vis"] = old_q
                n._publish_schedule()
            self.assertEqual(n._trace_published_target["observation_token"], original)
            self.assertGreater(r.target_revision, r.pending["target_revision"])
        finally:
            release.set()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertTrue(
            any("generation_result=context_changed" in message for message in sent)
        )
        self.assertFalse(self.dispatch.geometry_calls)

    def test_geometry_runs_outside_owner_and_stale_worker_preserves_new_reservation(
        self,
    ):
        n, r, sent, logs = self.fixture()
        started, release = threading.Event(), threading.Event()
        geometry = n._per_sensor_runtime._candidate_geometry

        def live_geometry(*args, **kwargs):
            started.set()
            release.wait(2)
            return geometry(*args, **kwargs)

        n._per_sensor_runtime._candidate_geometry = live_geometry
        thread = threading.Thread(target=r.process)
        thread.start()
        try:
            self.assertTrue(started.wait(1))
            self.assertTrue(r.lock.acquire(blocking=False))
            try:
                newer = dict(r.pending, request_id=r.serial + 1)
                r.pending = newer
            finally:
                r.lock.release()
        finally:
            release.set()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertIs(r.pending, newer)
        self.assertEqual(sum("action=finish" in message for message in sent), 0)
        self.assertTrue(
            any(row["event"] == "snapshot_result_discarded" for row in logs)
        )

    def test_live_geometry_can_reject_at_application(self):
        n, r, sent, logs = self.fixture()
        self.dispatch.geometry_accepts = False
        old = n._trace_published_target["observation_token"]
        r.process()
        self.assertEqual(self.dispatch.geometry_calls, [7])
        self.assertEqual(n._trace_published_target["observation_token"], old)
        self.assertEqual(
            sum("generation_result=application_geometry_changed" in m for m in sent), 1
        )

    def test_latest_live_goal_passes_existing_gates_once(self):
        n, r, sent, logs = self.fixture()
        r.process()
        r.process()
        self.assertEqual(self.dispatch.geometry_calls, [7])
        self.assertEqual(
            sum("generation_result=applied_requires_existing_gates" in m for m in sent),
            1,
        )
        self.assertIsNone(r.pending)


if __name__ == "__main__":
    unittest.main()
