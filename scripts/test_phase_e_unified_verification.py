#!/usr/bin/env python3
"""Exercise monitor decisions at the actual VBC/commit callback and its path ledger."""

import copy
import hashlib
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from test_phase_e_candidate_admission import (
    AdmissionTests,
    JointState,
    String,
    rospy,
    load_fixture,
)
from unified_verification import UnifiedVerification, signature

SHA = "c" * 64


class UnifiedReceiverTests(AdmissionTests):
    def setUp(self):
        super().setUp()
        self.n._unified_verification = UnifiedVerification(SHA)
        measured = JointState(
            name=self.raw.joint_names, position=self.data["measured_q"]
        )
        measured.header.stamp = rospy.Time.now()
        self.n._joint_state_cb(measured)

    def native(self, check="pass", additions="", sha=SHA, clock=None, legacy=False):
        if clock is None:
            clock = rospy.Time.now().to_nsec() - 1000000
        aud = self.n._outstanding.header.stamp.to_nsec()
        message = f"trajectory_source=predicted trajectory_stamp_ns={aud} has_violation={int(legacy)}"
        if check:
            message += f" unified_check={check} unified_h_m=.005 unified_envelope_sha256={sha} map_stamp_ns={clock}"
        message += " " + additions
        self.n._global_summary_cb(String(data=message))
        return self.n.verification_event_pub.messages[-1].data

    def dispatch(self):
        self.start()
        self.advance(0.001)
        self.gcdf()
        self.advance(0.001)

    def test_unified_onset_veto_short_circuits_shell_and_prefix_retry(self):
        self.dispatch()
        with patch.object(self.n, "_retry_uncommitted_curve_locked", side_effect=AssertionError("prefix retry")), \
             patch.object(self.n, "_shell_commit_valid_locked", side_effect=AssertionError("shell refresh")):
            event = self.native(
                "monitor_infeasible",
                "blocker=unknown blocker_cell=21,19,14 blocker_point_m=.1,0,.7",
            )
        self.assertIn("safety_gate=monitor_infeasible", event)
        for key in (
            "start_q",
            "audited_start_q",
            "path_hint_q",
            "path_signature",
            "map_stamp_ns",
            "raw_candidate_stamp_ns",
            "audited_trajectory_stamp_ns",
        ):
            self.assertIn(" " + key + "=", event)
        self.assertIn("result=unsafe committed=0", event)
        self.assertEqual(self.n.committed_pub.messages, [])

    def test_missing_check_and_wrong_hash_cannot_sign(self):
        self.dispatch()
        event = self.native(None)
        self.assertIn("safety_gate=state_evidence", event)
        self.assertEqual(self.n.committed_pub.messages, [])

    def test_different_table_is_state_failure(self):
        self.dispatch()
        event = self.native(sha="d" * 64)
        self.assertIn("failure_kind=unified_envelope_hash_mismatch", event)
        self.assertIn("result=timeout committed=0", event)

    def test_r_margin_is_vbc_rejection_without_automatic_trimming(self):
        self.dispatch()
        with patch.object(
            self.n,
            "_retry_uncommitted_curve_locked",
            side_effect=AssertionError("trimmed r-veto"),
        ):
            e = self.native(
                "tracking_clearance",
                "blocker=unknown blocker_cell=21,19,14 blocker_point_m=.1,0,.7",
            )
        self.assertIn("safety_gate=vbc", e)
        self.assertIn("failure_kind=unified_tracking_clearance", e)
        self.assertEqual(self.n.committed_pub.messages, [])

    def test_stale_or_future_map_cannot_authorize_an_exact_path(self):
        for delta in (-100000001, 1):
            self.assertTrue(
                self.n._unified_verification.map_issue(
                    {"map_stamp_ns": 1000000000 + delta}, 1000000000
                )
            )
        self.dispatch()
        e = self.native(clock=rospy.Time.now().to_nsec() - 100000001)
        self.assertIn("safety_gate=state_evidence", e)
        self.assertIn("failure_kind=unified_map_stamp_stale", e)
        self.assertEqual(self.n.committed_pub.messages, [])

    def test_map_can_expire_between_native_check_and_commit(self):
        self.dispatch()
        check = self.n._unified_verification.check

        def checked(*args):
            result = check(*args)
            self.advance(0.102)
            return result

        with patch.object(self.n._unified_verification, "check", side_effect=checked):
            e = self.native()
        self.assertIn("safety_gate=state_evidence", e)
        self.assertIn("failure_kind=unified_map_stamp_stale", e)
        self.assertEqual(self.n.committed_pub.messages, [])

    def test_uncovered_speed_closes_as_monitor_infeasible(self):
        self.dispatch()
        e = self.native("unsupported_speed")
        self.assertIn("safety_gate=monitor_infeasible", e)
        self.assertIn("failure_kind=unified_unsupported_speed", e)

    def test_signed_exact_geometry_and_real_refused_execution_are_bound(self):
        self.dispatch()
        path = copy.deepcopy(self.n._outstanding)
        event = self.native()
        self.assertIn("result=safe committed=1", event)
        signed = self.n.committed_pub.messages[-1]
        self.assertEqual(signature(signed), signature(path))
        self.assertIn("path_signature=" + signature(path)[0], event)
        execution = signed.header.stamp.to_nsec()
        f = self.n._unified_verification.signed[execution]
        text = (
            f"measured_stamp_ns=113 start_q={f['start_q']} path_hint_q={f['path_hint_q']} "
            "blocker=unknown blocker_cell=22,18,19 blocker_point_m=.1,0,.7 map_stamp_ns=1000"
        )
        self.n._monitor_start_refused(
            String(data=f"execution_stamp_ns={execution + 1} " + text)
        )
        self.assertEqual(self.n._unified_verification.rejected, {})
        self.n._monitor_start_refused(
            String(data=f"execution_stamp_ns={execution} " + text)
        )
        self.assertTrue(self.n._unified_verification.rejected)

    # Baseline tests inherited from AdmissionTests exercise the unchanged default path, separately.
    # The unified subclass only runs its tests; a fixture with synthetic legacy summaries has no G2 evidence.
    @classmethod
    def own_suite(cls):
        return unittest.TestSuite(
            cls(name) for name in cls.__dict__ if name.startswith("test_")
        )


class LedgerTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CARE_BRAKE_START_ENVELOPE_FILE") and
                         os.environ.get("CARE_UNIFIED_COLLISION_URDF"), "requires the frozen physics calibration")
    def test_real_table_and_actual_robot_sha_validate(self):
        path=Path(os.environ["CARE_BRAKE_START_ENVELOPE_FILE"])
        policy=UnifiedVerification.load(path,os.environ["CARE_UNIFIED_COLLISION_URDF"])
        self.assertEqual(policy.table_sha,hashlib.sha256(path.read_bytes()).hexdigest())
        from unified_margin import UnifiedMargin
        with self.assertRaises(ValueError):
            UnifiedMargin.load(path,os.environ["CARE_UNIFIED_COLLISION_URDF"],["wrong_joint_order"]*7)

    def test_full_signature_duplicate_and_different_suffix_at_same_measured_start(self):
        _, raw = load_fixture()
        service = UnifiedVerification(SHA)
        initial = list(raw.points[0].positions)
        hint = list(raw.points[2].positions)
        d = service.prepare(raw, initial, hint, 10)
        d.update(
            blocker="unknown",
            blocker_cell="21,19,14",
            map_stamp_ns=100,
            blocker_point_m=".1,0,.7",
        )
        service.deny(d)
        native = dict(
            unified_check="pass",
            unified_h_m=".005",
            unified_envelope_sha256=SHA,
            trajectory_stamp_ns="1001",
            map_stamp_ns="100",
        )
        self.assertEqual(
            service.check(native, d.copy(), 1001, 1100), "monitor_infeasible"
        )
        native["map_stamp_ns"] = "101"
        self.assertEqual(
            service.check(
                dict(native, unified_check="state_evidence"), d.copy(), 1001, 1100
            ),
            "state_evidence",
        )
        self.assertEqual(
            service.check(
                dict(native, unified_check="pass", trajectory_stamp_ns="1000"),
                d.copy(),
                1001,
                1100,
            ),
            "state_evidence",
        )
        self.assertEqual(service.check(native, d.copy(), 1001, 1100), "pass")
        self.assertTrue(
            service.rejected
        )  # The independent GCDF/VBC/commit chain has not signed.
        different = copy.deepcopy(raw)
        different.points[-1].positions = list(different.points[-1].positions)
        different.points[-1].positions[3] += 0.003
        changed = service.prepare(different, initial, hint, 10)
        self.assertNotEqual(d["path_signature"], changed["path_signature"])
        self.assertEqual(
            service.check(dict(native, map_stamp_ns="100"), changed, 1001, 1100), "pass"
        )
        raw.header.stamp = rospy.Time(0, 998)
        raw.header.seq += 1
        self.assertEqual(
            service.prepare(raw, initial, hint, 10)["path_signature"],
            d["path_signature"],
        )
        near = service.prepare(raw, [x + 0.0009 for x in initial], hint, 10)
        self.assertEqual(
            service.check(dict(native, map_stamp_ns="100"), near, 1001, 1100),
            "monitor_infeasible",
        )
        service.committed(d, 999)
        self.assertFalse(service.rejected)

    def test_permutation_and_each_derivative_change_full_identity(self):
        _, raw = load_fixture()
        old = signature(raw)[0]
        for attr in ("positions", "velocities", "accelerations"):
            variant = copy.deepcopy(raw)
            p = variant.points[-1]
            value = list(getattr(p, attr)) or [0.0] * 7
            value[2] += 0.001
            setattr(p, attr, value)
            self.assertNotEqual(old, signature(variant)[0])
        changed = copy.deepcopy(raw)
        changed.points[-1].time_from_start += rospy.Duration(0, 1)
        self.assertNotEqual(old, signature(changed)[0])


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        [UnifiedReceiverTests.own_suite(), loader.loadTestsFromTestCase(LedgerTests)]
    )


if __name__ == "__main__":
    unittest.main()
