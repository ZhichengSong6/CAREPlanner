#!/usr/bin/env python3
"""Exercise the normal offer, exact audits, token, cancellation and publication entry points."""

import json
import unittest
from unittest.mock import patch

import rospy
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import test_phase_e_selected_prefix as selected


def raw_fixture():
    names = [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "wrist_joint1",
        "wrist_joint2",
        "wrist_joint3",
    ]
    jt = JointTrajectory(joint_names=names)
    jt.header.stamp = rospy.Time.from_sec(8.45)
    jt.header.frame_id = "base_link"
    for i in range(13):
        jt.points.append(
            JointTrajectoryPoint(
                positions=[0.0005 * i] * 7,
                velocities=[0.01] * 7,
                accelerations=[0.0] * 7,
                time_from_start=rospy.Duration.from_sec(i * 0.05),
            )
        )
    return {"measured_q": list(jt.points[0].positions)}, jt


class BoundAdmission(unittest.TestCase):
    advance = selected.PrefixTests.advance
    transfer = selected.PrefixTests.transfer
    ack = selected.PrefixTests.ack
    pump = selected.PrefixTests.pump
    gcdf = selected.PrefixTests.gcdf
    vbc = selected.PrefixTests.vbc
    start = selected.PrefixTests.start

    def setUp(self):
        with patch.object(selected.base, "load_fixture", side_effect=raw_fixture):
            selected.PrefixTests.setUp(self)
        self.n._chain_admission_enabled = True
        self.token = "care_obs_v1_3_abcd1234"
        self.binding = dict(
            request_id=5,
            mode_epoch=3,
            query_stamp_ns=8_000_000_000,
            observation_token=self.token,
            obligation_id=3,
            cell=[17, 20, 11],
            step=1,
        )
        self.grant()
        self.advance(0.1)
        self.raw.header.stamp = rospy.Time.from_sec(self.now)
        self.binding["raw_stamp_ns"] = self.raw.header.stamp.to_nsec()

    def grant(self, token=None):
        self.n._replacement_grant_cb(
            String(
                data="request_id=5 granted=1 mode_epoch=3 query_stamp_ns=8000000000 "
                "deadline_ns=18000000000 owner_promotion=0 obligation_id=3 observation_token="
                + (token or self.token)
            )
        )

    def offer(self, overrides=None):
        m = dict(self.binding, **(overrides or {}))
        self.start(json.dumps(dict(self.contract, observation_chain=m)))

    def stop(self, token):
        self.n._replacement_grant_cb(
            String(
                data="action=chain_event state=stopped reason=token_invalid "
                "request_id=5 mode_epoch=3 query_stamp_ns=8000000000 obligation_id=3 cell=17,20,11 observation_token="
                + token
            )
        )

    def test_exact_step_enters_both_audits_and_publishes_only_after_safe_result(self):
        self.offer()
        self.assertEqual(len(self.n.final_gcdf_query_pub.messages), 1)
        self.assertFalse(self.n.committed_pub.messages)
        self.gcdf()
        self.assertEqual(len(self.n.verification_pub.messages), 1)
        self.assertFalse(self.n.committed_pub.messages)
        self.vbc()
        self.assertEqual(len(self.n.committed_pub.messages), 1)
        self.grant()  # duplicate native grant cannot reopen or cancel the active owner
        self.assertIsNone(self.n._replacement_fence)
        self.assertEqual(self.n._chain_admission["step"], 1)

    def test_wrong_owner_ordinary_and_expired_raw_are_rejected(self):
        self.offer(dict(observation_token="care_obs_v1_9_123"))
        self.assertFalse(self.n.final_gcdf_query_pub.messages)
        self.assertIsNotNone(self.n._replacement_fence)
        self.start()
        self.assertFalse(self.n.final_gcdf_query_pub.messages)
        self.stop(self.token)
        self.offer()
        self.assertFalse(self.n.final_gcdf_query_pub.messages)

    def test_abort_and_unsafe_result_cannot_issue(self):
        self.offer()
        self.gcdf()
        self.stop("care_obs_v1_9_foreign")
        self.assertIsNotNone(self.n._outstanding)
        self.stop(self.token)
        self.assertIsNone(self.n._outstanding)
        self.assertFalse(self.n.committed_pub.messages)
        self.assertIsNone(self.n._chain_admission)

    def test_native_veto_still_applies(self):
        self.offer()
        self.gcdf()
        self.vbc(safe=False)
        self.assertFalse(self.n.committed_pub.messages)

    def test_bound_raw_and_switch_off_fail_closed(self):
        self.offer(dict(raw_stamp_ns=self.binding["raw_stamp_ns"] - 1))
        self.assertFalse(self.n.final_gcdf_query_pub.messages)
        self.n._chain_admission_enabled = False
        self.offer()
        self.assertFalse(self.n.final_gcdf_query_pub.messages)


if __name__ == "__main__":
    unittest.main()
