import sys
import unittest
from pathlib import Path

S = Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts"
sys.path.insert(0, str(S))
from request_invariant import RequestDeadline, Successors, qualify, actuator_ready


from c2_score_window import score_records


class InvariantTest(unittest.TestCase):
    def test_one_fault_on_exact_sim_deadline_and_earlier_request(self):
        g = RequestDeadline()
        self.assertEqual(g.sample(1, 1, True, False), "requested_before_deadline")
        self.assertIsNone(g.sample(100_000_000, 1, True, False))
        self.assertEqual(
            g.sample(100_000_001, 1, True, False), "violated_and_requested"
        )
        self.assertIsNone(g.sample(190_000_001, 1, True, False))
        self.assertIsNone(g.sample(200_000_001, 1, True, True))
        self.assertEqual(
            g.sample(201_000_001, 1, True, False), "requested_before_deadline"
        )
        self.assertEqual(g.violations, 1)

    def test_unauthenticated_activity_can_request_but_cannot_pass(self):
        g = RequestDeadline()
        self.assertEqual(g.sample(7, 1, True, None), "unconfirmed_processing_requested")
        self.assertEqual(
            g.sample(100_000_007, 1, True, None), "unconfirmed_deadline_and_requested"
        )
        self.assertEqual(g.unconfirmed_deadlines, 1)
        self.assertEqual(g.violations, 0)
        self.assertIsNone(g.sample(0, 1, False, None))
        self.assertEqual(g.clock_epoch, 1)

    def test_authenticated_reviewer_lease_never_renews_on_retries(self):
        a = Successors()
        row = dict(
            session="s",
            sequence="2",
            raw_candidate_stamp_ns="70",
            admission_stage="gcdf",
        )
        a.admission(row)
        self.assertIsNone(a.reviewing(10))
        a.transfer(10, "offer", "s", 2, 70, 0.05)
        self.assertTrue(a.reviewing(20))
        a.transfer(40_000_010, "deliver", "s", 2, 70, 0.1)
        self.assertFalse(a.reviewing(50_000_010))
        a.admission(row)
        self.assertFalse(a.reviewing(60_000_000))

    def test_live_signed_motion_requires_wire_and_its_own_accepted_audit(self):
        b = Successors()
        active = dict(
            execution_stamp_ns="10",
            phase_s=".24",
            execution_state="EXECUTING",
            source="active_trajectory",
        )
        b.tracker(active)
        self.assertIsNone(b.after_brake(1_000_000_000, active))

        def outcome(n, p):
            return dict(
                execution_stamp_ns=str(n),
                committed="1",
                result="safe",
                task_execution_prefix_s=str(p),
            )

        b.verdict(760_000_000, outcome(10, 0.25))
        b.trajectory(10, 760_000_000, 0.25)
        self.assertFalse(b.after_brake(1_000_000_000, active))
        b.trajectory(20, 1_000_000_000, 0.5)
        b.verdict(1_000_000_000, outcome(22, 0.5))
        self.assertFalse(b.after_brake(1_000_000_000, active))
        b.verdict(1_000_000_000, outcome(20, 0.005))
        self.assertFalse(b.after_brake(1_000_000_000, active))
        b.verdict(1_000_000_000, outcome(20, 0.05))
        self.assertTrue(b.after_brake(1_000_000_000, active))
        b.tracker(dict(execution_stamp_ns="20", execution_aborted="1"))
        self.assertFalse(b.after_brake(1_000_000_000, active))

    def test_armed_window_counter_gaps_are_never_zero_opportunities(self):
        t = 1_000_000_000
        c = {"q2_ready_without_request_s": 0.3, "q1_pass": True}

        def rec(i, event="gate", v=0):
            return dict(
                ros_ns=str(t + i * 10_000_000),
                seq=str(i + 1),
                eligible="True",
                processing="True",
                event=event,
                violations=str(v),
                unconfirmed_deadlines="0",
            )

        self.assertIsNone(score_records([], t, t + 200_000_000, c)["q2_pass"])
        self.assertTrue(
            score_records([rec(i) for i in range(22)], t, t + 200_000_000, c)["q2_pass"]
        )
        self.assertIsNone(
            score_records([rec(0), rec(20)], t, t + 200_000_000, c)["q2_pass"]
        )
        records = [
            rec(i, "violated_and_requested" if i == 10 else "gate", int(i >= 10))
            for i in range(22)
        ]
        self.assertFalse(score_records(records, t, t + 200_000_000, c)["q2_pass"])

    def test_uncertain_submillisecond_edge_at_100ms(self):
        c1 = {"q2_ready_without_request_s": 0, "q1_pass": True}

        def gate(i, ns, processing):
            return dict(
                ros_ns=str(ns),
                seq=str(i),
                eligible="True",
                processing=processing,
                event="gate",
                violations="0",
                unconfirmed_deadlines="0",
            )

        for end_gap, expected, seconds in (
            (100_600_000, True, 0.0994),
            (101_600_000, None, 0.1004),
        ):
            records = [
                gate(1, 0, "True"),
                gate(2, 1_200_000, "None"),
                gate(3, end_gap, "True"),
                gate(4, 180_000_000, "True"),
            ]
            observed = score_records(records, 0, 180_000_000, c1)
            self.assertIs(observed["q2_pass"], expected)
            self.assertAlmostEqual(
                observed["longest_uncertain_condition_sim_s"], seconds
            )

    def test_verified_processing_fulfills_deadline_despite_unknown_actuator_eligibility(
        self,
    ):
        records = [
            dict(
                ros_ns=str(i * 50_000_000),
                seq=str(i + 1),
                eligible="True" if i == 0 else "None",
                processing="True",
                event="gate",
                violations="0",
                unconfirmed_deadlines="0",
            )
            for i in range(6)
        ]
        result = score_records(
            records, 0, 250_000_000, {"q2_ready_without_request_s": 0, "q1_pass": True}
        )
        self.assertEqual(result["uncertain_condition_sim_s"], 0.20)
        self.assertEqual(result["uncertain_condition_permitting_idle_sim_s"], 0)
        self.assertIs(result["q2_pass"], True)

    def test_raw_audit_identity_and_real_actuator_readiness(self):
        b = Successors()
        old = dict(session="s", sequence="7", raw_candidate_stamp_ns="101")
        b.admission(dict(old, admission_stage="gcdf"))
        b.admission(dict(old, raw_candidate_stamp_ns="202", admission_stage="terminal"))
        self.assertTrue(b.candidates)
        b.admission(dict(old, admission_stage="cancelled"))
        b.admission(dict(old, admission_stage="received"))
        self.assertFalse(b.candidates)
        self.assertIsNone(actuator_ready(1_000_000_000, 949_000_000, 1))
        self.assertFalse(qualify(False, None, True))
        self.assertIsNone(qualify(True, None, True))
        self.assertFalse(qualify(True, True, True))
        self.assertTrue(qualify(True, False, True))


if __name__ == "__main__":
    unittest.main()
