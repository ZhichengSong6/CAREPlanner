"""A future signed successor, a receipt, and an applied command are distinct events."""

from copy import deepcopy
from unittest import TestCase

from j1_handoff_score import ledger, reviews_and_profiles


class HandoffEvidence(TestCase):
    def test_precommit_future_wrist_snapshot_and_unrelated_positive_ack(self):
        events = [
            dict(event="submitted", raw_ns=100, token="one", path_id="a", segment=0)
        ]
        denied = dict(
            raw_candidate_stamp_ns="100",
            result="timeout",
            committed="0",
            failure_kind="snapshot_stale",
            wrist_evidence='{"snapshot_age_s":-0.008}',
        )
        other = dict(raw_candidate_stamp_ns="190", result="safe", committed="1")
        r = reviews_and_profiles({}, events, [(102, denied), (105, other)], {})
        self.assertEqual(len(r["reviews"]), 1)
        self.assertEqual(r["reviews"][0]["wrist_evidence"]["snapshot_age_s"], -0.008)
        self.assertEqual(r["reviews"][0]["committed"], "0")
        events.append(dict(events[0], token="other"))
        self.assertFalse(
            reviews_and_profiles({}, events, [(102, denied)], {})["reviews"]
        )

    def setUp(self):
        self.identity = dict(token="a", path_id="frozen")
        self.parts = [
            dict(
                **self.identity,
                segment=i,
                raw_candidate_stamp_ns=100 + i,
                execution_stamp_ns=t,
                signed_ns=[50, 180000000][i],
                audited_trajectory_stamp_ns=300 + i,
                audit_valid=True,
                applied={"t_ns": t + 7000000},
            )
            for i, t in enumerate((100000000, 200000000))
        ]
        self.events = [
            dict(
                **self.identity, event="submitted", segment=0, raw_ns=100, prefix_s=0.1
            ),
            dict(
                **self.identity,
                event="submitted",
                segment=1,
                raw_ns=101,
                predecessor_ns=100000000,
                handoff_ns=200000000,
            ),
            dict(
                **self.identity,
                event="signed_before_brake",
                segment=1,
                signed_ns=180000000,
                handoff_ns=200000000,
            ),
        ]
        self.owners = [
            dict(execution_stamp_ns=p["execution_stamp_ns"], received_ns=t)
            for p, t in zip(self.parts, [110000000, 201000000])
        ]
        self.t = {100000000: [(130000000, 0.020)], 200000000: [(221000000, 0.020)]}

    def result(self, n=2):
        return ledger(n, "a", "frozen", self.parts, self.events, self.owners, self.t)

    def test_full_identity_and_applied_successor(self):
        a = self.result()[0]
        self.assertTrue(a["confirmed_prebrake"])
        self.assertAlmostEqual(a["tracker_slack_ms"], 9)

    def test_future_approval_cannot_close_late_or_unexecuted_handoff(self):
        self.t[200000000] = [(230000000, 0.02)]
        a = self.result()[0]
        self.assertTrue(a["successor_prepared_before_contract_brake"])
        self.assertTrue(a["tracker_received_on_brake_boundary"])
        self.assertFalse(a["confirmed_prebrake"])
        self.t[200000000] = [(235000000, 0.02)]
        self.assertEqual(self.result()[0]["reason"], "late_handoff")
        self.t[200000000] = [(225000000, 0.02)]
        self.parts[1]["applied"] = None
        self.assertFalse(self.result()[0]["confirmed_prebrake"])

    def test_new_path_owner_and_report_gaps_are_distinct(self):
        self.events[1]["predecessor_ns"] = 123
        self.assertFalse(self.result()[0]["confirmed_prebrake"])
        self.events[1]["predecessor_ns"] = 100000000
        self.events[2]["token"] = "other"
        self.assertFalse(self.result()[0]["confirmed_prebrake"])
        self.events[2]["token"] = "a"
        self.t[100000000].append((135000000, 0.021))
        self.assertEqual(
            self.result()[0]["reason"], "tracker_execution_origin_unresolved"
        )

    def test_no_offers_and_partial_chains_keep_all_49_handoffs(self):
        self.assertEqual(len(self.result(50)), 49)
        self.assertEqual(sum(x["confirmed_prebrake"] for x in self.result(50)), 1)
        self.assertEqual(len(ledger(50, None, None, [], [], [], {})), 49)

    def test_ambiguous_same_step_cannot_receive_credit(self):
        self.parts.append(deepcopy(self.parts[1]))
        self.assertFalse(self.result()[0]["confirmed_prebrake"])
