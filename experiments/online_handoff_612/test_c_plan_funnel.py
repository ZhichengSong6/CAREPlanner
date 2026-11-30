import unittest

from c_plan_funnel import summarize


class PlanFlowTest(unittest.TestCase):
    def test_real_start_wire_and_terminal_use_different_denominators(self):
        def started(t, n):
            return t, "F1_PLAN_STARTED", dict(plan=str(n), query=str(t), ros_ns=str(t))

        records = [
            started(10, 1),
            started(30, 2),
            (31, "REPLAN_QP_INPUT", dict(query_ns="30")),
            (32, "qp_return", dict(status="max iterations reached", wall_ms=1.0)),
            (40, "SLOW_MOTION_SOLVE", dict(query_stamp_ns="10", solve_id="1")),
            (
                42,
                "REPLAN_OUTPUT",
                dict(plan="1", query_ns="10", raw_ns="43", revision="0"),
            ),
            (43, "SLOW_MOTION_RAW", dict(plan_seq="1", raw_candidate_stamp_ns="43")),
        ]
        summary = [
            (32, dict(plan_seq="2", event="repair_qp_candidate_replacement_wait")),
            (40, dict(plan_seq="1", event="scp_solved", status="solved")),
        ]
        ad = [
            (
                44,
                dict(
                    raw_candidate_stamp_ns="43",
                    sequence="1",
                    session="s",
                    admission_stage="gcdf",
                ),
            )
        ]
        terminal = [dict(plan=1, raw_stamp_ns="43", **{"class": "signed"})]
        j = summarize(records, summary, ad, {43}, terminal, 10, 60)
        c = j["counts"]
        self.assertEqual(c["actual_first_cdf_query_starts"], 2)
        self.assertEqual(c["any_accepted_scp_solve_plans"], 1)
        self.assertEqual(c["safe_commits_in_window"], 1)
        self.assertEqual(
            j["no_raw_reason_counts"],
            {"failed_QP_to_replacement/max iterations reached": 1},
        )

    def test_overlapping_qp_returns_are_never_assigned_by_nearest_time(self):
        events = [
            (1, "F1_PLAN_STARTED", dict(plan="1", query="1", ros_ns="1")),
            (2, "F1_PLAN_STARTED", dict(plan="2", query="2", ros_ns="2")),
            (3, "REPLAN_QP_INPUT", dict(query_ns="1")),
            (4, "REPLAN_QP_INPUT", dict(query_ns="2")),
            (5, "qp_return", dict(status="solved", wall_ms=2.0)),
            (6, "qp_return", dict(status="max iterations reached", wall_ms=3.0)),
        ]
        d = summarize(events, [], [], set(), [], 1, 20)
        self.assertEqual(d["counts"]["source_qp_attempts_ambiguously_overlapping"], 2)
        self.assertTrue(all(r["qp_returns"] == [] for r in d["records"]))
