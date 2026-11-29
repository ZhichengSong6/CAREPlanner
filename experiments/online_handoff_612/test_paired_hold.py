import unittest
from attribute_paired_hold import CATEGORIES, block_reason, cover, native_state


class PairedHoldTest(unittest.TestCase):
    def test_concurrent_solver_and_native_block_are_retained_without_double_count(self):
        obs=[(5,"actual_local_solve",.0,.9,"plan/4"),
             (1,"duplicate_shape",.3,.6,"refusal/4"),
             (0,"actuator_braking_or_latched",.5,.8,"controller")]
        assigned,exposed,rows=cover([(0.,1.)],obs)
        self.assertAlmostEqual(sum(assigned.values()),1.)
        self.assertAlmostEqual(assigned["actual_local_solve"],.4)
        self.assertAlmostEqual(assigned["duplicate_shape"],.2)
        self.assertAlmostEqual(exposed["actual_local_solve"],.9)
        self.assertAlmostEqual(assigned["unresolved"],.1)
        self.assertTrue(any(len(r["signature"][1])==3 for r in rows))

    def test_last_request_is_not_a_current_block(self):
        row=dict(plan_block_reason="none",plan_request_reason="rejected_candidate_duplicate",
                 plan_running="0",plan_requested="0")
        self.assertEqual(native_state(row)[0],"ready_without_request")
        self.assertEqual(native_state(dict(row,state_evidence_retry_pending="key:22"))[0],"state_evidence")
        self.assertEqual(block_reason("repair_no_progress_blocked"),"safety_or_no_progress")


if __name__=="__main__":
    unittest.main()
