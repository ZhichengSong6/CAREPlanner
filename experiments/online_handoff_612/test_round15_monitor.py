from unittest import TestCase
from round15_monitor_diagnostics import reaction_bound,proposed_distance


class OfflinePrediction(TestCase):
    def test_default_preserves_original_decision(self):
        self.assertEqual(proposed_distance(.001,.1,.2,.01),.001)

    def test_response_bound_retains_source_age_and_calibrated_latency(self):
        self.assertAlmostEqual(reaction_bound(.012,100,.03),.042)
        self.assertAlmostEqual(reaction_bound(.012,20,.03),.062)

    def test_enabled_bound_accounts_for_both_paths_and_tracking_error(self):
        self.assertAlmostEqual(proposed_distance(.001,.04,.03,.002,True),.028)
