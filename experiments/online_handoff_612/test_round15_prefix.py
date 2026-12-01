import os
os.environ.setdefault('CARE_612_ANALYSIS_TMP','/tmp/care_round15_prefix_test')
from unittest import TestCase
from handoff_data import execution_prefix


class PrefixEvidence(TestCase):
    def test_probe_uses_certified_probe_prefix_not_inactive_task_field(self):
        record=dict(verification_view='probe_prefix_brake_hold',task_execution_prefix_s='0',
                    probe_effective_prefix_s='0.25',cycle_recovery_prefix_s='0.25')
        self.assertEqual(execution_prefix(record),.25)

    def test_normal_and_repair_keep_their_own_authoritative_fields(self):
        record=dict(task_execution_prefix_s='.3',cycle_recovery_prefix_s='.2',probe_effective_prefix_s='.25')
        self.assertEqual(execution_prefix(dict(record,verification_view='full_horizon')),.3)
        self.assertEqual(execution_prefix(dict(record,verification_view='repair_prefix_brake_hold')),.2)
