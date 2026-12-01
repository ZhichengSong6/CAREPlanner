from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from round15_runtime import paced_world, install
from round15_execution_negatives import classify
from round11_runtime import source_mode


class Round15Protocol(TestCase):
    def test_pacing_changes_only_update_rate_not_geometry_or_step(self):
        old='<world><physics><real_time_update_rate>1000.0</real_time_update_rate><max_step_size>0.001</max_step_size></physics><model>body</model></world>'
        self.assertEqual(paced_world(old,700),old.replace('1000.0','700'))
        with self.assertRaises(ValueError):paced_world(old.replace('.001','.002'),700)

    def test_diagnostic_guard_precedes_mutations(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(ValueError):install(p,p/'scenes.json',{},dict(diagnostic=False),{})
            self.assertEqual(list(p.iterdir()),[])

    def test_absent_pacing_does_not_mutate_scene_or_call_service(self):
        with TemporaryDirectory() as d:
            p=Path(d);controls={'environment':{}}
            install(p,p/'scenes.json',{},dict(diagnostic=True),controls)
            self.assertEqual(list(p.iterdir()),[])
            self.assertEqual(controls['environment'],{'CARE_ROUND15_DIAGNOSTICS':'true'})

    def test_explicit_failure_classification(self):
        self.assertEqual(classify('stop_sweep_below_h'),'predicted_below_h')
        self.assertEqual(classify('joint_state_future'),'freshness_or_map_version')
        self.assertEqual(classify('unrecognised'),'other:unrecognised')

    def test_frozen_cross_stack_does_not_override_diagnostic_prior(self):
        row=dict(round=15,pipeline='phase_e',cross_current_map=True,diagnostic_prior=True)
        self.assertEqual(source_mode(Path('/unused'),row),'round12_1227_postarm')

    def test_factor_restorations_preserve_unselected_request_group(self):
        from round15_bisect import restored_flags
        safety=restored_flags(['S'])
        self.assertEqual(safety['CARE_REQUEST_INVARIANT'],'true')
        self.assertEqual(safety['CARE_UNIFIED_MARGIN'],'false')
        planning=restored_flags(['delta','epsilon','zeta'])
        self.assertEqual(planning['CARE_REQUEST_INVARIANT'],'false')
        self.assertEqual(planning['CARE_SOLVER_MARGIN_CONSISTENT'],'true')
        self.assertNotIn('CARE_UNIFIED_MARGIN',planning)
        with self.assertRaises(ValueError):restored_flags(['unregistered'])

    def test_non_care_numeric_safety_difference_is_reported(self):
        from round15_bisect import scalar_differences
        rows=scalar_differences({'VBC_SWEPT_VOLUME_MARGIN_M':'0.020'},
                                {'VBC_SWEPT_VOLUME_MARGIN_M':'0.00075'})
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['factor'],'VBC_SWEPT_VOLUME_MARGIN_M')
        self.assertIn('Not restored',rows[0]['restoration'])
