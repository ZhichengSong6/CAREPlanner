import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from run_round8_regression import immutable, save, verify_window
from score_round8_regression import accepted, group_table
from score_round8_gates import closure_spans, concrete_decision, raw_plan_witnesses, speed_evidence


class RegressionControlTest(unittest.TestCase):
    def test_unarmed_retry_and_real_contact_keep_the_first_measured_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"attempts/g2_clutter1.json"
            save(path,[dict(tag="original",valid=False,armed=False,reason="not_armed"),
                       dict(tag="retry1",valid=False,armed=True,reason="incomplete_physics_contact_capture"),
                       dict(tag="retry2",valid=True,armed=True,moving_contact_frames=1)])
            self.assertEqual(["retry2"],[x["tag"] for x in accepted(root)])
            save(path,json.loads(path.read_bytes())+[dict(tag="future",valid=True)])
            with self.assertRaises(ValueError):accepted(root)

    def test_armed_abort_cannot_be_classed_as_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);trial=root/".runtime_tmp/test/baseline/fixed/runtime"
            save(trial/"outputs/c5_5_vbc_gcdf_regime/case/run/goal_stop_status.json",
                 {"benchmark_window":{"arm_token":"task-owned"}})
            result=verify_window(root,root,{},"baseline","test")
            self.assertTrue(result["armed"])
            self.assertEqual("armed_incomplete",result["reason"])

    def test_frozen_build_and_missing_metric_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"freeze.json"
            immutable(path,{"native":"a"})
            with self.assertRaises(ValueError):immutable(path,{"native":"b"})
        base=dict(stage="g2",scene="empty")
        rows=group_table([dict(base,M1=.75,M2=2),dict(base,M1=None,M2=4)])
        self.assertEqual([(1,.75),(2,3)],[(r["observed"],r["median"]) for r in rows])

    def test_subthreshold_speed_overruns_are_counted_only_with_executing_owner(self):
        speed={"links":{"arm":{"max_calibrated_speed_mps":1.,"lever_m":[1.,0,0,0,0,0,0]}}}
        physical={"t_ns":np.array([1,2,3,4]),"dq":np.zeros((4,7))}
        physical["dq"][:,0]=[1.,1.03,1.07,1.8]
        tracking={"execution_stamp_ns":"42","execution_state":"EXECUTING","complete":"0"}
        data=speed_evidence(physical,[(1,tracking),(4,dict(tracking,execution_state="HOLD"))],speed)
        self.assertEqual((data["over_coverage"],data["over_coverage_through_105"],data["above_105"]),(2,1,1))
        self.assertEqual(data["maximum"]["execution_stamp_ns"],42)

    def test_legacy_admission_uses_explicit_per_raw_plan_identity(self):
        witnesses=raw_plan_witnesses({
            "REPLACEMENT_DIRECTION_RAW":[{"raw_candidate_stamp_ns":"30798000000","plan_seq":"14"},
                                         {"raw_candidate_stamp_ns":"15","plan_seq":"23"}],
            "F1_FINAL_FAILURE":[{"raw":"15","owner_plan":"24"},{"raw":"22","owner_plan":"0"}],
            "OBSERVATION_WAIT_TASK":[{"action":"offered","raw_candidate_stamp_ns":"17","plan":"25"}]})
        self.assertEqual(witnesses[30798000000],{14:["REPLACEMENT_DIRECTION_RAW"]})
        self.assertEqual(sorted(witnesses[15]),[23,24])
        self.assertNotIn(17,witnesses)
        self.assertNotIn(22,witnesses)

    def test_state_evidence_requires_its_own_failed_predicate(self):
        generic={"unified_check":"state_evidence","reason":"no_low_confidence_sweep_candidates"}
        self.assertIsNone(concrete_decision(generic,True))
        self.assertEqual(concrete_decision(dict(generic,native_state_subcondition="measured_future"),True),"measured_future")
        candidate={"safety_gate":"state_evidence","wrist_evidence":'{"reason":"snapshot_stale","snapshot_age_s":-0.003}'}
        self.assertEqual(concrete_decision(candidate),"wrist_snapshot_future")
        self.assertEqual(closure_spans([(1.3,True),(2.,False),(4.,True)],type("Clock",(),{"duration":6.})()),
                         [(1.3,2.),(4.,6.)])


if __name__=="__main__":
    unittest.main()
