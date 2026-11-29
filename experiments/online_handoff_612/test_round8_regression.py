import json
from pathlib import Path
import tempfile
import unittest

from run_round8_regression import immutable, save, verify_window
from score_round8_regression import accepted, group_table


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


if __name__=="__main__":
    unittest.main()
