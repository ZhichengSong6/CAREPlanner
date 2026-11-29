import tempfile
import unittest
from pathlib import Path
from run_round8_regression import digest,save
from run_round9_regression import approved_table
from score_round9_regression import difference


class QualificationTest(unittest.TestCase):
    def test_zero_exceedances_alone_does_not_release_unqualified_model(self):
        with tempfile.TemporaryDirectory() as folder:
            home=Path(folder);model=home/"model.json";gate=home/"gate.json"
            save(model,{"links":{}});r=dict(qualified=False,approved_model_path=str(model),sha256=digest(model))
            save(gate,r)
            with self.assertRaisesRegex(ValueError,"not qualified"):approved_table(home,gate)
            save(gate,dict(r,qualified=True));self.assertEqual(approved_table(home,gate),model)
            save(model,{"changed":True})
            with self.assertRaisesRegex(ValueError,"differs"):approved_table(home,gate)

    def test_threshold_differs_from_improvement_outside_noise_range(self):
        inside=difference([4,5,6],[5,5.5,6],True)
        self.assertTrue(inside["threshold_satisfied"])
        self.assertEqual(inside["verdict"],"within_baseline_noise")
        self.assertEqual(difference([4,5,6],[.1,1,3],False)["verdict"],"effective_improvement")
        self.assertEqual(difference([],[],True)["verdict"],"no_denominator")


if __name__=="__main__":unittest.main()
