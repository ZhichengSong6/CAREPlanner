import os
from pathlib import Path
from unittest import TestCase, mock
import numpy as np
from round15_p2_stop_probe import probe, CELLS
from audit_mount_envelope import replay


class P2StopWitness(TestCase):
    def test_disabled_probe_has_no_file_or_process_side_effects(self):
        with mock.patch.dict(os.environ,{},clear=True), mock.patch('round15_p2_stop_probe.subprocess.run') as run:
            with self.assertRaisesRegex(RuntimeError,'default is off'):
                probe(Path('/not-a-workspace'))
            run.assert_not_called()

    def test_nine_cells_are_at_five_centimeters_not_s6_ground_cells(self):
        xyz=replay.COORDS[list(CELLS)]
        np.testing.assert_allclose(xyz[:,2],.05,rtol=0,atol=1e-12)
        self.assertEqual(len(set(CELLS)),9)
        self.assertTrue(np.all(np.linalg.norm(xyz[:,:2],axis=1)<.075))

    def test_analytic_lower_flange_distance_is_below_h(self):
        joint_height=.067
        local_center=.005
        half_length=.035/2
        lower_surface=joint_height+local_center-half_length
        gap=lower_surface-.05
        self.assertAlmostEqual(gap,.0045,places=12)
        self.assertLess(gap,.005)
