import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from score_hard_floor import replay, states_from_point_grid
from round11_motion_metrics import runs


class LegacyGeometryTests(unittest.TestCase):
    @staticmethod
    def cloud(indices):
        values=np.asarray([[i, 0, 0, 1 if i==1 else 0, 1 if i==2 else 0] for i in indices],dtype="<f4")
        fields=[SimpleNamespace(name=n,datatype=7,count=1,offset=4*i)
                for i,n in enumerate(("x","y","z","confidence","occupancy"))]
        return SimpleNamespace(header=SimpleNamespace(frame_id="base_link"),is_bigendian=False,fields=fields,
                               width=3,height=1,point_step=20,row_step=60,data=values.tobytes())

    def test_complete_grid_compares_real_centers_and_preserves_occupied(self):
        with patch.object(replay,"SHAPE",(3,1,1)),patch.object(replay,"LO",np.zeros(3)),patch.object(replay,"RES",1):
            self.assertEqual(states_from_point_grid(self.cloud([2,0,1])).tolist(),[0,1,2])
            with self.assertRaises(ValueError):states_from_point_grid(self.cloud([2,0,0]))

    def test_stop_episodes_keep_closed_window_duration(self):
        self.assertEqual(runs(100,10,np.array([True,True,False,True])),[(100,120),(130,140)])


if __name__=="__main__":
    unittest.main()
