from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from j5_gazebo_calibration import command_match
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/egocentric_arm_planner/scripts"))
from sim_brake_owner import tracker_tag


class PhysicalReceipt(unittest.TestCase):
    def test_velocity_owner_belongs_to_a_numeric_zero_stop(self):
        d=SimpleNamespace(label="care_sim_hard_stop_v1/16231000000",size=7,stride=7)
        m=SimpleNamespace(data=[0.]*7,layout=SimpleNamespace(dim=[d],data_offset=0))
        self.assertEqual(tracker_tag(m,7),d.label)
        m.data[2]=.001;self.assertEqual(tracker_tag(m,7),"")
        d.label="care_sim_motion_v1/16231000000";self.assertEqual(tracker_tag(m,7),d.label)
        d.label="care_sim_motion_v1/18446744073709551616";self.assertEqual(tracker_tag(m,7),"")

    def test_owner_command_and_tracker_joins_are_all_required(self):
        z=[0.]*7
        r=dict(execution_stamp_ns=12,trigger_ros_ns=105,settled_native_ros_ns=1000000300,
               native_log=[[195,"[HARD_BRAKE_REFERENCE] owner=12 physical_applied_ns=200"]],
               actuator_hard_brake_curve=dict(start_ns=100,applied_ns=200,owner=12,source="/gazebo",
                   knots=[dict(offset_ns=0,q=z,dq=z,ddq=z)]))
        samples=np.zeros((2,11));samples[:,0]=[201,210]
        self.assertTrue(command_match(r,dict(plugin=samples))["qualified"])
        samples[0,5]=.02;self.assertFalse(command_match(r,dict(plugin=samples))["qualified"])
        samples[0,5]=0.;r["native_log"]=[]
        self.assertFalse(command_match(r,dict(plugin=samples))["qualified"])
        r["actuator_hard_brake_curve"]["owner"]=11
        self.assertEqual(command_match(r,dict(plugin=samples))["reason"],"unmatched_actuator_apply_time_or_owner")
