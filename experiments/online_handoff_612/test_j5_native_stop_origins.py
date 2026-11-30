import copy
import unittest

from j5_native_stop_origins import adjudicate


class NativeStopOrigin(unittest.TestCase):
    def record(self):
        return dict(begin_ros_ns=10000000,execution_stamp_ns=42,trigger_ros_ns=30000000,
                    trigger_phase_s=.020,tracker=[[15000000,42,"STOPPING",0,"primitive_tracking_envelope_hold"]],
                    actuator_hard_brake_curve=dict(source="/gazebo",owner=42,applied_ns=19000000))

    def test_earlier_applied_same_owner_uses_real_trigger_and_preserves_raw(self):
        raw=self.record();before=copy.deepcopy(raw)
        normalized,which=adjudicate(raw)
        self.assertEqual(raw,before)
        self.assertEqual(which,"primitive_tracking_envelope_hold")
        self.assertEqual(normalized["registered_trigger_ros_ns"],30000000)
        self.assertEqual(normalized["trigger_ros_ns"],15000000)
        self.assertAlmostEqual(normalized["trigger_phase_s"],.005)

    def test_timely_stop_and_earlier_different_owner(self):
        raw=self.record();raw["tracker"].insert(0,[12000000,4,"STOPPING",0,"unrelated"])
        raw["tracker"][1][0]=raw["trigger_ros_ns"]
        normalized,which=adjudicate(raw)
        self.assertIs(normalized,raw)
        self.assertEqual(which,"registered_request")

    def test_unmatched_curve_cannot_justify_preemption(self):
        for field,value in (("owner",5),("source","/simulation_replay"),("applied_ns",30999999)):
            with self.subTest(field=field):
                raw=self.record();raw["actuator_hard_brake_curve"][field]=value
                with self.assertRaises(ValueError):adjudicate(raw)

    def test_unidentified_native_hold_is_not_a_scheduled_stop(self):
        raw=self.record();raw["tracker"][0][4]="unspecified"
        with self.assertRaises(ValueError):adjudicate(raw)
