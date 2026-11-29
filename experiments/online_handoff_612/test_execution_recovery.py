import unittest
import numpy as np
from unittest.mock import patch
from score_execution_recovery import context_at,descendants,physical_nonzero


class PhysicalRecoveryTest(unittest.TestCase):
    def test_physical_action_requires_a_fresh_received_command_from_the_new_running_owner(self):
        def request(stamp,seq,speed):
            return {"field.header.stamp":str(stamp),"field.header.seq":str(seq),
                    **{"field.velocity"+str(i):str(speed) for i in range(7)}}
        def state(stamp,requested,seq,applied,mode="1"):
            return {"field.header.stamp":str(stamp),"field.command_stamp":str(requested),
                    "field.command_sequence":str(seq),"field.mode":mode,"field.clock_fault":"0",
                    **{"field.applied_velocity"+str(i):str(applied) for i in range(7)}}
        commands=[request(10,1,.2),request(30,2,.0),request(40,3,.1),request(70,4,.2)]
        physical=[state(11,10,1,.2),state(28,10,1,.2),state(32,30,2,.1),state(42,40,3,.1),
                  state(72,70,4,.2,"3")]
        tr=[(None,dict(sample_ros_ns=str(t),execution_stamp_ns=str(e),execution_state="EXECUTING",source="active_trajectory"))
             for t,e in ((10,100),(26,200),(70,300))]
        def data(z,topic):return commands if topic=="actuator_stamped_request" else physical
        owners=[dict(observed_begin_ns=a,observed_end_ns=b,execution_stamp_ns=e,motion_reference=True)
                for a,b,e in ((9,25,100),(25,65,200),(65,80,300))]
        with patch("score_execution_recovery.rows",side_effect=data),patch("score_execution_recovery.messages",return_value=tr):
            out=physical_nonzero(None,owners)
        self.assertEqual(out[200]["command_sequence"],3)
        self.assertEqual(out[200]["t_ns"],42)
        self.assertNotIn(300,out)

    def test_anonymous_nonzero_is_context_and_a_recorder_gap_is_not_a_zero(self):
        t=np.arange(121,dtype=np.int64)*10000000
        stamps=(t*1.e-9,t*1.e-9)
        clock=type("Clock",(),{"duration":1.2})()
        speed=np.zeros(len(t))
        self.assertTrue(context_at(clock,t,speed,stamps,(.1,.1))["all_observed_physically_zero"])
        speed[15]=.1
        self.assertTrue(context_at(clock,t,speed,stamps,(.1,.1))["native_nonzero_in_inner_interval"])
        reduced=np.array([0,120])
        self.assertFalse(context_at(clock,t[reduced],speed[reduced],(stamps[0][reduced],stamps[1][reduced]),(.1,.1))["full_bracketed_1s"])

    def test_block_never_borrows_an_unrelated_plan_with_later_actions(self):
        graph={("denial",(1,2)):{("plan",8)},("plan",8):{("raw",10)},("plan",9):{("raw",11)}}
        reachable=descendants([("denial",(1,2))],graph)
        self.assertIn(("raw",10),reachable)
        self.assertNotIn(("raw",11),reachable)


if __name__=="__main__":unittest.main()
