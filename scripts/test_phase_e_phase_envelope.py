#!/usr/bin/env python3
"""Phase attribution, strict unsupported cells, held-pose scoring and source-age regressions."""
from pathlib import Path
import sys
import unittest

import numpy as np

W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/"experiments/online_handoff_612"))
sys.path.insert(0,str(W/"src/egocentric_arm_planner/scripts"))
from phase_envelope import PHASES,covering_phases,signed_phase_spans,issued_phase_at
from fit_phase_envelope import fit,score
from h2_phase_measurement import ObservedStopDisplacement,native_stop,signed_reference
from unified_margin import EDGES,JOINTS,LINKS
from unified_verification import UnifiedVerification


class H2PhaseTests(unittest.TestCase):
    def test_closed_issued_intervals_never_reuse_cold_or_stale_states(self):
        row="0 0 0 0 0 0 0"
        evidence="issued_phase_v1 abc 140000000 2\n100000000 17 1 "+row+"\n110000000 19 2 "+row+"\n"
        self.assertEqual(issued_phase_at(evidence,"abc",104000000,107000000)[:3],(1,100000000,17))
        self.assertEqual(issued_phase_at(evidence,"abc",104000000,116000000)[:3],(3,110000000,19))
        self.assertEqual(issued_phase_at(evidence,"wrong",104000000,107000000)[:3],(31,0,0))
        self.assertEqual(issued_phase_at(evidence,"abc",90000000,107000000)[:3],(31,0,0))
        self.assertEqual(issued_phase_at(evidence,"abc",135000000,145000000)[:3],(31,0,0))

    def test_signing_requires_the_exact_phase_and_speed_tables(self):
        base="a"*64;frozen="b"*64
        gate=UnifiedVerification(base,phase_sha=frozen)
        state=dict(path_signature="actual",start_q="0,0,0,0,0,0,0",path_hint_q="0,0,0,0,0,0,0",
                   measured_stamp_ns=100,map_stamp_ns=99)
        native=dict(trajectory_stamp_ns="101",unified_check="pass",unified_envelope_sha256=base,
                    unified_h_m=".005",map_stamp_ns="99")
        for phase in (None,"c"*64):
            incoming=dict(native)
            if phase:incoming["phase_envelope_sha256"]=phase
            output=dict(state)
            self.assertEqual(gate.check(incoming,output,101,102),"state_evidence")
            self.assertEqual(output["failure_kind"],"phase_envelope_hash_mismatch")
        receipt=dict(native,phase_envelope_sha256=frozen,measured_issued_phase_mask="1",
                     measured_phase_source_ns="99",measured_phase_checked_ns="101",measured_reference_stamp_ns="97")
        self.assertEqual(gate.check(receipt,dict(state),101,102),"pass")
        bad=dict(receipt,measured_reference_stamp_ns="0")
        self.assertEqual(gate.check(bad,dict(state),101,102),"state_evidence")
        self.assertEqual(gate.check(dict(bad,measured_issued_phase_mask="31"),dict(state),101,102),"pass")

    def test_prior_native_guard_retains_owner_and_beats_later_research_stop(self):
        record=dict(begin_ros_ns=10,execution_stamp_ns=7,trigger_ros_ns=200,settled_native_ros_ns=206,
             tracker=[[11,3,"STOPPED_HOLD",0.,"old_owner"],[15,7,"EXECUTING",.05,"active_trajectory"],
                      [40,7,"STOPPING",.3,"primitive_tracking_envelope_hold"],
                      [90,7,"STOPPED_HOLD",.3,"stopped_safety_hold"],[206,7,"STOPPED_HOLD",.3,"stopped_safety_hold"]],
             native_log=[[40,"native_guard"]])
        actual=native_stop(record)
        self.assertTrue(actual["preempted_before_injection"])
        self.assertEqual((actual["trigger_ns"],actual["settled_ns"],actual["last_executing"][0]),(40,90,15))
        self.assertEqual(actual["scheduled_injection_ns"],200)
        self.assertEqual(actual["first_brake_source"],"primitive_tracking_envelope_hold")

    def test_turning_stop_uses_actual_middle_excursion(self):
        before=np.tile(np.eye(4),(4,1,1));before[:,0,3]=[0.,.13,.015,.005]
        after=np.concatenate((before[1:],before[-1:]))
        solids=[(np.array([[0.,0.,0.]]),0.)]
        radial=ObservedStopDisplacement(before,after,solids)
        measured=radial.per_bin(np.arange(4),np.array(["brake"]*4),np.array([.001]*4))
        self.assertAlmostEqual(measured.max(),.13)
        self.assertGreater(radial.lower[0],abs(before[-1,0,3]))

    def test_accelerate_decelerate_hold_then_restart(self):
        v=np.asarray([.08,0.,0.,0.,0.,0.,0.])
        z=np.zeros(7)
        q=z.copy();knots=[dict(t_s=0.,q=q.tolist(),v=z.tolist())]
        for t,va,vb in ((.2,z,v),(.4,v,v),(.6,v,z),(1.0,z,z),(1.2,z,v)):
            q=q+(t-knots[-1]["t_s"])*(va+vb)/2
            knots.append(dict(t_s=t,q=q.tolist(),v=vb.tolist()))
        spans=signed_phase_spans(knots,.09,.03)
        for t,expected in ((.01,"start"),(.21,"cruise"),(.5,"decel"),(.65,"decel"),
                           (.8,"hold"),(1.01,"start")):
            self.assertEqual(covering_phases(spans,t,t),(expected,))
        self.assertEqual(set(covering_phases(spans,.68,.71)),{"hold","decel"})
        self.assertEqual(set(covering_phases(spans,1.0,1.0)),{"hold","start"})
        self.assertEqual(covering_phases(spans,-.1,.1),PHASES)
        qs,vs=signed_reference(knots,np.array([.1,.8,1.1]))
        np.testing.assert_allclose(vs[:,0],[.04,0.,.04])
        self.assertAlmostEqual(qs[0,0],.002)

    def test_mixed_axis_interval_uses_both_signed_roles(self):
        va=np.array([.1,.2,0.,0.,0.,0.,0.]);vb=va[[1,0,2,3,4,5,6]]
        path=[dict(t_s=0.,q=[0.]*7,v=va.tolist()),
              dict(t_s=1.,q=((va+vb)/2.).tolist(),v=vb.tolist())]
        self.assertEqual(set(covering_phases(signed_phase_spans(path,.1,.03),.1,.2)),{"start","decel"})

    def test_tracking_and_braking_require_separate_observations(self):
        table=dict(joint_names=JOINTS,urdf_sha256="fixture",links={
             l:dict(max_calibrated_speed_mps=.025,lever_m=[.1]*7) for l in LINKS})
        sample=dict(value=.001,n=11,stamp_ns=17000000,v_mps=0.,role="measured")
        stats={"link1/hold/0/e":sample,"link1/hold/0/s":dict(sample,value=0.),
               "link1/hold/0/tau":sample,"link1/cruise/2/e":sample}
        row=dict(index=7,cohort="training",stats=stats,kind="planned_stop",physics_samples=100,
                 physical_over_cap_frames=3,physical_over_1p05_cap_frames=0,signed_hold_material_error_m={},
                 fixed_goal_hold_frames=39,hold_rest_threshold_exceed_frames=0,max_physical_mps={})
        model,measured=fit(table,[row],dict(T_settle_s=.12,T_start_s=.03))
        bound=model["links"]["link1"]["phases"]["hold"][0]
        self.assertAlmostEqual(bound["r_m"],.0062)
        self.assertEqual(bound["s_m"],0.)
        self.assertIsNone(model["links"]["link1"]["phases"]["cruise"][2])
        finding=score(model,[row])
        self.assertEqual(finding["unsupported_trials"],1)
        self.assertEqual(finding["actual_over_cap_trials"],1)
        self.assertEqual(finding["over_1p05_cap_trials"],0)
        self.assertEqual(measured["link1/hold/0/e"]["witness"]["index"],7)


if __name__=="__main__":
    unittest.main()
