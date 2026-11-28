#!/usr/bin/env python3
import copy
import os
from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/care_visibility_cdf/scripts'))
from bounded_visibility_recovery import certified_distinct_q
from candidate_replacement_runtime import CandidateReplacement
from replacement_execution_runtime import ReplacementExecution
from observation_identity import observation_token
from proposal_contract import classify_proposal, local_step_geometry, replacement_target

FEATURE = 'CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT'


def proposal(start=-.018, end=-.010):
    q = [.04] + [0.]*6
    return dict(q_vis=q, q_zero=[0.]*7, q_vis_joint_mask=[1.]*7,
        per_sensor_selected_sensor_id=2, per_sensor_selected_sensor_frame='link3_sensor1_tof_link',
        per_sensor_selected_rank=1, per_sensor_hybrid=dict(proposal_kind='local_r1_direction',
        selected_sensor_id=2,candidates=[dict(sensor_id=2,q=q,start_margin_m=start,target_margin_m=end)]))


class Geometry:
    def __init__(self, start, end, external=False, occluded=False):
        self.start,self.end,self.external,self.occluded=start,end,external,occluded

    def _fov_objective(self,*args):
        return self.start

    def _candidate_geometry(self, points, q, sid, minimum_conservative_g):
        return dict(accepted=False,reject_reason='nominal_fov',min_conservative_g=self.end,
                    min_nominal_margin=-.003,conservative_passes=self.end>minimum_conservative_g,
                    any_primitive_self_occluded=self.occluded,external_occlusion={'blocked':self.external})


def apply(kind, result, geom):
    data=dict(id=1,generation_event_id='oldgen',q_vis=np.zeros(7),points=np.array([[.2,.1,.4]]))
    old=observation_token(data)
    node=SimpleNamespace(_obligations=[data],_dependency_pins={},_trace_measured=(np.zeros(7),1.),
        _schedule_publish_lock=threading.RLock(),_obligation_lock=threading.RLock(),_per_sensor_runtime=geom,
        per_sensor_replacement_min_conservative_g=-.02,_trace_published_target={'observation_token':old})
    node._publish_schedule=lambda: node._trace_published_target.update(observation_token=observation_token(data))
    log=[];sent=[]
    runtime=kind(node,lambda:1.,sent.append,lambda e,**kw:log.append((e,kw)))
    grant=dict(mode_epoch='3',query_stamp_ns='22')
    p=dict(lineage='f',reason='fixture',request_id=1,active_id=1,event={'observation_token':old},
           points=data['points'],region='region',previous_q=np.zeros(7),offered_wall=1.)
    runtime.families['f']=set()
    runtime._current=lambda target: target is p
    hybrid=result.get('per_sensor_hybrid')
    detail=dict(hybrid=hybrid)
    if kind is ReplacementExecution:
        runtime._expired=lambda *args:False
        runtime._points=lambda item: item['points']
        runtime._apply_generated(p,grant,result,hybrid,p['points'],np.zeros(7),
                                 dict(minimum_conservative_g=-.02),1.,detail)
    else:
        runtime._legacy_expired=lambda *args:False
        runtime._apply_legacy_result(p,grant,result,np.zeros(7),detail)
    return log, sent, data


class LocalDirectionTests(unittest.TestCase):
    def test_three_callers_agree_and_never_treat_a_proposal_as_a_signed_motion(self):
        with patch.dict(os.environ,{FEATURE:'true'}):
            good=proposal()
            self.assertTrue(certified_distinct_q(good,[0.]*7))
            for kind in (CandidateReplacement,ReplacementExecution):
                log, sent, ob=apply(kind,good,Geometry(-.018,-.010))
                self.assertEqual([e for e,_ in log],
                    ['joint_candidate_built','geometry_passed','applied_requires_existing_gates'])
                self.assertIn('generation_result=applied_requires_existing_gates',sent[0])
                self.assertIn('mode_epoch=3 query_stamp_ns=22 observation_token=',sent[0])
                self.assertEqual(ob['per_sensor_selected_sensor_id'],2)
                np.testing.assert_equal(ob['q_vis'],good['q_vis'])
                bad=copy.deepcopy(good)
                del bad['per_sensor_selected_sensor_id']
                self.assertFalse(certified_distinct_q(bad,[0.]*7))
                log,sent,_=apply(kind,bad,Geometry(-.018,-.010))
                self.assertEqual([e for e,_ in log],['contract_error'])
                self.assertIn('contract_error_field=per_sensor_selected_sensor_id',sent[0])
                self.assertIn('new_token=none',sent[0])

    def test_no_directions_no_gain_and_mixed_heads(self):
        self.assertEqual(classify_proposal({'per_sensor_hybrid':{'proposal_kind':'local_r1_direction','candidates':[]}})[0],'no_direction')
        d=proposal(-.02,-.02)
        self.assertEqual(classify_proposal(d)[0],'direction_no_progress')
        d['per_sensor_hybrid']['candidates'].append(dict(sensor_id=0,q=[0.]*7,start_margin_m=-.2,target_margin_m=-.1))
        self.assertEqual(classify_proposal(d)[0:4:3],('rejected_direction','selected_direction_no_progress'))
        d['per_sensor_selected_sensor_id']=True
        self.assertEqual(classify_proposal(d)[0],'contract_error')

    def test_accepted_view_and_hard_geometry(self):
        pose=proposal()
        pose['per_sensor_hybrid']={'accepted':True,'selected_q_vis':pose['q_vis'],'selected_sensor_id':2,
                                   'selected_joint_mask':[1.]*7,'selected_sensor_frame':'sensor','selected_rank':1}
        self.assertEqual(replacement_target(pose)[0]['kind'],'accepted_view')
        pose['per_sensor_hybrid']['accepted']=False
        self.assertEqual(classify_proposal(pose)[0],'rejected_view')
        candidate=replacement_target(proposal())[0]
        for g,reason in [(Geometry(-.3,-.10),'conservative_fov'),(Geometry(-.02,-.025),'selected_direction_no_progress'),
                         (Geometry(-.018,-.01,True),'external_occupied_occlusion'),
                         (Geometry(-.018,-.01,False,True),'primitive_self_occlusion')]:
            verdict=local_step_geometry(g,[[0,0,.4]],candidate,-.02)
            self.assertEqual(verdict['reject_reason'],reason)
            self.assertFalse(verdict['accepted'])


if __name__=='__main__':
    unittest.main()
