import copy
import json
import os
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
import rospy
from std_msgs.msg import String

from certified_handoff_groups import active_knots, grouped_parts, matches_registered_motion
from certified_path_runtime import Executor


def registered():
    # The actual tracker reconstructs positions and velocities from q,v knots.
    v = [0., 0., .1, 0., 0., 0., 0.]
    motion = []
    for i in range(12):
        start = .03 * i
        vs = [(v if i or j else [0.]*7) for j in range(4)]
        qs = [[0., 0., start + .01*j, 0., 0., 0., 0.] for j in range(4)]
        pts = [[j*.1,q,u,[0.]*7] for j,(q,u) in enumerate(zip(qs,vs))]
        pts += [[.5,[0.,0.,start+.04,0.,0.,0.,0.],[0.]*7,[0.]*7],
                [.65,[0.,0.,start+.04,0.,0.,0.,0.],[0.]*7,[0.]*7]]
        motion.append(dict(edge=0, index=i, prefix_s=.3, brake_end_s=.5,
                           final=i==11, points=pts))
    return dict(vertices=[[0.]*7,[0.,0.,1.,0.,0.,0.,0.]],envelope_sha256="envelope",segments=motion)


class CertifiedHandoffTest(unittest.TestCase):
    def test_subdivision_preserves_active_reference_and_full_tail(self):
        ref=registered()
        for minimum in (.55,.65):
            p=grouped_parts(ref["segments"],ref["vertices"],minimum,17)
            self.assertTrue(matches_registered_motion(ref,dict(ref,segments=p)))
            for i,part in enumerate(p):
                self.assertLessEqual(len(part["points"]),17)
                self.assertGreaterEqual(part["prefix_s"]+1.e-9,minimum)
                self.assertEqual(i,part["index"])
                self.assertGreater(part["points"][-1][0],part["brake_end_s"])
                self.assertTrue(np.allclose(part["points"][-1][2],0))
            changed=copy.deepcopy(p)
            changed[0]["points"][1][1][0]+=.001
            self.assertFalse(matches_registered_motion(ref,dict(ref,segments=changed)))
        with self.assertRaisesRegex(ValueError,"capacity"):
            grouped_parts(ref["segments"],ref["vertices"],2.,8)
        with self.assertRaises(ValueError):
            grouped_parts(ref["segments"],ref["vertices"],float("nan"),17)

    def test_record_flag_and_same_raw_cannot_resubmit_or_skip_recovery(self):
        def transitions(record, committed, pipeline=True):
            x=Executor.__new__(Executor)
            x.lock=threading.RLock()
            x.active=dict(last_raw=123, phase="waiting_for_review",step=0,token="abc",path_id="test",
                          desc=dict(curve_sha256="sha"),parts=[dict(prefix_s=.7,brake_end_s=.8,final=False)])
            x.events=Mock()
            def submit(session):
                session["phase"]="waiting_for_review"
                session["last_raw"]=124
            x.submit=Mock(side_effect=submit)
            x.invalidated=Mock(side_effect=lambda s,r:s.update(phase="wait_certified_hold"))
            with patch.dict(os.environ,CARE_CERTIFIED_HANDOFF_TRACE=str(record).lower(),
                            CARE_CERTIFIED_HANDOFF_PIPELINE=str(pipeline).lower()), \
                 patch("rospy.Time.now",return_value=rospy.Time(10)), patch("rospy.loginfo"):
                m=String(data="raw_candidate_stamp_ns=123 committed=%d execution_stamp_ns=55"%committed)
                x.verdict_cb(m)
                x.verdict_cb(m)
                return x.active["phase"],x.submit.call_count,x.invalidated.call_count
        for safe in (True,False):
            self.assertEqual(transitions(True,safe),transitions(False,safe))
        self.assertEqual(transitions(True,True),("waiting_for_review",1,0))
        self.assertEqual(transitions(True,False),("wait_certified_hold",0,1))
        self.assertEqual(transitions(False,True,False),("segment_ready",0,0))
