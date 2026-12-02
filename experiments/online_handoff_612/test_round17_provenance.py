import copy
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from route_provenance import record


class ProvenanceTest(unittest.TestCase):
    def test_switch_and_logger_failure_preserve_proposal(self):
        msg=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda:123),frame_id='route'),
                            points=[SimpleNamespace(positions=[1.,2.,3.])])
        route={'cost':1.,'direct_cost':2.,'identity':'token'}
        before=copy.deepcopy(msg.points[0].positions);events=[]
        for flag in ('false','true'):
            with patch.dict(os.environ,CARE_TASK_ATTEMPT_TRACE=flag):
                record(self,msg,route,events.append)
            self.assertEqual(msg.points[0].positions,before)
            self.assertEqual(route,{'cost':1.,'direct_cost':2.,'identity':'token'})
        self.assertEqual(len(events),1)
        def broken(_):raise RuntimeError('diagnostic sink failed')
        with patch.dict(os.environ,CARE_TASK_ATTEMPT_TRACE='true'):
            self.assertFalse(record(self,msg,route,broken))
        self.assertEqual(msg.points[0].positions,before)


if __name__=='__main__':unittest.main()
