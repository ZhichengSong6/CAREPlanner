import unittest
import numpy as np
from audit_mount_envelope import replay
from round14_bootstrap import packed
from round17_certificates import replay_steps


class ClosureCertificates(unittest.TestCase):
 def test_conditional_rays_persistent_occupancy_and_prior_mask(self):
    def bits(cells):
        a=np.zeros(replay.N,bool);a[cells]=True;return packed(a)
    prior=np.zeros(replay.N,bool);prior[[5,7,11]]=True
    mask=np.zeros(replay.N,bool);mask[7]=True
    arrays={'step0_near':np.array([5]),'step0_free':np.stack((bits([7,9]),bits([10]))),
        'step0_occupied':bits([11]),'step1_near':np.array([],int),'step1_free':bits([11])[None],
        'step1_occupied':bits([]),'step2_required':bits([7,9,10])}
    result=replay_steps(prior,['observation','observation','requirements'],arrays,mask)
    self.assertTrue(result['arrived']);self.assertTrue(result['known'][7]);self.assertFalse(result['known'][11])
    prior[5]=False
    self.assertFalse(replay_steps(prior,['observation','observation','requirements'],arrays,mask)['arrived'])

if __name__=='__main__':unittest.main()
