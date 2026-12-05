"""Preserve the exact frozen layout/RRT random stream across interruption."""
import json,unittest
import numpy as np
from generate_scenes import rng_record,restore_rng

class RandomStateCheckpoint(unittest.TestCase):
    def test_resume_keeps_uniform_discrete_and_cached_gaussian_draws(self):
        original=np.random.RandomState(20261204)
        original.normal(size=3) # Leave a cached Gaussian in MT19937 state.
        wire=json.dumps(rng_record(original));resumed=np.random.RandomState(0)
        restore_rng(resumed,json.loads(wire))
        np.testing.assert_array_equal(original.uniform(size=(4,6)),resumed.uniform(size=(4,6)))
        np.testing.assert_array_equal(original.randint(0,300,size=40),resumed.randint(0,300,size=40))
        np.testing.assert_array_equal(original.normal(size=21),resumed.normal(size=21))

if __name__=='__main__':unittest.main()
