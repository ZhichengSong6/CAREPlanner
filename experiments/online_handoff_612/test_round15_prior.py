import numpy as np
from unittest import TestCase
from unittest.mock import patch
from round15_bootstrap import PriorRetainingModel


class PriorSensorMask(TestCase):
    def test_existing_mask_prior_survives_but_sensor_never_adds_mask(self):
        model=object.__new__(PriorRetainingModel)
        model.mask=np.array([True,True,False,False])
        known=np.array([1,0,0,0],np.uint8)
        observed=np.array([True,True,True,True]);occupied=np.array([False,False,False,True])
        with patch('round14_bootstrap.Model.observe',return_value=(observed,occupied,np.zeros(3))):
            free,occ,_=model.observe(np.zeros(7),known)
        merged=(known.astype(bool)|free)&~occ
        self.assertEqual(merged.tolist(),[True,False,True,False])
        self.assertFalse(free[model.mask].any())
