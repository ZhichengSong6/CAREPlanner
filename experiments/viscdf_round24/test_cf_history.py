"""A fresh state must not discard a still-pending earlier issued speed."""
import unittest
from types import SimpleNamespace
import numpy as np
from cf_tb1 import ordered_history
from cf_history import install
from tb1_motion import Motion

class PendingCommands(unittest.TestCase):
    def test_pending_speed_survives_without_changing_state_projection(self):
        t=np.arange(0,31_000_000,10_000_000,dtype=np.int64);v=np.zeros((4,7));v[1,0]=1.
        legacy=ordered_history(t,v,29_000_000)
        reader=SimpleNamespace(ordered_history=ordered_history);install(reader)
        full=reader.ordered_history(t,v,29_000_000)
        self.assertEqual(legacy[0].tolist(),[20_000_000,30_000_000])
        self.assertEqual(full[0].tolist(),t.tolist())
        self.assertEqual(float(abs(full[1]).max()),1.)
        self.assertEqual(float(abs(legacy[1]).max()),0.)
        # Retaining the issued chain changes the M pending-bin evidence,
        # while the canonical state-age integration remains bitwise identical.
        m=Motion();args=(np.zeros(7),np.zeros(7),29_000_000,30_000_000)
        a=m.predict(*args,*legacy,latency_ns=21_000_000);b=m.predict(*args,*full,latency_ns=21_000_000)
        for key in('times_ns','q','command'):np.testing.assert_array_equal(a[key],b[key])

if __name__=='__main__':unittest.main()
