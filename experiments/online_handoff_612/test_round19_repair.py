"""Meaningful clock and proposal-only invariants, without ROS or CUDA."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/care_visibility_cdf/scripts'))
from lv2_repair import ViewMemory,enabled
import numpy as np

def run():
    os.environ.pop('CARE_LIVENESS_FIX_V2',None);assert not enabled()
    m=ViewMemory();k=m.identity(np.zeros(7),np.array([[.1,.2,.3]]))
    assert m.reached(k,0.,[],True) is None
    assert m.reached(k,1.99,[],True) is None
    assert m.reached(k,2.,[],True)=='stalled'
    assert not m.allowed(k,11.999) and m.allowed(k,12.)
    assert m.reached(k,12.,[0],True)=='progress'
    assert m.reached(k,13.,[0],False) is None
    assert m.reached(k,14.,[0],True) is None
    assert m.reached(k,16.,[0],True)=='stalled'
    other=m.identity(np.ones(7)*.02,np.array([[.1,.2,.3]]));assert m.allowed(other,16.)
    print('R19 view arrival, actual new FREE, blacklist and default-off: PASS')
if __name__=='__main__':run()
