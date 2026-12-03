import os
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch
import ray_prediction as rp

def indices(x):
    a=np.rint(np.asarray(x)/.05).astype(int)
    return a[:,0]*10000+a[:,1]*100+a[:,2]

def run():
    rig=SimpleNamespace(primitives=[],chains=[],sensors=[[]]);points=np.array([[0.,0.,.6]])
    options=dict(grid_indices=indices,no_return_free=True,near_free=lambda p:np.ones(len(p),bool))
    with patch.dict(os.environ,{'CARE_REPAIR_VIS_PARITY':'false'}):baseline=rp.predict(rig,np.zeros(7),points,[],**options)
    with patch.dict(os.environ,{'CARE_REPAIR_VIS_PARITY':'true','CARE_TOF_RENDER_NEAR':'.02'}):
        assert rp.predict(rig,np.zeros(7),points,[],**options)==baseline
        T=np.eye(4);T[2,3]=.10
        rig.primitives=[dict(type='sphere',geometry=SimpleNamespace(radius=.03),origin=T)];rig.chains=[[]]
        assert rp.predict(rig,np.zeros(7),points,[],**options) is None  # too-close finite never becomes no-return
        with patch.dict(os.environ,{'CARE_TOF_RENDER_NEAR':'.15'}):
            assert rp.predict(rig,np.zeros(7),points,[],**options) is not None  # reproduce old renderer's clipping
        rig.primitives=[];rig.chains=[];T=np.diag([1.,-1.,-1.,1.]);T[2,3]=.7
        with patch.object(rp,'fk_transform',return_value=T):
            assert rp.predict(rig,np.zeros(7),np.array([[0.,0.,0.]]),[],**options) is None
            valid=rp.predict(rig,np.zeros(7),np.array([[0.,0.,.4]]),[],**options)
            assert valid and valid['rays'][0]['background']=='rendered_ground_plane'
    print('R20 actual render clip/software minimum/ground/native25mm parity and disabled equivalence: PASS')

if __name__=='__main__':run()
