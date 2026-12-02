import numpy as np
from types import SimpleNamespace
from ray_prediction import predict

def run():
    points=np.array([[0.,0.,.6]])
    def indices(xyz):
        a=np.rint(np.asarray(xyz)/.05).astype(int)
        return a[:,0]*10000+a[:,1]*100+a[:,2]
    rig=SimpleNamespace(primitives=[],chains=[],sensors=[[]]);opts=dict(grid_indices=indices,no_return_free=True)
    baseline=predict(rig,np.zeros(7),points,[],**opts)
    assert baseline['no_return_ids']==[12]
    assert predict(rig,np.zeros(7),points,[],near_free=lambda xyz:np.zeros(len(xyz),bool),**opts) is None
    same=predict(rig,np.zeros(7),points,[],near_free=lambda xyz:np.ones(len(xyz),bool),**opts)
    assert same==baseline
    rig.primitives=[dict(type='sphere',geometry=SimpleNamespace(radius=.05),origin=np.eye(4))];rig.chains=[[]]
    self_supported=predict(rig,np.zeros(7),points,[],near_free=lambda xyz:np.zeros(len(xyz),bool),**opts)
    assert self_supported['no_return_ids']==[12]
    print('R19 prediction: native25mm target support, unknown-near reject, FREE/self near allow, unchanged unguarded result PASS')
if __name__=='__main__':run()
