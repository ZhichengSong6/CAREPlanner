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
    # Exercise the deployed proposal entry, not only a predictor with test IDs.
    # The old runtime path_seed_geometry imports an incompatible offline bag reader.
    import builtins,sys
    from lv2_repair import RepairRuntime,ViewMemory
    record=(0.,np.array([-.95,-.95,0.]),.05,np.ones((39,39,24),np.uint8))
    runtime=RepairRuntime.__new__(RepairRuntime)
    runtime.node=SimpleNamespace(_per_sensor_runtime=SimpleNamespace(primitives=[],collision_chains=[],sensor_chains=[[]]))
    runtime.memory=ViewMemory();runtime.snapshot=lambda now:record
    original_import=builtins.__import__;old_rospy=sys.modules.get('rospy')
    sys.modules['rospy']=SimpleNamespace(Time=SimpleNamespace(now=lambda:SimpleNamespace(to_sec=lambda:0.)))
    def clean_import(name,*args,**kwargs):
        if name in ('path_seed_geometry','rosbag'):raise AssertionError('Online prediction imported offline bag code')
        return original_import(name,*args,**kwargs)
    try:
        builtins.__import__=clean_import
        reply=runtime.proposal(np.zeros(7),points)
        assert reply['accepted'] and reply['observable_ids']
    finally:
        builtins.__import__=original_import
        if old_rospy is None:sys.modules.pop('rospy',None)
        else:sys.modules['rospy']=old_rospy
    print('R19 prediction: native25mm target support, unknown-near reject, FREE/self near allow, unchanged unguarded result PASS')
if __name__=='__main__':run()
