"""Real native-filter agreement, finite gradients, and zero checkpoint loads."""
import json,os,sys,xml.etree.ElementTree as ET
import numpy as np
import torch
from round24_common import *
sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
os.environ.update(CARE_AV_ANALYTIC_SCORE='true',CARE_VISCDF_AUDIT_LOG='false',CARE_VISIBILITY_BACKEND='r1',
    CARE_BACKEND_AUDIT_FILE=str(OUT/'checks/AVA_score_source.jsonl'),ROS_PACKAGE_PATH=str(WORKTREE/'src')+':/opt/ros/noetic/share')
(OUT/'checks').mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2);torch.set_num_interop_threads(1)
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
robot=ET.parse(F0_SOURCE/'src/arm_description/urdf/Arm.urdf');by={j.get('name'):j for j in robot.findall('joint')}
limits=np.array([[float(by[n].find('limit').get(k)) for k in ('lower','upper')] for n in JOINTS])
def forbidden(*a,**k):raise RuntimeError('AV-A attempted a neural checkpoint load')
torch.load=forbidden
runtime=PerSensorVisibilityRuntime(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),
    str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
    torch.device('cpu'),limits[:,0],limits[:,1],allow_nominal_proposals=True)
full=runtime.model.full_model;rng=np.random.default_rng(2026120524);rows=[]
for i in range(96):
    q=rng.uniform(limits[:,0],limits[:,1]);p=rng.uniform([-.95,-.95,0],[.95,.95,1.15]);sid=i%8
    x=torch.tensor(np.r_[p,q][None],dtype=torch.float32,requires_grad=True)
    value=full.forward_sensor(x,sid);grad=torch.autograd.grad(value.sum(),x)[0]
    expected=runtime._candidate_geometry(x.detach().numpy()[0,:3][None],x.detach().numpy()[0,3:],sid)
    rows.append(dict(sensor=sid,score=float(value[0]),native_accept=expected['accepted'],
        sign_equal=bool((value[0].item()>=0)==expected['accepted']),finite_gradient=bool(torch.isfinite(grad).all())))
# Include actual accepted historical candidate poses, not only overwhelmingly invisible random pairs.
for path in sorted((OUT/'VA/obligation_traces').glob('*/c46*.json'))[:32]:
    data=json.loads(path.read_text());sid=int(data.get('per_sensor_selected_sensor_id',-1))
    if sid<0:continue
    q=np.array(data['q_vis']);p=np.array(data['active_set_points_xyz'])[:1]
    x=torch.tensor(np.column_stack((p,np.repeat(q[None],len(p),axis=0))),dtype=torch.float32,requires_grad=True)
    value=full.forward_sensor(x,sid);grad=torch.autograd.grad(value.sum(),x)[0]
    expected=runtime._candidate_geometry(x.detach().numpy()[:,:3],x.detach().numpy()[0,3:],sid)
    rows.append(dict(sensor=sid,score=float(value[0]),native_accept=expected['accepted'],
        sign_equal=bool((value[0].item()>=0)==expected['accepted']),finite_gradient=bool(torch.isfinite(grad).all())))
result=dict(passed=all(r['sign_equal'] and r['finite_gradient'] for r in rows),pairs=len(rows),
    neural_loads=0,checkpoint_load_trap=True,rows=rows,native_positive=sum(r['native_accept'] for r in rows),
    scope='Same F0 native FOV and zero-padding primitive LOS; external known-occupied filter remains its unchanged runtime callback. This is not a task or rehearsal result.')
save(OUT/'checks/AVA_score.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
if not result['passed']:raise RuntimeError('Analytic scoring differs from native filtering')
