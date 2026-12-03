"""Production-node geometry controls for the diagnostic escape policy."""
import argparse,json,os,subprocess
from pathlib import Path
import numpy as np
from round21_protocol import stage,W
from run_round8_regression import STUDY,save
from round18_s0 import current_table
from compute_fixed_mount_mask import RobotGeometry,distance
from audit_mount_envelope import replay
from brake_start_trials import MODEL

def run(root):
 out=stage(root)/'tests/anti_trap';out.mkdir(parents=True,exist_ok=True);old,_=current_table(root);g=RobotGeometry(W/MODEL);tag='c630soldwlv3014e1'
 with np.load(root/STUDY/'612_round20/floor'/tag/(tag+'_physical.npz')) as z:q0=z['q'][-1].copy()
 from round15_ray_self import kinematic_frames
 fk=kinematic_frames(W/'src/arm_description/urdf/Arm.urdf')
 point=replay.COORDS[21409]
 def dd(q):
  pose=g.poses(['wrist_link3'],q[None])['wrist_link3'][0];values=[]
  for solid in g.geometry_by_link['wrist_link3']:
   transform=pose@solid['origin'];values.append(float(distance(solid,((point-transform[:3,3])@transform[:3,:3])[None])[0]))
  return min(values)
 h=1e-5;grad=np.array([(dd(q0+h*np.eye(7)[j])-dd(q0-h*np.eye(7)[j]))/(2*h) for j in range(7)]);step=grad/max(np.linalg.norm(grad),1e-12)*.00005
 grid=out/'grid.u8';state=np.ones(replay.N,np.uint8);state[21409]=0;state.tofile(grid)
 env=dict(os.environ,CARE_TRACKING_ENVELOPE_FILE=str(root/'.runtime_tmp'/tag/'baseline/fixed/runtime/tracking_envelope.json'))
 proc=subprocess.Popen([str(stage(root)/'xa/native/audit'),str(W/'src/arm_description/urdf/Arm.urdf'),str(W/MODEL),str(old)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env);rows=[]
 for name,sign,policy,terminal in [('baseline_approach',-1,False,False),('policy_approach',-1,True,False),('policy_retreat',1,True,False),('terminal_exemption',-1,True,True)]:
  q1=q0+sign*step;velocity=(q1-q0)/2.;goal=fk.poses(['EE_link'],q1[None])['EE_link'][0,:3,3].tolist() if terminal else [100.,100.,100.]
  message=dict(grid=str(grid),anti_trap=policy,goal_xyz=goal,knots=[dict(t=0.,q=q0.tolist(),v=velocity.tolist()),dict(t=2.,q=q1.tolist(),v=velocity.tolist())]);proc.stdin.write(json.dumps(message)+'\n');proc.stdin.flush();response=json.loads(proc.stdout.readline());rows.append(dict(name=name,d0_m=dd(q0),d1_m=dd(q1),**response))
 proc.stdin.close();proc.wait();expected=[True,False,True,True];passed=[r['pass'] for r in rows]==expected and rows[1]['result']=='anti_trap_approach';save(out/'result.json',dict(passed=passed,rows=rows,expected=expected));print('Native anti-trap controls',passed,[(r['name'],r['result']) for r in rows],flush=True)
 if not passed:raise ValueError('Native anti-trap policy control failed')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
