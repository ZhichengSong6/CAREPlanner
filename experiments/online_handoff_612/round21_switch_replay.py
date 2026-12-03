"""Paired native decision replay of retained R20 LV1 admission inputs."""
import argparse,json,subprocess,os
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import numpy as np
from round21_protocol import stage,W
from run_round8_regression import STUDY,load,save,digest
from round18_s0 import current_table
from round21_xa import states
from slow_motion_solves import trajectories
from slow_motion_attribution import messages
from brake_start_trials import MODEL

def run(root):
 src=root/STUDY/'612_round20';out=stage(root)/'switch_replay';out.mkdir(exist_ok=True);tag='c630soldwlv3014e1';old,_=current_table(root)
 with np.load(src/'cache'/(tag+'_grids.npz')) as z:maps={k:z[k].copy() for k in z.files}
 archive=src/'retained'/tag/'native_original.zip';measured=states(archive)
 with ZipFile(archive) as z:paths=trajectories(z,'audited_candidate_trajectory');events=list(messages(z,'verification_outcome'))
 env=dict(os.environ,CARE_DIAGNOSTIC_RUN='true',CARE_TRACKING_ENVELOPE_FILE=str(root/'.runtime_tmp'/tag/'baseline/fixed/runtime/tracking_envelope.json'))
 for flag in ('CARE_REPLAY_AUDIT_RETIME','CARE_QP_FEAS_FIX','CARE_ANTI_TRAP','CARE_GLOBAL_VIEW_SEARCH'):env[flag]='false'
 binaries=[stage(root)/'xa/baseline/audit',stage(root)/'xa/native/audit'];processes=[subprocess.Popen([str(b),str(W/'src/arm_description/urdf/Arm.urdf'),str(W/MODEL),str(old)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env) for b in binaries]
 rows=[];missing=[]
 for n,(at,f) in enumerate(events):
  stamp=int(f.get('audited_trajectory_stamp_ns',0));gs=int(f.get('map_stamp_ns',0));version=int(f.get('map_version',0));hit=np.flatnonzero((maps['stamps']==gs)&(maps['source_versions']==version));jm=int(f.get('native_joint_stamp_ns',0))
  if stamp not in paths or len(hit)!=1:
   missing.append(dict(index=n,stamp_ns=stamp,reason='No path or exact native map input; upstream GCDF/expiry gates are outside this path-audit replay'));continue
  a=paths[stamp];grid=out/'active_grid.u8';maps['states'][hit[0]].astype('u1').tofile(grid);msg=dict(grid=str(grid),knots=[dict(t=float(p[-1])*1e-9,q=p[:7].tolist(),v=p[7:14].tolist()) for p in a])
  if jm in measured:msg.update(measured_check=True,measured_q=measured[jm][0],measured_v=measured[jm][1])
  result=[]
  for proc in processes:
   proc.stdin.write(json.dumps(msg)+'\n');proc.stdin.flush();line=proc.stdout.readline()
   if not line:raise RuntimeError('Native pair stopped')
   result.append(json.loads(line))
  fields=('result','pass','link','cell','phase_s','d_m','predicted_m','r_m');equal=all(result[0][k]==result[1][k] for k in fields)
  rows.append(dict(index=n,audit_stamp_ns=stamp,map_stamp_ns=gs,map_version=version,exact_measured_input=jm in measured,baseline=result[0],candidate=result[1],equal=equal))
 for proc in processes:proc.stdin.close();proc.wait()
 report=dict(tag=tag,native_path_decisions=len(rows),identical=sum(r['equal'] for r in rows),missing=missing,rows=rows,binary_sha256=[digest(b) for b in binaries],scope='Production path/physical-state margin decision replay only. This does not substitute for full planner/request/viewpoint decision replay or missing upstream GCDF transaction inputs.',full_pipeline_claim=False)
 save(out/'native_path_decisions.json',report);print('LV1 native path decisions',len(rows),'identical',report['identical'],'other gates',len(missing),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
