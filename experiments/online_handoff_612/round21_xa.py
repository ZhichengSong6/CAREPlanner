"""Replay exact recorded maps/optimized paths through the production margin function."""
import argparse,csv,io,json,subprocess,os
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
import numpy as np
from round21_protocol import stage,W,enabled
from run_round8_regression import STUDY,load,save,digest
from round18_s0 import current_table
from round20_impact import at
from brake_start_trials import MODEL

def states(archive):
 with ZipFile(archive) as z:
  rows=csv.DictReader(io.TextIOWrapper(z.open('run/joint_states.csv')));out={}
  for r in rows:
   out[int(r['field.header.stamp'])]=([float(r['field.position'+str(j)]) for j in range(7)],[float(r['field.velocity'+str(j)]) for j in range(7)])
 return out

def replay(root,tag):
 enabled('CARE_ROUND21_OFFLINE');src=root/STUDY/'612_round20';out=stage(root)/'xa'/tag;out.mkdir(parents=True,exist_ok=True)
 from compute_fixed_mount_mask import RobotGeometry,distance
 from audit_mount_envelope import replay as voxels
 geom=RobotGeometry(W/MODEL)
 oldpath,table=current_table(root);binary=stage(root)/'xa/native/audit';model=W/MODEL
 env=dict(os.environ,CARE_TRACKING_ENVELOPE_FILE=str(root/'.runtime_tmp'/tag/'baseline/fixed/runtime/tracking_envelope.json'))
 proc=subprocess.Popen([str(binary),str(W/'src/arm_description/urdf/Arm.urdf'),str(model),str(oldpath)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
 ledger=load(src/'xr/ledger'/(tag+'.json'));joint=states(src/'retained'/tag/'native_original.zip')
 with np.load(src/'cache'/(tag+'_grids.npz')) as z:maps={k:z[k].copy() for k in z.files}
 paths=np.load(src/'xr/audit_inputs'/(tag+'.npz'));rows=[]
 for index,event in enumerate(ledger['stop_events']):
  if event['kind'] not in ('precommit_audit','execution_audit'):continue
  f=event['fields'];r=dict(index=index,kind=event['kind'],relative_s=event['relative_s'],fields=f,classification=None,classification_evidence=[],T1A=None)
  failure=f.get('failure_kind','none');unified=f.get('unified_check');native=None
  if unified=='state_evidence':
   check=int(f.get('native_state_check_ns',0));gs=int(f.get('native_grid_stamp_ns',0));js=int(f.get('native_joint_stamp_ns',0))
   reason='grid_future' if gs>check else 'grid_too_old' if check-gs>100000000 else 'joint_state_future' if js>check else 'joint_state_too_old' if check-js>50000000 else 'unresolved'
   r.update(classification='b',classification_evidence=['Production freshness/state gate is absent from geometric T1; timestamp arithmetic is independently replayed.'],T1A=dict(pass_=reason=='unresolved',result=reason),verdict_agrees=reason!='unresolved',timestamp_inputs=dict(check_ns=check,grid_ns=gs,joint_ns=js))
  elif failure=='unified_map_stamp_stale':
   from unified_verification import UnifiedVerification
   arm=load(next(src.glob('*/metrics/'+tag+'/metrics.json')))['clock']['arm_clock_ns'];now=arm+round(event['relative_s']*1e9)
   reason=UnifiedVerification.map_issue(f,now)
   r.update(classification='e',classification_evidence=['Production map_issue called with exact recorded event and map timestamps.'],T1A=dict(pass_=not bool(reason),result=reason),verdict_agrees=reason==failure,timestamp_inputs=dict(check_ns=now,grid_ns=int(f.get('map_stamp_ns',0))))
  elif event['kind']=='execution_audit' and f.get('native_state_subcondition')=='measured_frame_check':
   stamp=int(f.get('map_stamp_ns',0));version=int(f.get('map_version',0));hit=np.flatnonzero((maps['stamps']==stamp)&(maps['source_versions']==version));jm=int(f.get('native_joint_stamp_ns',0))
   if len(hit)!=1 or jm not in joint:r['missing']='Exact measured-frame map/state input not present'
   else:
    grid=out/'active_grid.u8';maps['states'][hit[0]].astype('u1').tofile(grid);q,v=joint[jm]
    msg=dict(grid=str(grid),measured_check=True,measured_q=q,measured_v=v,knots=[dict(t=0.,q=q,v=v)])
    proc.stdin.write(json.dumps(msg)+'\n');proc.stdin.flush();native=json.loads(proc.stdout.readline());r.update(T1A=native,classification='b',classification_evidence=['Production measured-state stopping test precedes reference path test and is absent from T1.'],verdict_agrees=not native['pass'])
  elif event['kind']=='precommit_audit':
   key=str(f.get('audited_trajectory_stamp_ns','0'));stamp=int(f.get('map_stamp_ns',0));version=int(f.get('map_version',0));hit=np.flatnonzero((maps['stamps']==stamp)&(maps['source_versions']==version))
   if key not in paths or len(hit)!=1:r['missing']='Exact map version or optimized path not present'
   else:
    a=paths[key];grid=out/'active_grid.u8';maps['states'][hit[0]].astype('u1').tofile(grid)
    msg=dict(grid=str(grid),knots=[dict(t=float(x[0]),q=x[1:8].tolist(),v=x[8:15].tolist()) for x in a]);jm=int(f.get('native_joint_stamp_ns',0))
    if jm in joint:msg.update(measured_check=True,measured_q=joint[jm][0],measured_v=joint[jm][1])
    else:r['measured_input_missing_ns']=jm
    proc.stdin.write(json.dumps(msg)+'\n');proc.stdin.flush();reply=proc.stdout.readline()
    if not reply:raise RuntimeError('Native audit stopped: '+str(proc.poll()))
    native=json.loads(reply);r['T1A']=native;r['verdict_agrees']=native['pass']==(unified=='pass')
    if native['link'] in table['links']:
     k=int(np.argmin(abs(a[:,0]-native['phase_s'])));speed=float(abs(a[k,8:15])@np.array(table['links'][native['link']]['lever_m']));t=at(table,native['link'],speed)
     r['T1_point']=dict(link=native['link'],q=a[k,1:8].tolist(),speed_proxy_mps=speed,speed_definition='sum global per-joint material lever times absolute nodal velocity',**t)
     point=voxels.COORDS[native['cell']];pose=geom.poses([native['link']],a[k:k+1,1:8])[native['link']][0];dd=[]
     for solid in geom.geometry_by_link[native['link']]:
      transform=pose@solid['origin'];local=(point-transform[:3,3])@transform[:3,:3];dd.append(float(distance(solid,local.reshape(1,3))[0]))
     r['T1_point'].update(cell=native['cell'],d_m=min(dd))
     r['T1A_lookup']=at(table,native['link'],native.get('speed_proxy_mps',0.))
     r['T1A_speed_definition']='Per-joint maximum of both ends of each continuous polynomial derivative interval, then same material lever proxy; swept-body distance lower bound; measured-state stop gate first.'
     r.update(classification='b',classification_evidence=['T1 used individual configuration distances; production uses complete interval swept-body lower bounds and measured stopping gate.'])
     if t.get('node')!=r['T1A_lookup'].get('node'):
      r['classification']='c';r['classification_evidence'].append('Continuous-interval derivative enclosure crosses a right-closed speed bin relative to the logged nodal lookup.')
    elif unified=='pass':r.update(classification='b',classification_evidence=['Refusal occurs after a passing margin audit; final admission/freshness transaction, not a geometric T1 row.'])
  if r['classification'] is None:r.update(classification='f',classification_evidence=[r.get('missing','Unresolved production input/gate')])
  rows.append(r);save(out/'events.json',rows)
 proc.stdin.close();proc.wait();paths.close()
 summary=dict(tag=tag,events=len(rows),classes=dict(Counter(r['classification'] for r in rows)),native_replayed=sum(r.get('T1A',{}).get('result') in ('pass','path_tracking_clearance','path_stop_clearance','measured_frame_check') for r in rows),verdict_comparable=sum('verdict_agrees' in r for r in rows),verdict_agreed=sum(r.get('verdict_agrees',False) for r in rows),unresolved=[r['index'] for r in rows if r['classification']=='f'],mismatches=[r['index'] for r in rows if r.get('verdict_agrees') is False],scope='Replay auditUnifiedReference and measured-frame gate with exact map version. Freshness gates are replayed from recorded immutable timestamps, not converted into synthetic geometric witnesses.',binary_sha256=digest(binary))
 save(out/'summary.json',summary);print(json.dumps(summary),flush=True);return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--tag',required=True);a=p.parse_args();replay(a.root,a.tag)
