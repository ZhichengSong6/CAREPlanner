"""Retrospective measured-source stopping sweeps for previously unscored native runs."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round19_protocol import stage,W
from round19_calibration import candidate_paths
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from calibrate_tracking_envelope import displacements
from score_tracking_stops import joint_stream,event_window_ns
from slow_motion_attribution import messages
from actual_f2_stop_sweeps import owner_interval
from run_round8_regression import load,save,digest

def run(root):
 out=stage(root)/'r1';inventory=load(out/'native_brake_inventory.json');model=load(candidate_paths(out)[0]);g,solids=geometry(W/MODEL);rows=[];missing=[]
 for item in inventory['rows']:
  if item.get('acceleration')!=[.5]*7 or not item.get('uncovered'):continue
  tag=item['tag'];file=out/'extra_online'/ (tag+'.json')
  if file.exists():v=load(file);rows.extend(v['records']);missing.extend(v['missing']);continue
  record=[];unresolved=[]
  with ZipFile(item['archive']) as z:
   states=joint_stream(z,g.joints);t=np.array(sorted(states),np.int64);q=np.array([states[k][1] for k in t]);summary=sorted(((int(f.get('sample_ros_ns',a)),f) for a,f in messages(z,'tracker_summary') if 'sample_ros_ns' in f),key=lambda row:row[0])
  for e in item['uncovered']:
   at=event_window_ns(e);owner=e['execution_stamp_ns'];source=e.get('joint_stamp_ns',e.get('measured_stamp_ns'))
   settled=min((s for s,f in summary if s>=at and f.get('execution_state')=='STOPPED_HOLD' and int(f.get('execution_stamp_ns',0))==owner),default=None)
   replacement=min((s for s,f in summary if s>at and int(f.get('execution_stamp_ns',0)) not in (0,owner)),default=None)
   end,why=owner_interval(at,settled,replacement,int(t[-1]));select=(t>=source)&(t<=end) if source is not None else np.zeros(len(t),bool)
   if source is None or not select.any():unresolved.append(dict(decision_ns=at,reason='No exact latched source or measured owned interval'));continue
   if len(e.get('used_q',[]))==7 and len(e.get('used_dq',[]))==7:q0=np.array(e['used_q']);dq0=np.array(e['used_dq']);identity='actual native used_q/used_dq'
   elif source in states:q0,dq0=states[source][1:];identity='exact original joint header, never nearest-time substitution'
   else:unresolved.append(dict(decision_ns=at,reason='Missing actual latched state bytes'));continue
   poses=g.poses(list(model['links']),np.vstack((q0,q[select])))
   for l,tab in model['links'].items():
    v=float(abs(dq0)@np.array(tab['lever_m']));b=int(np.searchsorted(model['speed_upper_mps'],v));allowed=tab['s_m'][b] if b<len(tab['s_m']) and v<=tab['max_calibrated_speed_mps']+1e-12 else None
    T=poses[l];lo,hi=displacements(np.broadcast_to(T[0],T[1:].shape),T[1:],solids[l]);value=float(hi.max())
    record.append(dict(tag=tag,decision_ns=at,source_ns=int(source),link=l,speed_mps=v,bin=b,upper_m=value,lower_m=float(lo.max()),allowed_m=allowed,passed=allowed is not None and value<=allowed+1e-10,end_reason=why,end_ns=end,source_identity=identity,
      recorded_state_max_gap_ns=int(np.diff(t[select]).max()) if select.sum()>1 else 0,scope='Every available recorded measured state in the owned source-to-stop/replacement interval. Replaced/censored intervals do not prove a complete stop.'))
  v=dict(tag=tag,archive_sha256=digest(Path(item['archive'])),records=record,missing=unresolved);save(file,v);rows.extend(record);missing.extend(unresolved);print(tag,len(record),'pass',sum(x['passed'] for x in record),'missing',len(unresolved),flush=True)
 result=dict(records=rows,passed=sum(x['passed'] for x in rows),total=len(rows),missing=missing,all_available_originals_inventoried=True,table_sha256=digest(candidate_paths(out)[0]),table_refitted=False)
 save(out/'extra_online_summary.json',result);print('ADDITIONAL ONLINE',result['passed'],'/',result['total'],'missing',len(missing),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
