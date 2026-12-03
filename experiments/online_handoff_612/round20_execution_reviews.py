"""Classify native execution reviews and retain applied-command evidence."""
import argparse,math
from bisect import bisect_right
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
from round20_protocol import stage
from run_round8_regression import load,save
from slow_motion_attribution import messages
from round15_execution_negatives import commands,legacy_publications,classify

def run(root,tag):
 out=stage(root);m=load(next(out.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9);legacy=m['registered']['pipeline']=='phase_e'
 with ZipFile(out/'retained'/tag/'native_original.zip') as z:
  applied=legacy_publications(z) if legacy else commands(z);owners=defaultdict(set)
  for _,r in messages(z,'execution_audit_identity'):owners[r.get('audit_trajectory_stamp_ns')].add(int(r.get('execution_stamp_ns',0)))
  tracker=list(messages(z,'tracker_summary'));tt=[t for t,f in tracker];rows=[];counts=Counter()
  for at,f in messages(z,'execution_vbc_summary'):
   if not lo<=at<=hi:continue
   try:prediction=float(f.get('unified_predicted_min_m','nan'))
   except ValueError:prediction=math.nan
   negative=(prediction<.005 or f.get('has_violation')=='1' or f.get('success')=='0' or f.get('unified_check') not in (None,'pass'))
   if not negative:continue
   condition=f.get('native_state_subcondition',f.get('unified_check',f.get('reason','unknown')))
   category='predicted_below_h' if prediction<.005 else 'inside_r_above_h' if f.get('unified_check')=='tracking_clearance' else classify(condition)
   audit=f.get('trajectory_stamp_ns');belonging=owners.get(audit,set());i=bisect_right(tt,at)-1;running=tracker[i][1].get('execution_stamp_ns') if i>=0 else None
   following=[c for c in applied if at<c['command_ns']<=hi and c['owner'] in belonging and c['requested_max_rad_s']>1e-6]
   types=Counter((c['state'],c['source']) for c in following);nominal=[c for c in following if c['state']=='EXECUTING' and c['source']=='active_trajectory' and (c['applied_max_rad_s'] is None or c['applied_max_rad_s']>1e-6)]
   row=dict(ros_ns=at,relative_s=(at-lo)/1e9,audit=audit,owners=sorted(belonging),phase='running' if running in {str(o) for o in belonging} else 'queued_or_unjoined',category=category,
    condition=condition,predicted_m=prediction if math.isfinite(prediction) else None,map_stamp_ns=f.get('map_stamp_ns'),map_version=f.get('map_version'),native=f,
    following_nonzero_types=[dict(state=k[0],source=k[1],count=v) for k,v in types.items()],nominal_after_negative=nominal)
   rows.append(row);counts[category]+=1
 faults=[r for r in rows if r['category']=='predicted_below_h' and r['nominal_after_negative']]
 result=dict(tag=tag,counts=dict(counts),negative_callbacks=len(rows),unique_audits=len({r['audit'] for r in rows}),rows=rows,global_stop=bool(faults),
  scope='Native task-clock callbacks; running/queued uses recorded owner identity. Controlled STOPPING/stopping_hold is permitted. Frozen publications do not prove actuator receiver application.')
 save(out/'s3/classified'/(tag+'.json'),result)
 if faults:save(out/'online_stop.json',dict(tag=tag,reason='predicted<h then continued nominal actuator command',events=faults))
 print(tag,'execution reviews',dict(counts),'global_stop',bool(faults),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for tag in a.tags:run(a.workspace,tag)
