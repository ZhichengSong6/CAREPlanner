"""L1 and Z3 on actual ROS seconds; convert legacy Z5 evidence with true clock pairs."""
import argparse,json,re,sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from historical_liveness import goals,recorded_state_runs,intersection,subtract,union
from audit_final_failure_recovery import physical_hold,silent_coverage
from round11_dual_clock import ClockPairs
from score_round8_gates import command_ready,live_tracker
from compute_fixed_mount_mask import RobotGeometry
from slow_motion_attribution import messages,rows
from round18_protocol import stage
from run_round8_regression import load,save

class SimClock:
 def __init__(self,lo,hi):self.lo=lo/1e9;self.duration=(hi-lo)/1e9
 def bracket(self,t):
  a=np.clip(np.asarray(t)-self.lo,0,self.duration);return a,a
 def inner(self,a,b):return float(max(0,a-self.lo)),float(min(self.duration,b-self.lo))
 def outer(self,a,b):return self.inner(a,b)

def run(root,tag):
 sys.path.insert(0,str(root/'experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup'))
 out=stage(root);file=next(out.glob('*/metrics/'+tag+'/metrics.json'));m=load(file);folder=file.parents[2];c=m['clock'];lo=c['arm_clock_ns'];hi=lo+round(c['target_sim_duration_s']*1e9);clock=SimClock(lo,hi)
 rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';native=load(root/'.runtime_tmp'/tag/'baseline/runs'/(tag+'.json'))['result']['benchmark_window'];g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
 events=[];seen=set()
 for line in (out/'retained'/tag/'native_events.jsonl').open():
  event=json.loads(line);text=event['text'];match=re.match(r'\[(F1_\w+|TASK_DISPOSITION|REPLAN_LADDER|MONITOR_REFUSAL)\] (.*)',text)
  if not match:continue
  f=dict(v.split('=',1) for v in match.group(2).split() if '=' in v);t=int(f.get('ros_ns',event['header_ns']));key=(match.group(1),f.get('wall_ns'),text)
  if key in seen:continue
  seen.add(key)
  if lo<=t<=hi:events.append((t,match.group(1),f))
 events.sort(key=lambda x:x[0])
 with ZipFile(out/'retained'/tag/'native_original.zip') as z:
  tracker=[(int(f['sample_ros_ns'])/1e9,f) for t,f in messages(z,'tracker_summary')]
  held,maybe_held=recorded_state_runs(clock,*zip(*[(t,physical_hold(f['execution_state'],f['source'])) for t,f in tracker]),.5)
  no_owner,maybe_no_owner=recorded_state_runs(clock,*zip(*[(t,not live_tracker(f)) for t,f in tracker]),.5)
  hardware=[(int(r['field.header.stamp'])/1e9,command_ready(r)) for r in rows(z,'actuator_watchdog_state')]
  ready,maybe_ready=recorded_state_runs(clock,*zip(*hardware),.15,ros_freshness=True)
  outside,maybe_out,goal_info=goals(z,g,dict(native,start_ros_ns=lo,end_ros_ns=hi,start_ros_s=lo/1e9,end_ros_s=hi/1e9),clock)
  signatures=[(t/1e9-clock.lo,False) for t,f in messages(z,'candidate_admission_status') if lo<=t<=hi and f.get('committed')=='1']
 starts=[t/1e9-clock.lo for t,name,f in events if name=='F1_PLAN_STARTED'];named=[];terminal=[]
 for t,name,f in events:
  at=t/1e9-clock.lo
  if name=='REPLAN_LADDER' and f.get('state') not in ('','task_planning'):named.append((at,True))
  if name=='MONITOR_REFUSAL' and f.get('action')=='start_refused_hold':named.append((at,True))
  if name=='TASK_DISPOSITION' and f.get('stage')=='intent':
   is_terminal=f.get('state','').startswith('task_terminal_');terminal.append((at,is_terminal))
   named.append((at,is_terminal or f.get('state') in ('task_continue_known_space','task_terminal_blocked_unobservable','task_terminal_software_fault')))
 def spans(values):
  active=False;start=0.;r=[]
  for t,yes in sorted(values):
   if yes and not active:start=t;active=True
   elif not yes and active:r.append((start,t));active=False
  if active:r.append((start,clock.duration))
  return union(r)
 terminals=spans(terminal)
 low,high=silent_coverage(clock,starts,terminals,intersection(intersection(held,ready),outside),intersection(intersection(maybe_held,maybe_ready),maybe_out))
 z3_low=subtract(intersection(intersection(no_owner,ready),outside),spans(named+signatures))
 z3_high=subtract(intersection(intersection(maybe_no_owner,maybe_ready),maybe_out),spans(named+signatures))
 pairs=ClockPairs.load(folder/'timing'/tag/'clock_pairs.csv');origin=round(native['start_monotonic_s']*1e9);z5=[]
 for r in m['Z5']['rows']:
  a,b=r['at_wall_s']
  try:
   start_lo=pairs.sim_bounds_ns(origin+round(a*1e9))[0];start_hi=pairs.sim_bounds_ns(origin+round(b*1e9))[1];delays={}
   applied=r.get('applied');held_name=r.get('held_name')
   if applied and applied.get('t_ns'):
    delays['owned_nonzero']=[max(0,(applied['t_ns']-start_hi)/1e9),max(0,(applied['t_ns']-start_lo)/1e9)]
   if held_name:
    l,u=held_name['delay_lower_s'],held_name['delay_upper_s']
    if l==u==0:delays['named']=[0.,0.]
    else:
     elo=pairs.sim_bounds_ns(origin+round((a+l)*1e9))[0];ehi=pairs.sim_bounds_ns(origin+round((b+u)*1e9))[1];delays['named']=[max(0,(elo-start_hi)/1e9),max(0,(ehi-start_lo)/1e9)]
   z5.append(dict(raw=r.get('raw'),scope=r['scope'],sim_delays_s=delays,within_1_sim_s=any(v[1]<=1 for v in delays.values())))
  except ValueError:z5.append(dict(raw=r.get('raw'),scope=r['scope'],unresolved='Outside actual clock pairs',within_1_sim_s=False))
 native_samples=[f for t,name,f in events if name=='F1_LIVENESS']
 result=dict(tag=tag,clock='simulation',L1_confirmed_sim_s=sum(b-a for a,b in low),L1_possible_sim_s=sum(b-a for a,b in high),L1_confirmed_spans=low,L1_possible_spans=high,
   L1_native_silent_samples=sum(f.get('silent')=='1' for f in native_samples),L1_native_samples=len(native_samples),
   Z3_confirmed=sum(b-a>=1 for a,b in z3_low),Z3_possible=sum(b-a>=1 for a,b in z3_high),Z3_confirmed_spans=z3_low,
   Z5_total=len(z5),Z5_within_1_sim_s=sum(r['within_1_sim_s'] for r in z5),Z5_rows=z5,L2=m['L2_simulation'],
   scope='Simulation-time fresh positive/negative sample bounds; no wall1s/2s threshold substituted. Z5 uses true paired wall->ROS bounds for existing identity-bound applied/name receipts.')
 save(out/'sim_liveness'/(tag+'.json'),result);print(tag,'L1',result['L1_confirmed_sim_s'],result['L1_possible_sim_s'],'Z3',result['Z3_confirmed'],'Z5',result['Z5_within_1_sim_s'],'/',len(z5),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
