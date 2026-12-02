"""Apply the same stagnation definition to actual new task attempts, never queued proposals."""
import argparse,csv,gzip
from pathlib import Path
from zipfile import ZipFile
from bisect import bisect_right
from collections import Counter
from round18_protocol import stage
from round18_liveness import label
from slow_motion_attribution import messages
from run_round8_regression import load,save

def run(root,tag):
 out=stage(root);ta=load(out/'ta'/(tag+'.json'));cycles=sorted([r for r in ta['cycles'] if 'start_ns' in r],key=lambda r:r['start_ns']);starts=[r['start_ns'] for r in cycles]
 tasks=[r for r in cycles if r.get('generated_reference') or (r.get('selection',{}).get('repair')=='0' and r.get('selection',{}).get('probe')=='0')];task_starts=[r['start_ns'] for r in tasks]
 with ZipFile(out/'retained'/tag/'native_original.zip') as z:regimes=list(messages(z,'regime_summary'));audits=list(messages(z,'candidate_vbc_summary'))
 rt=[t for t,f in regimes];rows=list(csv.DictReader(gzip.open(out/'ledger'/tag/'ticks.csv.gz','rt')));groups=[];current=[]
 for tick in rows:
  if current and int(tick['start_ros_ns'])>int(current[-1]['end_ros_ns'])+1000:groups.append(current);current=[]
  current.append(tick)
 if current:groups.append(current)
 episodes=[];totals=Counter();unknown=0.;missing_boundary=0.;max_runs=Counter();h_reasons=Counter()
 for ticks in groups:
  duration=(int(ticks[-1]['end_ros_ns'])-int(ticks[0]['start_ros_ns']))/1e9
  if duration<2:continue
  book=Counter();trace=[];last=None;run_s=0.
  for tick in ticks:
   t=int(tick['measurement_ros_ns']);i=bisect_right(starts,t)-1;c=cycles[i] if i>=0 else None;ti=bisect_right(task_starts,t)-1;a=tasks[ti] if ti>=0 else None;ri=bisect_right(rt,t)-1
   mode=regimes[ri][1].get('mode',regimes[ri][1].get('state')) if ri>=0 else None
   code,why=label(tick,c,a,mode);dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9
   if code==last:run_s+=dt
   else:
    if last is not None:max_runs[last]=max(max_runs[last],run_s)
    last=code;run_s=dt
   if code=='h':
    unknown+=dt;h_reasons[why]+=dt
    if 'unavailable' in why or why.startswith('recorded '):missing_boundary+=dt
   book[code]+=dt
   if not trace or trace[-1]['code']!=code or trace[-1]['why']!=why or trace[-1]['plan']!=(c.get('plan') if c else None):
    trace.append(dict(at_ns=t,code=code,why=why,plan=c.get('plan') if c else None,
       selection=c.get('selection') if c else None,summary=c.get('latest_summary') if c else None,
       scp_end=c.get('scp_end_records') if c else None,hard_qp=c.get('hard_qp_certificates') if c else None))
  if last is not None:max_runs[last]=max(max_runs[last],run_s)
  totals.update(book);episodes.append(dict(start_ns=int(ticks[0]['start_ros_ns']),end_ns=int(ticks[-1]['end_ros_ns']),seconds=duration,seconds_by_cause=dict(book),timeline=trace))
 result=dict(tag=tag,stagnation_s=sum(totals.values()),seconds_by_cause={k:totals[k] for k in 'abcdefgh'},max_continuous_by_cause_s=dict(max_runs),
  h_seconds_needing_specific_code_explanation=unknown,unidentified_fraction_upper=unknown/max(1e-12,sum(totals.values())),episodes=episodes,
  explicitly_recorded_h_reasons_s=dict(h_reasons),missing_exact_boundary_s=missing_boundary,
  missing_exact_boundary_fraction=missing_boundary/max(1e-12,sum(totals.values())),
  gate_1=max(max_runs['a'],max_runs['b'])<=1.5,
  gate_2=all(not (e['seconds']>5 and any(e['seconds_by_cause'].get(k,0)>0 for k in 'abh')) for e in episodes),
  task_reference_attempt_definition='Actual normal-task plan start or TA_REFERENCE generation marker; a queued watchdog request alone never erases a/b stagnation. h is explicitly retained until its code-level cause is available.')
 save(out/'lv/online'/(tag+'.json'),result);print(tag,result['seconds_by_cause'],result['gate_1'],result['gate_2'],flush=True);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
