"""Observed replay coefficients, hold-cell evidence and category-7 timing."""
import argparse,csv,gzip,json
from collections import Counter,defaultdict
from bisect import bisect_right
from pathlib import Path
import numpy as np
from round21_protocol import stage
from run_round8_regression import load,save

def run(root,tag):
 out=stage(root);ledger=load(out/'xr/ledger'/(tag+'.json'));mf=load(out/'mf'/(tag+'.json'));m=load(next(out.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+120000000000
 events=[json.loads(l) for l in (out/'xr/events'/(tag+'.jsonl')).open()];events=[e for e in events if lo<=e['ros_ns']<=hi]
 commits=[e for e in events if e['event']=='audit_result' and e['fields'].get('committed')=='1'];coefs=Counter(str(e.get('coefficient',1.)) for e in commits)
 offers=[e for e in events if e['event']=='reference_offer'];offer_ns=[e['ros_ns'] for e in offers]
 rejects=[e for e in ledger['stop_events'] if e['kind']=='precommit_audit'];reject_ns=[e['ros_ns'] for e in rejects]
 transitions=ledger['tracker_transitions'];tt=[e['ros_ns'] for e in transitions];brakes=mf['events'];brakes.sort(key=lambda e:e['original']['native']['stamp_ns']);bt=[e['original']['native']['stamp_ns'] for e in brakes]
 counters=Counter();bycell=Counter();rows=[];stage_times=Counter();near=0.
 with gzip.open(out/'ledger'/tag/'ticks.csv.gz','rt') as f:
  for tick in csv.DictReader(f):
   if float(tick['peak_measured_rad_s'])>.01:continue
   at=int(tick['measurement_ros_ns']);dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9;near+=dt
   ti=bisect_right(tt,at)-1;state=transitions[ti] if ti>=0 else {};bi=bisect_right(bt,at)-1;cause=None;cell=None
   if bi>=0 and state.get('state') in ('STOPPING','STOPPED_HOLD'):
    b=brakes[bi];owner=int(b['original']['native']['execution_stamp_ns'])
    if str(owner)==state.get('owner'):cause='brake_class'+str(b['category'])+'/'+b['original']['native']['reason']
   ri=bisect_right(reject_ns,at)-1;oi=bisect_right(offer_ns,at)-1
   if cause is None and ri>=0:
    r=rejects[ri]
    if oi<0 or offer_ns[oi]<=r['ros_ns']:
     cell=r.get('cell')
     if cell is not None:cause='specific_rejection_cell';bycell[(cell,r['fields'].get('unified_link','unrecorded'))]+=dt
     else:cause='review_refusal_without_unique_cell/'+str(r['fields'].get('failure_kind',r['fields'].get('safety_gate')))
   if cause is None:cause='executing_low_without_unique_limiter' if state.get('state')=='EXECUTING' else 'pending_admission_or_initial_hold_without_numeric_row'
   counters[cause]+=dt;stage_times[tick['ledger_cause']]+=dt;rows.append(dict(start_ns=int(tick['start_ros_ns']),end_ns=int(tick['end_ros_ns']),cause=cause,cell=cell,dt_s=dt))
 # Exact per-reader timestamps; unique source stamps avoid counting the same
 # snapshot's multiple readers as artificial zero publisher intervals.
 with np.load(out/'cache'/(tag+'_grids.npz')) as z:stamps=np.unique(z['stamps'])
 gaps=[];ages=[];brake_reasons=Counter()
 for b in brakes:
  n=b['original']['native'];brake_reasons[n['reason']]+=1
  if n['reason']=='map_stale':
   decision=n.get('decision_ros_ns',n['stamp_ns']);grid=n.get('grid_stamp_ns',n.get('map_stamp_ns'));ages.append((decision-grid)/1e6)
   j=int(np.searchsorted(stamps,grid,'left'))
   if 0<j<len(stamps) and stamps[j]==grid:gaps.append((int(stamps[j])-int(stamps[j-1]))/1e6)
 histories={}
 for e in rejects:
  if e.get('cell') is not None:histories[e['cell']]=e.get('cell_history',{})
 concrete=sum(v for k,v in counters.items() if k.startswith('brake_class') or k=='specific_rejection_cell')
 result=dict(tag=tag,committed_segments=len(commits),committed_coefficients=dict(coefs),offered_coefficients=ledger['coefficient_offers'],
  speed_mismatch_after_signing=sum(e['category'] not in ('freshness_or_map_version',) for e in load(out/'s3/classified'/(tag+'.json'))['rows']),
  near_static_s=near,hold_causes_s=dict(counters),concrete_cell_or_brake_s=concrete,unproven_numeric_hold_s=near-concrete,
  hold_cells=[dict(cell=c,link=l,seconds=s,history=histories.get(c,{})) for (c,l),s in bycell.most_common()],ticks=rows,
  category7_reasons=dict(brake_reasons),map_age_ms=ages,map_stale_threshold_ms=100.,
  source_snapshot_gap_ms_p50_p90_p99=None if not gaps else dict(zip(('p50','p90','p99'),np.percentile(gaps,[50,90,99]).tolist())),
  source_snapshot_gap_samples=len(gaps),source_snapshot_gaps_ms=gaps,
  scope='Only a native stop-owner interval or a rejected-input-to-next-offer waiting interval is charged to a brake/cell. Active slow execution and an audit still in flight do not prove a unique blocking cell. Unproven numeric seconds are explicit, so full hold attribution is not passed.')
 save(out/'xr/poststop'/(tag+'.json'),result);print(tag,{k:v for k,v in result.items() if k not in ('ticks','hold_cells','map_age_ms','source_snapshot_gaps_ms','scope')},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for tag in a.tags:run(a.root,tag)
