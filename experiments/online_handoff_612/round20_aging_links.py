"""Link aged cells to exact audit inputs; label hold associations explicitly."""
import argparse,csv,gzip
from collections import Counter,defaultdict
from bisect import bisect_right
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round20_protocol import stage
from round20_xr_ledger import cell_id
from slow_motion_attribution import messages
from run_round8_regression import load,save

def monitor_links(root,tags,number=20):
 out=stage(root);source=out if number==20 else out.parent/('612_round'+str(number));rows=[]
 for tag in tags:
  m=load(next(source.glob('*/metrics/'+tag+'/metrics.json')));arm=m['clock']['arm_clock_ns'];x=load(source/'mf'/(tag+'.json'));dec=load(source/'decay'/(tag+'.json'));roll=defaultdict(list)
  for e in dec['events']:roll[e['cell']].append(e['relative_s'])
  witnesses=[];nonspatial=0
  for e in x['events']:
   n=e['original']['native'];t=(n['stamp_ns']-arm)/1e9
   if t<69:continue
   if n['reason']!='unknown':nonspatial+=1;continue
   point=n.get('center_m');cell=None
   if point is not None:
    ijk=np.rint((np.array(point)-[-.95,-.95,0])/.05).astype(int);cell=int(np.ravel_multi_index(ijk,(38,38,23)))
   witnesses.append(dict(relative_s=t,cell=cell,previous_expiry=bool(cell is not None and any(a<=t for a in roll[cell]))))
  rows.append(dict(tag=tag,aged_unknown_geometric_triggers=sum(w['previous_expiry'] for w in witnesses),unknown_geometric_triggers_after69=len(witnesses),nonspatial_safety_triggers_after69=nonspatial,witnesses=witnesses))
 save(out/'ag'/('monitor_links_round'+str(number)+'.json'),dict(rows=rows,scope='Actual unknown-cell monitor trigger center plus earlier native FREE-to-UNKNOWN expiry; nonspatial state/map-age guards have no geometric cell cause.'))
 print('AG monitor links',number,[(x['tag'],x['aged_unknown_geometric_triggers']) for x in rows],flush=True)

def run(root,tag,number=20):
 out=stage(root);source=out if number==20 else out.parent/('612_round'+str(number))
 m=load(next(source.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 expiry=load(source/'decay'/(tag+'.json'));roll=defaultdict(list)
 for e in expiry['events']:roll[e['cell']].append(lo+round(e['relative_s']*1e9))
 with np.load(source/'cache'/(tag+'_grids.npz')) as z:stamps=z['stamps'].copy();versions=z['source_versions'].copy();states=z['states'].copy()
 def witness(at,f):
  c=cell_id(f)
  if c is None:return None
  t=int(f.get('map_stamp_ns',f.get('native_grid_stamp_ns',0)));v=int(f.get('map_version',0));ix=np.flatnonzero((stamps==t)&(versions==v))
  state=int(states[ix[0],c]) if len(ix) else None;scope='Exact stamp and version' if len(ix) else 'Unjoined actual reader'
  if state is None and number==19 and not v:
   candidates=np.flatnonzero(stamps==t)
   if len(candidates) and np.all(states[candidates,c]==states[candidates[0],c]):
    state=int(states[candidates[0],c]);scope='Historical reader version unrecorded; all native versions at this exact stamp agree for this cell. No floating-version identity inferred.'
  times=[x for x in roll[c] if x<=at]
  return dict(cell=c,map_stamp_ns=t,map_version=v,state=state,state_scope=scope,previous_expiry_ns=max(times) if times else None,
   involves_reverted_cell=bool(at>=lo+69_000_000_000 and state==0 and times))
 rows=[];timeline=[];counts=Counter()
 with ZipFile(source/'retained'/tag/'native_original.zip') as z:
  for at,f in messages(z,'verification_outcome'):
   if not lo<=at<=hi:continue
   w=witness(at,f);rejected=f.get('committed')!='1';timeline.append((at,bool(rejected and w and w['involves_reverted_cell'])))
   if rejected and w:
    rows.append(dict(kind='precommit_refusal',ros_ns=at,relative_s=(at-lo)/1e9,witness=w,reason=f.get('failure_kind'),raw_ns=int(f.get('raw_candidate_stamp_ns',0))))
    if w['involves_reverted_cell']:counts['precommit_refusal']+=1
  for at,f in messages(z,'execution_vbc_summary'):
   if not lo<=at<=hi or f.get('unified_check') in (None,'pass'):continue
   w=witness(at,f)
   if w:
    rows.append(dict(kind='execution_negative',ros_ns=at,relative_s=(at-lo)/1e9,witness=w,reason=f.get('unified_check')))
    if w['involves_reverted_cell']:counts['execution_negative']+=1
 timeline.sort();times=[x[0] for x in timeline];associated=0.;ledger=source/'ledger'/tag/'ticks.csv.gz'
 if ledger.exists():
  for tick in csv.DictReader(gzip.open(ledger,'rt')):
   at=int(tick['measurement_ros_ns']);i=bisect_right(times,at)-1
   if i>=0 and timeline[i][1] and at>=lo+69_000_000_000:associated+=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9
 result=dict(tag=tag,source_round=number,exact_input_rows=rows,events_involving_reverted_cells=dict(counts),
  near_static_after_latest_unresolved_reverted_cell_refusal_s=associated,
  seconds_scope='Observed near-static samples after latest terminal refusal involving an actually UNKNOWN reverted cell, ending at next different terminal result. Association only; not a counterfactual proof that removing aging would restore motion.',
  monitor_involvement='Requires independent full-stop map/state replay and is reported in monitor classifications; not inferred from execution-audit timing.',
  unmatched_cell_input_rows=sum(r['witness']['state'] is None for r in rows))
 save(out/'ag/links'/(tag+'.json'),result);print(tag,'aged-cell audit links',dict(counts),'associated hold_s',associated,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');p.add_argument('--round',type=int,default=20);a=p.parse_args();run(a.workspace,a.tag,a.round)
