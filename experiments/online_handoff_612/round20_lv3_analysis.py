"""Native LV3 row/REPAIR evidence, with explicit unknowns rather than inferred proofs."""
import argparse,json,re,csv,gzip
from collections import Counter,defaultdict
from bisect import bisect_right
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round20_protocol import stage
from run_round8_regression import load,save
from audit_mount_envelope import replay

def fields(text):return dict(re.findall(r'(\w+)=([^\s]+)',text))
def cells(points):
 a=np.floor((np.asarray(points).reshape(-1,3)-replay.COORDS[0])/.05+.5).astype(int)
 valid=np.all((a>=0)&(a<np.array([38,38,23])),axis=1)
 return set(np.ravel_multi_index(a[valid].T,(38,38,23)).tolist())

def run(root,tag):
 out=stage(root);m=load(next(out.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 ta=load(out/'ta'/(tag+'.json'));lv=load(out/'lv2/online'/(tag+'.json'));detail=load(out/'lv2/detailed'/(tag+'.json'));cycles={r['plan']:r for r in ta['cycles']}
 speed=defaultdict(list);solved=defaultdict(list)
 for line in (out/'retained'/tag/'native_events.jsonl').open():
  e=json.loads(line);text=e['text'];f=fields(text)
  if not lo<=int(f.get('ros_ns',e['header_ns']))<=hi:continue
  if '[LV3_SPEED_ROW]' in text:
   cell=re.search(r'cell=\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+state=',text)
   coord=[int(x) for x in cell.groups()] if cell else None
   index=int(np.ravel_multi_index(coord,(38,38,23))) if coord and all(0<=x<s for x,s in zip(coord,(38,38,23))) else None
   speed[int(f['plan'])].append(dict(plan=int(f['plan']),iteration=int(f['iteration']),link=f['link'],k=int(f['k']),cell=index,state=int(f['state']),d0_m=float(f['d0_m']),d_m=float(f['d_m']),initial_proxy_mps=float(f['initial_proxy_mps']),original_cap_mps=float(f['original_cap_mps']),applied_cap_mps=float(f['applied_cap_mps']),B_cap_mps=float(f['maximum_braking_cap_mps']),map_version=int(f['map_version']),map_ns=int(f['map_ns'])))
  if '[LV3_SOLVED_SPEED]' in text:solved[int(f['plan'])].append(f)
 failures=[];failed_classes=Counter();nearconverged=0;maxiter=0
 for c in ta['cycles']:
  ends=[e for e in c.get('scp_end_records',[]) if e.get('solved')=='0']
  if not ends:continue
  rows=speed.get(c['plan'],[]);proof=c.get('hard_qp_certificates',[]);families=sorted({f for p in proof for f in p.get('families',[])})
  status=ends[-1].get('status_full',ends[-1].get('status'));s=c.get('latest_summary',{});ismax='max' in status.lower() or 'iter' in status.lower()
  violation=None
  try:violation=float(s['primal'])
  except (KeyError,ValueError):pass
  if ismax:maxiter+=1;nearconverged+=bool(violation is not None and violation<1e-3)
  tight=min(rows,key=lambda r:r['applied_cap_mps']) if rows else None
  failed_classes['+'.join(families) or 'No retained scalar-box IIS certificate']+=1
  failures.append(dict(plan=c['plan'],status=status,proven_families=families,tightest_logged_speed_row=tight,primal_residual=violation,
   start_speed_above_original_cap=bool(tight and tight['k']==0 and tight['initial_proxy_mps']>tight['original_cap_mps']),
   scope='Tightest logged row is not automatically the conflicting IIS row. Primal residual is a convergence metric, not maximum physical constraint violation.'))
 observations=[]
 with ZipFile(out/'retained'/tag/'minimal_raw.zip') as z:
  for name in z.namelist():
   if name.endswith('_observation.jsonl'):
    observations.extend(json.loads(l) for l in z.open(name))
 observations=[e for e in observations if lo<=round(e.get('ros_s',0)*1e9)<=hi]
 predictions=[e for e in observations if e.get('stage')=='lv3_view_prediction'];assignments=[e for e in observations if e.get('stage')=='lv3_view_assigned'];validations=[e for e in observations if e.get('stage')=='lv3_view_validation'];views=[]
 with np.load(out/'cache'/(tag+'_grids.npz')) as z:stamps=z['stamps'].copy();states=z['states'].copy()
 for e in assignments:
  f=e['fields'];before=[p for p in predictions if p.get('ros_s',0)<=e['ros_s'] and p['fields'].get('accepted') and np.max(abs(np.asarray(p['fields']['q'])-f['q']))<=1e-6 and cells(p['fields']['points'])==cells(f['points'])]
  ids=set(before[-1]['fields']['observable_ids'])-cells(f.get('already_free',[])) if before else set();v=next((x['fields'] for x in validations if x['fields']['observation_token']==f['observation_token']),None);item=dict(token=f['observation_token'],assigned_s=e['ros_s'],predicted_visible_unknown_cells=sorted(ids),matched_prediction=bool(before),arrived_validation=v)
  if v:
   ix=np.flatnonzero(stamps==round(v['map_stamp_s']*1e9));possible=states[ix][:,sorted(ids)] if len(ix) and ids else np.zeros((0,0),np.uint8)
   if possible.size:item.update(actual_FREE_lower=int(np.all(possible==1,axis=0).sum()),actual_FREE_upper=int(np.any(possible==1,axis=0).sum()),state_versions_unambiguous=bool(np.all(possible==possible[0])))
  views.append(item)
 denom=sum(len(v['predicted_visible_unknown_cells']) for v in views if v.get('actual_FREE_lower') is not None);numer=sum(v.get('actual_FREE_lower',0) for v in views)
 repair=[]
 for ep in detail['repair_episodes']:
  gains=[e for e in observations if ep['start']<=round(e.get('ros_s',0)*1e9)<=ep['end'] and e.get('stage')=='acquisition_published' and e.get('fields',{}).get('point_gain_events')]
  repair.append(dict(ep,obligation_progress_events=sum(len(e['fields']['point_gain_events']) for e in gains),progress_or_exit_within3s=bool(gains or ep['seconds']<=3.)))
 # Attribute f sample seconds to a recorded final speed row, rather than
 # treating any active multiplier as the unique limiter.
 row_by_plan={}
 for plan,rows in speed.items():
  iteration=max(r['iteration'] for r in rows);final=[r for r in rows if r['iteration']==iteration and r['state']==0 and r['cell'] is not None]
  if final:row_by_plan[plan]=min(final,key=lambda r:r['applied_cap_mps'])
 segments=[(t['at_ns'],(ep['timeline'][i+1]['at_ns'] if i+1<len(ep['timeline']) else ep['end_ns']),t) for ep in lv['episodes'] for i,t in enumerate(ep['timeline'])]
 order=sorted(segments);start=[x[0] for x in order];seconds=Counter();unmapped=0.;examples={}
 for tick in csv.DictReader(gzip.open(out/'ledger'/tag/'ticks.csv.gz','rt')):
  at=int(tick['measurement_ros_ns']);i=bisect_right(start,at)-1
  if i<0 or at>=order[i][1] or order[i][2]['code']!='f':continue
  dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9;plan=order[i][2].get('plan');r=row_by_plan.get(plan)
  if r:
   seconds[(r['cell'],r['link'],r['k'],r['d_m'],r['applied_cap_mps'])]+=dt
   if r['cell'] not in examples or r['applied_cap_mps']<examples[r['cell']]['row']['applied_cap_mps']:examples[r['cell']]=dict(measured_ns=at,plan=plan,row=r)
  else:unmapped+=dt
 cell_totals=defaultdict(list)
 for key,dt in seconds.items():cell_totals[key[0]].append((key,dt))
 f_cells=[]
 for cell,items in cell_totals.items():
  f_cells.append(dict(cell=cell,seconds=sum(dt for key,dt in items),links=sorted({key[1] for key,dt in items}),example=examples[cell],
    d_m_range=[min(key[3] for key,dt in items),max(key[3] for key,dt in items)],allowed_proxy_mps_range=[min(key[4] for key,dt in items),max(key[4] for key,dt in items)]))
 f_cells.sort(key=lambda r:-r['seconds'])
 result=dict(tag=tag,failure_classes=dict(failed_classes),failures=failures,maxiter_cases=maxiter,maxiter_primal_lt_1e3=nearconverged,
  maxiter_physical_violation_test='Not inferred from primal residual. Full iteration residual trajectory is separate native solver evidence.',
  views=views,observed_prediction_denominator=denom,predicted_visible_FREE_lower=numer,prediction_hit_lower_fraction=numer/denom if denom else None,
  repair_episodes=repair,repair_progress_or_exit3s=all(r['progress_or_exit_within3s'] for r in repair),
  f_speed_rows=[dict(cell=k[0],link=k[1],k=k[2],d_m=k[3],allowed_proxy_mps=k[4],seconds=s) for k,s in seconds.most_common()],f_cells_by_seconds=f_cells,f_without_mapped_speed_row_s=unmapped,
  f_scope='Association with smallest final UNKNOWN speed cap for the actual plan; this is not a unique-limiter proof. Simultaneous acceleration/terminal/trust multipliers remain in TA.',
  LV_gates=dict(a_b=lv['gate_1'],h=lv['gate_2_h'],numeric_long_holds=lv['long_stagnation_exclusively_c_to_g'],repair_hit80=bool(denom and numer/denom>=.8),repair_progress_or_exit3s=all(r['progress_or_exit_within3s'] for r in repair)))
 save(out/'lv3/online'/(tag+'.json'),result);print(tag,'LV3',result['LV_gates'],'views',len(views),'denominator',denom,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
