"""Read-only post-stop measurements. Never launches ROS or clears the stop latch."""
import argparse,hashlib,json,re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round21_protocol import stage
from run_round8_regression import load,save
from audit_mount_envelope import replay

def fields(s):return dict(re.findall(r'(\w+)=([^\s]+)',s))

def run(root,tag):
 out=stage(root)
 if not (out/'online_stop.json').exists():raise RuntimeError('Post-stop work requires the latched online stop')
 m=load(next(out.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 detail=load(out/'lv2/detailed'/(tag+'.json'))
 with np.load(out/'floor'/tag/(tag+'_physical.npz')) as z:physical={k:z[k].copy() for k in z.files}
 with np.load(out/'cache'/(tag+'_grids.npz')) as z:maps={k:z[k].copy() for k in z.files}
 with ZipFile(out/'retained'/tag/'minimal_raw.zip') as z:
  events=[json.loads(l) for n in z.namelist() if n.endswith('_observation.jsonl') for l in z.open(n)]
 events=[e for e in events if lo<=round(e.get('ros_s',0)*1e9)<=hi]
 prediction=[e for e in events if e['stage']=='global_observer_final_prediction']
 assigned=[e for e in events if e['stage']=='lv3_view_assigned'];unique=[]
 # Re-publication is not a new observation experiment. Preserve token and exact
 # target/obligation identity, rather than counting repeated timer callbacks.
 seen=set()
 for e in assigned:
  f=e['fields'];key=(f['observation_token'],tuple(f['q']),tuple(map(tuple,f['points'])))
  if key not in seen:unique.append(e);seen.add(key)
 views=[]
 for e in unique:
  f=e['fields'];start=round(e['ros_s']*1e9);q=np.asarray(f['q'])
  ep=next((x for x in detail['repair_episodes'] if x['start']<=start<=x['end']),None)
  end=ep['end'] if ep else hi
  later=next((x for x in unique if x['ros_s']>e['ros_s'] and np.max(abs(np.asarray(x['fields']['q'])-q))>1e-8),None)
  if later:end=min(end,round(later['ros_s']*1e9))
  pred=[x for x in prediction if x['ros_s']<=e['ros_s'] and np.max(abs(np.asarray(x['fields']['q'])-q))<1e-8 and x['fields']['points']==f['points']]
  pred=pred[-1] if pred else None
  ids=[] if pred is None else pred['fields']['observable_ids']
  pi=max(0,int(np.searchsorted(maps['stamps'],start,'right')-1))
  ids=[int(i) for i in ids if maps['states'][pi,i]!=1]
  ix=np.flatnonzero((physical['t_ns']>=start)&(physical['t_ns']<=end)&(np.max(abs(physical['q']-q),axis=1)<=.01))
  arrival=int(physical['t_ns'][ix[0]]) if len(ix) else None
  hits=[];censored=False
  if arrival is not None:
   stop=arrival+1800000000;censored=stop>hi
   samples=np.flatnonzero((maps['stamps']>=arrival)&(maps['stamps']<=min(hi,stop)))
   hits=[i for i in ids if len(samples) and np.any(maps['states'][samples,i]==1)]
  views.append(dict(token=f['observation_token'],assigned_ns=start,end_ns=end,q=q.tolist(),predicted_new_FREE_cells=ids,
   arrival_ns=arrival,arrival_sampling_s=.01,FREE_by_arrival_plus1_8s=hits,right_censored=censored,
   baseline_scope='Recorded last map before assignment; each signed audit retains its separate exact version. Physical arrival uses measured all-joint infinity norm<=.01rad, not publication count.'))
 episodes=[]
 for ep in detail['repair_episodes']:
  vv=[v for v in views if ep['start']<=v['assigned_ns']<=ep['end']]
  gains=[e for e in events if ep['start']<=round(e['ros_s']*1e9)<=ep['end'] and e['stage']=='acquisition_published' and e['fields'].get('point_gain_events')]
  episodes.append(dict(ep,unique_assigned_views=len(vv),arrived=any(v['arrival_ns'] is not None for v in vv),progress_events=sum(len(e['fields']['point_gain_events']) for e in gains)))
 arrived=[v for v in views if v['arrival_ns'] is not None and not v['right_censored']];den=sum(len(v['predicted_new_FREE_cells']) for v in arrived);num=sum(len(v['FREE_by_arrival_plus1_8s']) for v in arrived)
 anti=[]
 for line in (out/'retained'/tag/'native_events.jsonl').open():
  e=json.loads(line)
  if '[ANTI_TRAP]' not in e['text']:continue
  f=fields(e['text']);at=int(f.get('query_ns',e['header_ns']))
  if lo<=at<=hi:anti.append(dict(at_ns=at,**f))
 # A trapped-state finding requires both geometry and a >=5s stagnation
 # interval. Do not infer it from a negative escape reserve during motion.
 from round18_s0 import current_table
 from round20_impact import at
 _,table=current_table(root);links=[str(x) for x in physical['links']]
 r0=np.array([at(table,l,0.)['r_m'] for l in links]);resc=np.array([at(table,l,.02)['r_m'] for l in links]);d=physical['distances_m']
 band=(d>=r0)&(d<resc);slow=d<np.array([at(table,l,.001)['r_m'] for l in links])
 lv=load(out/'lv2/online'/(tag+'.json'));traps=[]
 for ep in lv['episodes']:
  indices=np.flatnonzero((physical['t_ns']>=ep['start_ns'])&(physical['t_ns']<ep['end_ns']))
  for j,l in enumerate(links):
   run_start=None
   for i in indices:
    hit=bool(band[i,j] and slow[i,j])
    if hit and run_start is None:run_start=int(physical['t_ns'][i])
    if not hit and run_start is not None:
     if physical['t_ns'][i]-run_start>=5000000000:traps.append(dict(link=l,start_ns=run_start,end_ns=int(physical['t_ns'][i])))
     run_start=None
   if run_start is not None and ep['end_ns']-run_start>=5000000000:traps.append(dict(link=l,start_ns=run_start,end_ns=ep['end_ns']))
 cells={}
 for cell in (21409,21432):
  ix=np.flatnonzero(maps['states'][:,cell]==1);cells[str(cell)]=dict(ever_FREE=bool(len(ix)),first_FREE_relative_s=None if not len(ix) else (int(maps['stamps'][ix[0]])-lo)/1e9)
 result=dict(tag=tag,assigned_publications=len(assigned),unique_assigned_views=len(views),views=views,repair_episodes=episodes,
  repair_segments=len(episodes),segments_with_measured_arrival=sum(e['arrived'] for e in episodes),arrival_fraction=sum(e['arrived'] for e in episodes)/len(episodes) if episodes else None,
  prediction_new_cell_denominator=den,prediction_new_cell_hits=num,prediction_hit_fraction=num/den if den else None,
  anti_trap_checks=len(anti),anti_trap_active_checks=sum(int(x.get('active_nodes',0))>0 for x in anti),anti_trap_vetoes=sum(x.get('accepted')=='0' for x in anti),
  anti_trap_active_nodes=sum(int(x.get('active_nodes',0)) for x in anti),anti_trap_min_logged_gap_m=min((float(x['minimum_gap_m']) for x in anti if 'minimum_gap_m' in x),default=None),
  measured_min_d_minus_escape_m=float(np.min(d-resc)),trap_intervals_ge5s=traps,trap_scope='Conservative all >=5s stagnation candidates before goal/aging exclusions; empty candidate list needs no exclusions.',
  key_cells=cells,all_online_stopped=True)
 save(out/'lv4/poststop'/(tag+'.json'),result)
 print(tag,{k:v for k,v in result.items() if k not in ('views','repair_episodes')},flush=True)
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tag');a=p.parse_args();run(a.root,a.tag)
