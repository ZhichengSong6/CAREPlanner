"""Read-only historical REPAIR target geometry, prior coverage and map aging."""
import argparse,json,math
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
import numpy as np
from round20_protocol import stage,W
from run_round8_regression import STUDY,load,save
from audit_mount_envelope import replay
from compute_fixed_mount_mask import RobotGeometry,distance

def coverage(root):
 old=root/STUDY/'612_round19';pd=set(load(root/STUDY/'612_round18/p2/uniform_dstar_prior.json')['cells']);rows=[]
 for i in (1,2,3):
  tag='c629exg014e'+str(i);x=load(old/'xf/dependencies'/tag/'result.json');m=load(next(old.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns']
  dep=[c for c in x['cells'] if c['extra291'] and c['dependent']]
  outside=[dict(cell=c['cell'],first_link=c['first_link'],first_use_relative_s=(c['first_use_ns']-lo)/1e9,center_m=c['center_m']) for c in dep if c['cell'] not in pd]
  rows.append(dict(tag=tag,dependent_extra=len(dep),inside_Pd175=len(dep)-len(outside),outside=outside))
 save(stage(root)/'xd/coverage.json',dict(Pd175_cells=len(pd),rows=rows));return rows

def repair(root):
 from urdf_parser_py.urdf import URDF
 from validate_visibility_oracle import find_chain_joints,fk_transform,DEFAULT_JOINT_NAMES
 from validate_visibility_oracle import DEFAULT_SENSOR_FRAMES
 from check_visibility_self_occlusion import load_collision_primitives
 from ray_prediction import body_hits
 robot=URDF.from_xml_file(str(W/'src/arm_description/urdf/Arm.urdf'));body=URDF.from_xml_file(str(W/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
 prim=load_collision_primitives(body);chains=[find_chain_joints(body,'base_link',p['link']) for p in prim];sensors=[find_chain_joints(robot,'base_link',f) for f in DEFAULT_SENSOR_FRAMES]
 rows=[];summaries=[]
 for n in (1,2,3):
  tag='c629wlv2014e'+str(n);dest=root/STUDY/'612_round19/retained'/tag/'minimal_raw.zip'
  with ZipFile(dest) as z:
   names=[x for x in z.namelist() if x.endswith('_observation.jsonl')];events=[json.loads(x) for name in names for x in z.read(name).decode().splitlines() if x.strip()]
  metrics=load(next((root/STUDY/'612_round19').glob('*/metrics/'+tag+'/metrics.json')));lo=metrics['clock']['arm_clock_ns']/1e9;hi=lo+120.
  events=[e for e in events if lo<=float(e.get('ros_s',0))<=hi]
  counts=Counter(e.get('stage',e.get('event','unknown')) for e in events);targets=0;reasons=Counter()
  for e in events:
   if e.get('stage')!='generation_started':continue
   payload=e.get('fields',e);q=payload.get('measured_seed_q');points=payload.get('points')
   if q is None or not points:continue
   qm=dict(zip(DEFAULT_JOINT_NAMES,q));transforms=[fk_transform(c,qm)@p['origin'] for c,p in zip(chains,prim)]
   for point in np.asarray(points).reshape(-1,3):
    targets+=1;samples=[]
    for sid,c in enumerate(sensors):
     T=fk_transform(c,qm);rel=(point-T[:3,3])@T[:3,:3];norm=float(np.linalg.norm(rel));axial=float(rel[2])
     fov=bool(axial>0 and abs(rel[0])<=axial*np.tan(np.deg2rad(55)/2) and abs(rel[1])<=axial*np.tan(np.deg2rad(55)/2)*(335/240))
     direction=(point-T[:3,3])/max(norm,1e-12);hit=float(body_hits(T[:3,3],direction[None],prim,transforms)[0]);occluded=hit<norm-.025
     samples.append(dict(sensor=DEFAULT_SENSOR_FRAMES[sid],origin_distance_m=norm,axial_depth_m=axial,inside_015=0<axial<.15,in_fov=fov,in_software_range=.15<=axial<=.75,self_occluded=occluded,body_hit_m=None if not np.isfinite(hit) else hit))
    viable=[x for x in samples if x['in_fov'] and x['in_software_range'] and not x['self_occluded']]
    reason='geometrically_possible_at_seed' if viable else 'all_heads_out_of_fov_or_range' if not any(x['in_fov'] and x['in_software_range'] for x in samples) else 'self_occluded'
    reasons[reason]+=1;rows.append(dict(tag=tag,ros_ns=round(e.get('ros_s',0)*1e9),obligation_id=payload.get('obligation_id'),point_m=point.tolist(),seed_q=q,sensors=samples,reason=reason,
     actual_arrival='No committed active observation target in retained transcript; seed is not an arrived selected view',actual_ray_write_reason='Not attributable to arrival; candidate generation rejected before view commitment'))
  summaries.append(dict(tag=tag,event_counts=dict(counts),seed_target_observations=targets,geometry_reasons=dict(reasons),assigned_view_count=counts.get('lv3_view_assigned',0),
   limitation='R19 did not record rejected per-candidate q values. Seed-pose geometry is reported separately; periodic acquisition status is not a selected viewpoint.'))
 save(stage(root)/'lv3/historical_repair.json',dict(rows=rows,summaries=summaries));print('R20 REPAIR seeds',[(x['tag'],x['seed_target_observations']) for x in summaries],flush=True)
 return summaries

def aging(root,tag,round_number=19):
 old=root/STUDY/('612_round'+str(round_number));decay=load(old/'decay'/(tag+'.json'));m=load(next(old.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns']
 with np.load(old/'floor'/tag/(tag+'_physical.npz')) as z:t=z['t_ns'];q=z['q']
 with np.load(old/'cache'/(tag+'_grids.npz')) as z:stamps=z['stamps'];states=z['states']
 prior=set(load(Path(m['registered']['matched_prior_file']))['cells']) if 'registered' in m else set(load(root/STUDY/'612_round14/matched_prior_1227.json')['cells'])
 if len(prior)!=1227:raise ValueError('Unexpected historical prior')
 g=RobotGeometry(W/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');links=list(load(W/'src/care_confidence_map/config/brake_start_envelope_r1.json')['links']);events=decay['events'];near=set()
 batches={}
 for j,e in enumerate(events):
  ix=int(np.clip(np.searchsorted(t,lo+round(e['relative_s']*1e9),'right')-1,0,len(t)-1));batches.setdefault(ix,[]).append(j)
 for ix,ids in batches.items():
  xyz=replay.COORDS[[events[j]['cell'] for j in ids]];d=np.full(len(ids),np.inf);poses=g.poses(links,q[ix:ix+1])
  for l in links:
   for solid in g.geometry_by_link[l]:
    T=(poses[l]@solid['origin'])[0];local=(xyz-T[:3,3])@T[:3,:3];d=np.minimum(d,distance(solid,local))
  for j,x in zip(ids,d):
   events[j]['distance_to_moving_link_m']=float(x)
   if x<=.1:near.add(j)
 i=int(np.searchsorted(stamps,lo+70_000_000_000,'right')-1);free70=int(sum(states[i,k]==1 for k in prior))
 spans={}
 for name,a,b in [('before69',59.,69.),('after69',69.,79.),('before_native_threshold',100*math.log(2.)-.1-10,100*math.log(2.)-.1),('after_native_threshold',100*math.log(2.)-.1,100*math.log(2.)-.1+10)]:
  ids=[j for j,e in enumerate(events) if a<=e['relative_s']<b];spans[name]=dict(interval_s=[a,b],rollback_events=len(ids),unique_cells=len({events[j]['cell'] for j in ids}),within100mm_events=int(sum(j in near for j in ids)))
 result=dict(tag=tag,temporal_decay_time_s=100.,confidence_free_threshold=.5,query_free_age_s=100*math.log(2.),tracking_free_age_s=100*math.log(2.)-.1,
  formula='confidence=exp(-(t-last_seen)/100); query UNKNOWN at confidence<=.5; tracking additionally reserves0.1s maximum reader age',
  prior70_free=free70,prior_total=len(prior),prior70_free_fraction=free70/len(prior),bootstrap_prior_ages=False,spans=spans,
  rollback_total=decay['FREE_to_UNKNOWN_events'],events=events,
  causal_stagnation_seconds='Unavailable without an audit/limiter cell tied to each interval; rollback coincidence alone is not causal attribution')
 save(stage(root)/'ag'/(tag+'.json'),result);print(tag,'AG',spans,'prior70',free70,flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--action',choices=['coverage','repair','aging'],required=True);p.add_argument('--tag');a=p.parse_args()
 if a.action=='coverage':coverage(a.workspace)
 elif a.action=='repair':repair(a.workspace)
 else:aging(a.workspace,a.tag)
