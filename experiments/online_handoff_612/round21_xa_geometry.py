"""Separate donor-map and handoff relocation effects from continuous audit bounds."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import numpy as np
from round21_protocol import stage,W
from run_round8_regression import STUDY,load,save
from round20_fixed_reference import Reference
from round21_timing import executable
from round18_s0 import current_table
from round20_impact import at
from compute_fixed_mount_mask import RobotGeometry,distance
from audit_mount_envelope import replay
from brake_start_trials import MODEL
from slow_motion_attribution import messages

def run(root):
 src=root/STUDY/'612_round20';out=stage(root)/'xa';_,table=current_table(root);geom=RobotGeometry(W/MODEL);allrows=[]
 for repeat in (1,2,3):
  tag='c630soldxr014e'+str(repeat);events=load(out/tag/'events.json');offers={}
  for line in (src/'xr/events'/(tag+'.jsonl')).open():
   x=json.loads(line)
   if x['event']=='reference_offer':offers[int(x['raw_stamp'])]=x
  ref=Reference(src/'xr/paths'/str(repeat)/'reference.npz')
  with np.load(src/'xr/paths'/str(repeat)/'reference.npz') as z:rt=z['t'].copy();phases=z['phase'].copy()
  with np.load(src/'time'/('c629exg014e'+str(repeat))/'smooth.npz') as z:donor_start=int(z['ns'][0])
  with np.load(root/STUDY/'612_round19/cache'/('c629exg014e'+str(repeat)+'_grids.npz')) as z:donor_maps={k:z[k].copy() for k in z.files}
  with ZipFile(src/'retained'/tag/'native_original.zip') as z:tracker=list(messages(z,'tracker_summary'))
  tt=np.array([x[0] for x in tracker],np.int64);ledger=load(src/'xr/ledger'/(tag+'.json'))
  source_events={i:e for i,e in enumerate(ledger['stop_events'])}
  for r in events:
   r['tag']=tag;f=r['fields'];native=r.get('T1A',{});audit_time=source_events[r['index']]['ros_ns'];r['final_admission_pass']=native.get('pass',native.get('pass_',False))
   if f.get('failure_subcondition')=='tracker_stopping_before_commit':
    k=int(np.searchsorted(tt,audit_time,'right')-1);state=tracker[k][1] if k>=0 else {};stopping=state.get('execution_state')=='STOPPING';r.update(classification='b',classification_evidence=['The native margin audit passed, but the independent recorded tracker is STOPPING at commit. Production start-continuity gate at optimized_trajectory_continuity_node.py:3756 rejects this state.'],tracker_gate=dict(record_ns=int(tt[k]) if k>=0 else None,fields=state,reproduced=stopping),final_admission_pass=not stopping)
    r['final_verdict_agrees']=stopping
    if not stopping:r['classification']='f';r['classification_evidence'].append('Logged tracker start gate cannot be uniquely matched to the asynchronously recorded tracker sample; mismatch is retained.')
   else:r['final_verdict_agrees']=r.get('verdict_agrees',False)
   if r['kind']!='precommit_audit' or 'link' not in native or not native['link']:allrows.append(r);continue
   raw=int(f.get('raw_candidate_stamp_ns',0));offer=offers.get(raw);cell=native['cell'];link=native['link']
   if offer is None or cell<0:allrows.append(r);continue
   start=float(offer['start']);end=float(offer['end']);D=max(1.,float(abs(ref.v).max())/.08);delta=end-start;ramp=delta<.5-1e-8 and end<ref.end-1e-8;age=0.
   if ramp:
    integral=lambda x:x*x/(2*D) if x<D else x-.5*D
    lo,hi=0.,D
    for _ in range(60):
     mid=.5*(lo+hi)
     if integral(mid+.5)-integral(mid)<delta:lo=mid
     else:hi=mid
    age=.5*(lo+hi)
   t,q,v,reconstructed_end=ref.segment(start,ramp=ramp,ramp_age=age)
   if abs(reconstructed_end-end)>1e-7:r['nominal_reconstruction']='ambiguous_clipped_end';allrows.append(r);continue
   knots=executable(t,q,v);clock=np.array([x['t'] for x in knots]);phase=native['phase_s'];j=int(np.clip(np.searchsorted(clock,phase,'right')-1,0,len(clock)-2));dt=clock[j+1]-clock[j];tau=phase-clock[j]
   q0=np.array(knots[j]['q']);v0=np.array(knots[j]['v']);v1=np.array(knots[j+1]['v']);nominal_q=q0+v0*tau+.5*(v1-v0)/dt*tau*tau;nominal_v=v0+(v1-v0)/dt*tau
   pose=geom.poses([link],nominal_q[None])[link][0];point=replay.COORDS[cell];values=[]
   for solid in geom.geometry_by_link[link]:
    transform=pose@solid['origin'];values.append(float(distance(solid,((point-transform[:3,3])@transform[:3,:3])[None])[0]))
   speed=float(abs(nominal_v)@np.array(table['links'][link]['lever_m']));lookup=at(table,link,speed);at_path=start+min(.5,phase);donor_phase=float(np.interp(at_path,rt,phases));stamp=donor_start+round(donor_phase*1e9);k=int(np.searchsorted(donor_maps['stamps'],stamp,'right')-1);state=int(donor_maps['states'][k,cell])
   r['T1_donor_point']=dict(link=link,cell=cell,q=nominal_q.tolist(),proxy_mps=speed,d_m=min(values),lookup=lookup,donor_path_phase_s=donor_phase,donor_map_stamp_ns=int(donor_maps['stamps'][k]),donor_map_version=int(donor_maps['source_versions'][k]),donor_cell_state=state,ramp_age_s=age,ramp_recovered_from_exact_offer_span=ramp)
   if not native.get('pass',False) and state==1:
    r['classification']='e';r['classification_evidence'].append('The recorded donor map has this blocker FREE at the nominal geometric phase; the actual XR audit map reports UNKNOWN. This is a concrete different-map input.')
   elif 'T1_point' in r and lookup.get('supported') and min(values)>=lookup['r_m'] and r['T1_point']['d_m']<lookup['r_m']:
    r['classification']='d';r['classification_evidence'].append('Nominal reconstructed executable nodal clearance passes, while the actual handoff-reconstructed node fails the same nodal speed reserve. Continuous-sweep/binned-speed effects are retained separately.')
   allrows.append(r)
  save(out/tag/'aligned_geometry_events.json',events)
 summary=dict(events=len(allrows),classes=dict(Counter(x['classification'] for x in allrows)),margin_replay_agreed=sum(x.get('verdict_agrees',False) for x in allrows),final_replay_agreed=sum(x.get('final_verdict_agrees',False) for x in allrows),inconsistent=[dict(tag=x['tag'],index=x['index']) for x in allrows if not x.get('final_verdict_agrees',False)],unresolved_other=sum(x['classification']=='f' for x in allrows),scope='Native full-path margin replay plus independently replayed timestamp and recorded tracker-start gates; actual donor map and nominal handoff geometry kept separate.')
 save(out/'summary.json',summary);print('XA final aligned',summary,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
