"""Assemble native Round20 facts, without turning missing evidence into passes."""
import argparse
from pathlib import Path
import numpy as np
from round20_protocol import stage
from run_round8_regression import load,save,digest
from round18_s0 import current_table
from brake_start_envelope import geometry
from project_storage_budget import record

def run(root):
 out=stage(root);entries=[x for f in out.glob('*/attempts/*.json') for x in load(f) if x.get('armed') and not x['registered'].get('smoke_sim_s')];rows=[]
 _,old=current_table(root)
 for entry in entries:
  tag=entry['tag'];files=list(out.glob('*/metrics/'+tag+'/metrics.json'))
  if len(files)!=1:continue
  m=load(files[0]);book=load(out/'ledger'/tag/'summary.json');floor=m['S2_measured'];legacy=entry['registered']['pipeline']=='phase_e';fixed=bool(entry['registered'].get('fixed_reference'))
  rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';g,points=geometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
  with np.load(out/'floor'/tag/(tag+'_physical.npz')) as z:
   j=int(np.argmin(abs(z['t_ns']-floor['worst']['measured_stamp_ns'])));q=z['q'][j].copy();v=z['dq'][j].copy()
  link=floor['worst']['link'];h=1e-6;T=g.poses([link],np.array([q-h*v,q+h*v]))[link];dR=(T[1,:3,:3]-T[0,:3,:3])/(2*h);dt=(T[1,:3,3]-T[0,:3,3])/(2*h)
  speed_lower=max(float(np.linalg.norm(p@dR.T+dt,axis=1).max()) for p,e in points[link]);speed_upper=float(abs(v)@np.array(old['links'][link]['lever_m']))
  fingerprints=load(out/'fingerprints'/tag/'snapshot.json');s6=load(out/'s6'/(tag+'.json'));strict=load(out/'strict'/(tag+'.json'))
  # All numerical frames and indices are included, not just selected audit frames.
  files=list((out/'retained'/tag).rglob('*'))+list((out/'snapshots'/tag).rglob('*'));inodes=set();allocated=logical=0
  for f in files:
   if not f.is_file():continue
   s=f.stat();key=(s.st_dev,s.st_ino)
   if key in inodes:continue
   inodes.add(key);allocated+=s.st_blocks*512;logical+=s.st_size
  lvfile=out/'lv2/online'/(tag+'.json');lv=load(lvfile) if lvfile.exists() else None
  ta=load(out/'ta'/(tag+'.json')) if (out/'ta'/(tag+'.json')).exists() else None
  joins=out/'retained'/tag/'stage_snapshot_joins.json';dr=load(joins) if joins.exists() else None
  review=out/'s3/classified'/(tag+'.json');review=load(review) if review.exists() else None
  rows.append(dict(tag=tag,group=entry['registered']['group'],repeat=entry['registered']['repeat'],excluded=tag=='c630xr014e1',legacy=legacy,fixed=fixed,
   table='frozen_fixed' if legacy else 'old_table_diagnostic',rtf=entry['rtf'],window_s=entry['registered']['window_sim_s'],strict_success=entry['strict_success'],arrival_s=m.get('M0_first_qualified_sim_s'),final_cm=100*m['M11_position_m'],
   near_static_s=book['near_static_s'],ledger=book['exclusive_s'],ledger_sum_error_s=book.get('sum_error_s'),stagnation=lv,
   d_min_mm=1000*floor['d_min_m'],penetration_upper_mm=max(0.,25.-1000*floor['d_min_m']/np.sqrt(3)),d_min_strict_mm=1000*strict['d_min_strict_m'],
   worst_link=link,worst_cell=floor['worst']['cell'],worst_relative_s=(floor['worst']['measured_stamp_ns']-m['clock']['arm_clock_ns'])/1e9,
   worst_measured_material_speed_sampled_mps=speed_lower,worst_measured_proxy_upper_mps=speed_upper,
   contact_frames=entry['moving_contact_frames'],execution_reviews=review,
   task_generated=ta['generated_task_references'] if ta else None,task_selected=ta['task_reference_selected_initializations'] if ta else None,task_signed=ta['signed_cycles_with_selected_task_initialization'] if ta else None,
   fingerprint=fingerprints['fingerprint'],fingerprint_qualified=fingerprints['qualified'],s6=s6,
   minimum_original_allocated_bytes=allocated,minimum_original_logical_bytes=logical,DR=dr,
   speed_scope='Sampled collision-material speed from centered FK derivative of recorded q,dq; proxy is the conservative joint-lever upper. Neither is called an exact unsampled surface maximum.'))
 budget=record(root,label='round20_closeout_full_scan')
 save(out/'final/native_summary.json',dict(rows=rows,formal_armed=len(entries),reported_windows=len(rows),counted_windows=sum(not x['excluded'] for x in rows),global_online_stop=(out/'online_stop.json').exists(),project_bytes=budget['project_bytes'],
  R2_replacement_authorized=False,R1_mainline_sha256='77d983bfbdcbcecf5f72c8be97666a6e0e602b6dc75782628e53a8d08a616193',report_delivered=False))
 print('R20 native summary',len(rows),'windows; project',budget['project_bytes'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
