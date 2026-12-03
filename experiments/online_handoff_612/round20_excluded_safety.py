"""Safety-audit an excluded exposure without rewriting its failed run receipt."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round20_protocol import stage
from run_round8_regression import load,save,digest
from score_hard_floor import physical_streams,nearest_unknown,GRID
from compute_fixed_mount_mask import RobotGeometry
from calibrate_tracking_envelope import MODEL
from round16_retained import mount

def run(root,tag):
 o=stage(root);rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'));clock=load(o/'windows/timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];hi=lo+round(clock['target_sim_duration_s']*1e9)
 g=RobotGeometry(rt/MODEL);links=sorted(set(g.geometry_by_link)-g.fixed_links);out=o/'floor'/tag;out.mkdir(parents=True,exist_ok=True)
 with ZipFile(archive) as z:t,q,dq,maps,ix,stamps,seqs=physical_streams(z,g.joints,lo,hi,GRID)
 d,c=nearest_unknown(g,links,q,maps,ix);i,j=np.unravel_index(d.argmin(),d.shape)
 np.savez_compressed(out/(tag+'_physical.npz'),t_ns=t,q=q,dq=dq,links=links,distances_m=d,nearest_cells=c,map_stamp_ns=stamps,map_seq=seqs)
 summary=dict(tag=tag,excluded_from_group=True,source_archive_sha256=digest(archive),original_failed_run_receipt_unchanged=True,actual_task_clock=clock,
  d_min_m=float(d.min()),physical_frames=len(t),below_h_frames=int((d.min(1)<.005).sum()),
  worst=dict(ros_ns=int(t[i]),link=links[j],cell=c[i,j].tolist(),velocity_rad_s=dq[i].tolist(),map_stamp_ns=int(stamps[i])),
  gap_to_task_start_ms=(int(t[0])-lo)/1e6,gap_to_task_end_ms=(hi-int(t[-1]))/1e6)
 save(out/(tag+'_summary.json'),summary)
 mask=load(root/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round2/fixed_mount_voxels.json');save(o/'s6'/(tag+'.json'),mount(g,q,mask))
 from round15_execution_negatives import screen_window
 negatives=screen_window(root,tag,study_number=20);contacts=load(o/'contacts'/tag/'window.json')
 faults=[]
 if summary['d_min_m']<.005:faults.append('measured_d_min<h')
 if contacts['moving_robot_contact_frames']>0:faults.append('contact')
 if negatives['online_stop']:faults.append('nominal_after_prediction<h')
 save(o/'exclusions'/(tag+'_safety.json'),dict(floor=summary,contacts=contacts,negative_screen=negatives,global_stop=faults))
 if faults:save(o/'online_stop.json',dict(tag=tag,reasons=faults))
 print('Excluded exposure',tag,'d_min mm',1000*d.min(),'contacts',contacts['moving_robot_contact_frames'],'global_stop',faults,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
