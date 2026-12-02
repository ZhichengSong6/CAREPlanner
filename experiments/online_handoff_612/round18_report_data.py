"""Collect inline-report facts, preserving missing values and code-cohort separation."""
import argparse
from pathlib import Path
from round18_protocol import stage
from run_round8_regression import load,save

def read(p):return load(p) if p.exists() else None

def run(root):
 o=stage(root);rows=[]
 for h in sorted(o.glob('*/attempts/*.json')):
  for exposure in load(h):
   if not exposure.get('armed') or exposure.get('registered',{}).get('smoke_sim_s'):continue
   t=exposure['tag'];mf=h.parents[1]/'metrics'/t/'metrics.json';m=read(mf)
   if m is None:rows.append(dict(tag=t,series=h.parents[1].name,scored=False));continue
   ta=read(o/'ta'/(t+'.json'));lv=read(o/'lv/online'/(t+'.json'));book=read(o/'ledger'/t/'summary.json')
   strict=read(o/'strict'/(t+'.json'));finger=read(o/'fingerprints'/t/'snapshot.json');raw=read(o/'retained'/t/'manifest.json')
   joints=read(o/'retained'/t/'stage_snapshot_joins.json');s6=read(o/'s6'/(t+'.json'));live=read(o/'sim_liveness'/(t+'.json'))
   d=m['S2_measured']['d_min_m'];initial=ta['initial_goal_distance_cm'] if ta else None
   longest=max(lv['episodes'],key=lambda e:e['seconds']) if lv and lv['episodes'] else None
   rows.append(dict(tag=t,series=h.parents[1].name,scored=True,group=exposure['registered']['group'],
    pipeline=exposure['registered']['pipeline'],liveness_fix=exposure['registered'].get('liveness_fix'),
    duration_sim_s=m['clock']['target_sim_duration_s'],rtf=m['clock']['rtf'],strict_arrived=m['native_strict_success'],
    arrival_sim_s=m['M0_first_qualified_sim_s'],final_cm=100*m['M11_position_m'],initial_cm=initial,
    net_progress_cm=None if initial is None else initial-100*m['M11_position_m'],near_static_s=book['near_static_s'],
    stagnation=lv,ledger=book,unattributed_s=book['unattributed_s'],d_min_mm=d*1000,
    intrusion_upper_mm=max(0.,25-d*1000/3**.5),strict_distance=strict,
    contact=m['S3_native'],brakes=m['S5_native_stop_replay'],task=ta,
    longest_stagnation=None if longest is None else {k:longest[k] for k in ('seconds','seconds_by_cause')},
    snapshot_coverage=None if joints is None else [joints['complete'],joints['signed']],
    fingerprint=finger,raw_total_bytes=None if raw is None else raw.get('minimal_raw_total_bytes'),
    s6=s6,liveness=live,latency=read(o/'lt'/(t+'.json'))))
 save(o/'report_data.json',rows)
 for r in rows:
  if not r['scored']:print(r['tag'],'not scored');continue
  ta=r['task'] or {};lv=r['stagnation'] or {}
  print(r['tag'],'rtf',round(r['rtf'],3),'cm',round(r['final_cm'],2),'static',round(r['near_static_s'],2),
   'd_mm',round(r['d_min_mm'],3),'a_h', {k:round(v,2) for k,v in lv.get('seconds_by_cause',{}).items()},
   'attempt/sign',ta.get('generated_task_references'),ta.get('signed_cycles_with_generated_task_reference'),
   'maps',r['snapshot_coverage'],'qualified',r['fingerprint']['qualified'] if r['fingerprint'] else None,flush=True)
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
