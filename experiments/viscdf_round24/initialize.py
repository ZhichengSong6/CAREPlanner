"""Freeze round24 authority, tasks and protected-stop inventory before work."""
import json,time,datetime,subprocess
from pathlib import Path
from round24_common import *

def run():
    if (OUT/'protocol.json').exists():raise RuntimeError('Round24 already initialized')
    stop=STUDY/'612_round21/online_stop.json'
    if sha(stop)!='f584b71109a29554f3c0c8e2f444772a3acbebe9a8c4cea59914b162c2ec6b4d':raise RuntimeError('Protected612 changed')
    disk=json.loads((DISK/'live.json').read_text())
    save(OUT/'protocol.json',dict(round=24,user_authorization='User complete round24 coding plan; TB2 approved2026-12-05',
        source_parent=PREVIOUS_COMMIT,branch='research/viscdf-tb2-round24',TB2_approved=True,V2_approved=False,
        formal_start_limit=32,nonformal_limit=10,rehearsal_kinds=['R-C','R-AVN','R-AVA','R-F+M','R-F+'],
        rehearsal_interpretation='Five explicitly required kinds supersede the former total-three cap; all rehearsal attempts count within the nonformal limit10.',
        h_m=.005,latency_ns=21_000_000,monitor_period_ns=10_000_000,acceleration_rad_s2=ACCELERATION,
        controller_fingerprint=CONTROLLER,seed=2026112620,window_sim_s=60,prior_cells=1227,mask_cells=22,
        original_VBC_m=.020,original_execution_VBC_m=.010,original_GCDF_m=0.,
        frozen_margin_authority='Actual frozen F0 runtime semantics; user confirmed keeping these values in this conversation.',
        first_formal_disk_bytes=75_000_000_000,
        startup_growth_bytes=4_000_000_000,reserve_bytes=10_000_000_000,cap_bytes=100_000_000_000,
        pause_bytes=92_000_000_000,all_switches_default_off=True,no_component_release=True,
        three_global_stop_conditions=['d_min<h','contact','original_trajectory_output_after_prediction<h'],
        monitor_source=str(DISK),start_disk=disk,start_wall_ns=time.time_ns(),protected612_sha256=sha(stop)))
    tasks=[('002','baseline'),('015','nonblocking_box'),('025','baseline'),('022','baseline'),('019','baseline'),
        ('005','detour_box'),('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')]
    save(OUT/'tasks.json',dict(control_round=23,AV_tasks=[dict(case=c,scene=s) for c,s in tasks],
        DEV=[dict(case=c,scene=s) for c,s in [('007','detour_box'),('015','nonblocking_box'),('002','baseline'),('010','baseline'),('006','baseline'),('005','baseline')]],
        source='User round24 fixed order; no resampling'))
    markers=[]
    for base in (STUDY/'612_round21',R23,OUT):
        for file in base.glob('*stop*.json'):
            body=json.loads(file.read_text());markers.append(dict(path=str(file),sha256=sha(file),mtime_ns=file.stat().st_mtime_ns,reason=body.get('reason'),classification='safety or unclassified; retained'))
    save(OUT/'ST/initial_inventory.json',dict(rows=markers,archived_round23_markers=json.loads((R23/'ST/closeout_inventory.json').read_text())['operational_markers'],released=[]))
    save(DISK/'watch_roots.json',dict(tag='round24_offline',roots=[str(OUT),str(TMP),str(WORKTREE)],wall_ns=time.time_ns()))
    print('Round24 registered; protected stop untouched; initialGB',disk['project_upper_bytes']/1e9)

if __name__=='__main__':run()
