"""Round 23 paths and immutable protocol. Importing never starts a simulator."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WORKTREE = Path(__file__).resolve().parents[2]
STUDY = ROOT/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT = STUDY/'viscdf_round23'
OLD = STUDY/'viscdf_round22'
TMP = ROOT/'.runtime_tmp/viscdf_round23'
DISK = OUT/'disk_v2'
TMP.mkdir(parents=True,exist_ok=True)
for _temporary_variable in ('TMPDIR','TMP','TEMP'):
    os.environ[_temporary_variable]=str(TMP)
F0_SOURCE = ROOT/'.runtime_tmp/c629_build/phase_e_exact/tree'
JOINTS = ['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
FRAMES = [f'{link}_sensor{s}_tof_link' for link in ('link2','link3','link4','EE') for s in (1,2)]
ACCELERATION = [3.,3.,4.,4.,6.,6.,6.]
WINDOWS = ['c632f0002e1retry2','c632f0005e1retry1','c632f0006e1',
           'c632f0010e1','c632f0007d1retry1','c632f0015n1']
SWITCHES = ['CARE_BRAKE_AWARE_SIGNOFF','CARE_BRAKE_AWARE_MONITOR',
            'CARE_STOP_OUTPUT_LATCH','CARE_REALTIME_GLOBAL_STOP',
            'CARE_VISCDF_AUDIT_LOG','CARE_VISCDF_ONLY_VIEW_SEARCH']
SWITCHES += ['CARE_COMMAND_AUDIT_LOG','CARE_MODEL_PAYLOAD_AUDIT_LOG']
SWITCHES += ['CARE_MAP_USE_AUDIT_LOG']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def protocol():
    return dict(round=23,branch='research/viscdf-fplus-round23',
        baseline_commit='b06ee84e0329c82db65550891921f287e4283eeb',
        archived_612_commit='5c520975dee8a2ad1cff47147fe9511d14d2997b',
        preserved_612_stop_sha256=sha(STUDY/'612_round21/online_stop.json'),
        controller='ROS stock velocity_controllers/JointGroupVelocityController',
        expiring_controller_permitted=False, V2_approval='not approved; skipped this round',
        default_switches={s:False for s in SWITCHES},
        formal_view_search='unchanged F0 VisCDF plus original analytical FOV/LOS',
        h_m=.005,acceleration_rad_s2=ACCELERATION,prior_cells_at_case014=1227,
        mask_cells=22,floor_prior=False,seed=2026112620,window_sim_s=60,
        revision='round23 continuation2',brake_model='TB1',TB1_user_approved=True,
        cancelled=['B4','complete historical decision replay','V2 training'],
        priorities=['ST','R-A','R-B','P1','P2','P3','P4'],P1_P2_independent=True,
        command_chain=['local SCP/signoff/commit','tracker','100Hz limiter','stock controller','writeSim'],
        preserve_native_VBC_m=.020,preserve_native_GCDF_m=.010,
        HO_seed=2026120423,formal_start_limit=20,count_prearm_exclusions=False,
        non_motion_start_limit=10,rehearsal_limit=3,
        formal_start_definition='benchmark arm followed by at least one committed-trajectory motion command at tracker producer',
        controller_mismatch_counts_as_start=False,
        first_gazebo_limit_bytes=76_000_000_000,first_task_limit_bytes=70_000_000_000,
        storage_limit_bytes=100_000_000_000,pause_above_bytes=92_000_000_000,
        startup_estimate_bytes=1_300_000_000,reserve_bytes=10_000_000_000,
        disk_period_s=2,disk_max_gap_s=4,whole_scan_max_age_s=120,
        no_Gazebo_with_large_A1_or_V2=True,no_component_release=True,
        global_stop_conditions=['d_min<h','contact','original_output_after_predicted<h'],
        requirements={'F0L':['CB','DA','RH','DK'],'F+':['CB','DA','RH','TB1','S1','S2','S3','S4','DK']})

if __name__=='__main__':
    target=OUT/'protocol.json'
    if target.exists(): raise SystemExit('Refuse to overwrite existing protocol')
    save(target,protocol());print(target)
