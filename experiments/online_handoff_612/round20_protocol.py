"""Round20: approved R1 default, diagnostic-only R2, prospective safety/storage gates."""
import argparse, os
from pathlib import Path
from run_round8_regression import STUDY, load, save, immutable, digest
from project_storage_budget import record

W=Path(__file__).resolve().parents[2]
R1_SHA='77d983bfbdcbcecf5f72c8be97666a6e0e602b6dc75782628e53a8d08a616193'
OLD_SHA='fb9fc5df85b6f791aef9ea5e938b389e5de6d687d1c18354612b61f8dddb2c8b'

def stage(root):
    out=Path(root)/STUDY/'612_round20';out.mkdir(parents=True,exist_ok=True);return out

def enroll(root):
    out=stage(root)
    table=W/'src/care_confidence_map/config/brake_start_envelope_r1.json'
    if digest(table)!=R1_SHA:raise ValueError('Approved R1 bytes differ')
    immutable(out/'protocol.json',dict(baseline='b68f92d',mainline_R1_commit='1eb7739',mainline_table_sha256=R1_SHA,
        R2_replace_authorized=False,mainline_prior_cells=291,acceleration_rad_s2=[.5]*7,hard_floor_m=.005,
        diagnostic_only_switches=True,max_goal_armed_windows=13,first_gazebo_limit_bytes=78_000_000_000,
        pause_new_tasks_bytes=92_000_000_000,extra_growth_reserve_bytes=10_000_000_000,
        global_online_stop=['any task contact','any task measured d_min<h including frozen and XR','nominal continuation after prediction<h'],
        calibration_stop='Any calibration contact pauses calibration; only zero-contact trials enter fit or validation',
        evidence_decay_changed=False,retention='No unique input deletion before all R20 requested derivatives; all new minimum originals through inline report'))
    return out

def enabled(name):
    if os.environ.get(name)!='true':raise RuntimeError(name+' defaults off')

def gazebo_gate(root,expected_bytes=3_000_000_000,calibration=False):
    out=enroll(root)
    if (out/'online_stop.json').exists():raise RuntimeError('Round20 global online stop')
    if calibration and (out/'calibration_stop.json').exists():raise RuntimeError('Round20 calibration paused')
    current=record(root,reserve=expected_bytes+10_000_000_000,label='round20_task_space_reservation')
    if current['project_bytes']>92_000_000_000:raise RuntimeError('Round20 pause new tasks above92GB')
    first=out/'disk/first_gazebo_gate.json'
    if not first.exists():
        if current['project_bytes']>78_000_000_000:raise RuntimeError('First Gazebo task requires project<=78GB')
        immutable(first,current)
    return current

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--gate',action='store_true');a=p.parse_args()
    print(gazebo_gate(a.workspace) if a.gate else enroll(a.workspace))
