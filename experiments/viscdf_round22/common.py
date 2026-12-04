"""Round 22 protocol and artifacts. Importing this module never starts ROS."""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WORKTREE = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT = STUDY / 'viscdf_round22'
F0_COMMIT = '9331b24'
F0_SOURCE = ROOT / '.runtime_tmp/c629_build/phase_e_exact/tree'
JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'wrist_joint1', 'wrist_joint2', 'wrist_joint3']
FRAMES = [f'{link}_sensor{s}_tof_link' for link in ('link2','link3','link4','EE') for s in (1,2)]
ACCELERATION = [3., 3., 4., 4., 6., 6., 6.]
SWITCHES = ['CARE_BRAKE_AWARE_SIGNOFF', 'CARE_BRAKE_AWARE_MONITOR',
            'CARE_STOP_OUTPUT_LATCH', 'CARE_REALTIME_GLOBAL_STOP', 'CARE_VISCDF_AUDIT_LOG']
SWITCHES += ['CARE_VISCDF_ONLY_VIEW_SEARCH']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def protocol():
    return dict(round=22, core='VisCDF', branch='research/viscdf-fplus-round22',
        baseline_commit=F0_COMMIT, archived_612_commit='5c52097',
        no_612_windows=True, no_training=True, no_component_release=True,
        brake_tables=dict(B0='fb9fc5df', B1='77d983bf', B2='28114faa', B3=None),
        disabled_tables=['B1','B2'], acceleration_rad_s2=ACCELERATION,
        h_m=.005, prior_cells=1227, mask_cells=22, floor_prior=False,
        seed=2026112620, window_sim_s=60., formal_attempt_limit=15,
        switches_default={s:False for s in SWITCHES},
        required_before_Fplus=['B3','S2','S3','S4','switch_replay','disk'],
        required_before_first_gazebo_project_bytes=76_000_000_000,
        storage_limit_bytes=100_000_000_000, startup_pause_bytes=92_000_000_000,
        window_estimate_bytes=1_000_000_000, storage_reserve_bytes=10_000_000_000,
        groups=[dict(name='F+014', tasks=['014']*3),
                dict(name='DEV-F+', tasks=['002','005','006','010','007','015']),
                dict(name='DEV-F0', tasks=['002','005','006','010','007','015'])],
        cancelled=['MC','F6','RP','AL','XL','LV5','PGprime'],
        stop_after_any_window_violation=True,
        preserved_old_stop=sha(STUDY/'612_round21/online_stop.json'),
        calibration_min=300, independent_min=300, upper20_min=60,
        near_zero_min=50, validation_correction_limit=1,
        A1_uniform_min=200000, A1_boundary_min=50000, A1_gradient_min=2000,
        A1_error_other_max_fraction=.1,
        global_stop_conditions=['d_min<h','contact','nominal_output_after_predicted<h'],
        initial_status={key:'pending' for key in ['A1','B3','S1','S2','S3','S4',
                        'switch_replay','windows','PGb','S6','DK','DR','BF']})


if __name__ == '__main__':
    save(OUT/'protocol.json', protocol())
    print(OUT/'protocol.json')
