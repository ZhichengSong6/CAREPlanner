"""Diagnostic R0/R calibration: full-source fitting precedes independent exposure."""
import argparse
import copy
import fcntl
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import yaml
import brake_start_trials as trials
from brake_start_envelope import fit, measure, monotone
from round16_calibration import independent_audit
from round17_protocol import W, stage, enroll, enabled, sha
from run_round8_regression import STUDY, immutable, load, save
from unified_margin import JOINTS
from project_storage_budget import record


def design(root, setting, cohort):
    out = stage(root) / 'calibration' / setting
    path = out / cohort / 'design.json'
    if path.exists():
        return out, load(path)
    acceleration = [3.,3.,4.,4.,6.,6.,6.] if setting == 'R' else [.5] * 7
    previous = trials.ACCEL
    try:
        trials.ACCEL = 3. if setting == 'R' else .47
        d = trials.design(root, W, path, 200 if cohort == 'main' else 70,
                          6271701 + (100 if setting == 'R' else 0) + (10 if cohort != 'main' else 0), cohort)
    finally:
        trials.ACCEL = previous
    rng = np.random.default_rng(d['seed'] + 1)
    g = trials.RobotGeometry(W / trials.MODEL)
    bounds = trials.joint_limits(g)
    # Independent configurations differ from every historical training pose.
    # Direction/range/ground are screened again before any exposure.
    if cohort != 'main':
        for row in d['rows']:
            q = np.asarray(row['q_initial'])
            row['q_initial'] = np.clip(q + rng.uniform(-.004, .004, 7),
                                      bounds[:, 0] + .11, bounds[:, 1] - .11).tolist()
        frozen = load(out / 'brake_start_envelope.json')
        caps = np.array([frozen['links'][l]['max_calibrated_speed_mps'] for l in d['links']])
        lever = np.array([d['lever_m'][l] for l in d['links']])
        for row in d['rows']:
            gain = lever @ abs(np.array(row['direction']))
            row['peak_rad_s'] = min(row['peak_rad_s'], float(np.min(.75 * caps / np.maximum(gain, 1e-15))))
            if row['kind'] != 'early_stop':
                row['planned_trigger_phase_s'] = row['peak_rad_s'] / row['acceleration'] + .105
    trials.screen_design(d, g)
    for row in d['rows']:
        if row['kind'] == 'early_stop':
            row['planned_trigger_phase_s'] = min(row['planned_trigger_phase_s'],
                                                  row['peak_rad_s'] / row['acceleration'] + row['plateau_s'] / 2)
    d.update(diagnostic_only=True, control_acceleration_limits_rad_s2=acceleration,
             reference_acceleration_rad_s2=3. if setting == 'R' else .47,
             diagnostic_normalize_native_preemption=setting == 'R')
    if setting == 'R':
        cfg = yaml.safe_load((W / 'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
        cfg['mpc']['joint_acceleration_limits'] = dict(zip(JOINTS, acceleration))
        config = out / 'frozen_tracking.yaml'
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        d.update(diagnostic_tracking_config=str(config), diagnostic_tracking_config_sha256=sha(config))
    if cohort != 'main':
        training = load(out / 'main/design.json')
        old = {tuple(r['q_initial']) for r in training['rows']}
        if any(tuple(r['q_initial']) in old for r in d['rows']):
            raise ValueError('Independent pose equals a fit pose')
        immutable(out / cohort / 'pre_exposure.json', dict(
            frozen_sha256=sha(out / 'brake_start_envelope.json'), seed=d['seed'],
            exact_pose_overlap=0, fit_seed=training['seed'],
            independent=True, speed_rule='Prospectively at most75% of frozen per-link domain, all actual overruns still reported'))
    immutable(path, d)
    return out, d


def collect(root, setting, cohort, limit):
    enabled('CARE_ROUND17_CALIBRATION')
    enroll(root)
    out, d = design(root, setting, cohort)
    if cohort != 'main' and sha(out / 'brake_start_envelope.json') != load(out / 'freeze.json')['sha256']:
        raise ValueError('Frozen model changed')
    record(root, reserve=1_000_000_000, label='round17_calibration_' + setting + '_' + cohort)
    tracker = root / '.runtime_tmp/c626_resume/G2_Round16_F_resume/native/trajectory_execution_manager_node'
    os.environ.update(CARE_DIAGNOSTIC_RUN='true', CARE_DIAG_FROZEN_ACCEL='true',
                      CARE_CALIBRATION_TRACKER_FILE=str(tracker))
    from calibrate_brake_and_start import private_launch
    todo = [r['index'] for r in d['rows'] if not (out / cohort / 'trials' / ('%04d.json' % r['index'])).exists()]
    if limit:
        todo = todo[:limit]
    with (root / STUDY / '612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (stage(root) / 'online_stop.json').exists():
            raise RuntimeError('Round17 global online stop')
        if todo:
            private_launch(root, out, d, todo, cohort, 1)


def assess(root, setting, cohort):
    enabled('CARE_ROUND17_CALIBRATION')
    out, d = design(root, setting, cohort)
    files = sorted((out / cohort / 'trials').glob('*.json'))
    if len(files) != len(d['rows']):
        raise ValueError('Incomplete cohort')
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(measure, [(root, W, out, cohort, p) for p in files]))
    if cohort == 'main':
        # All600 are the fitting pool, including the old internal70/30 split.
        # Neither the independent cohort nor last round's failed holdout enters.
        model, _ = fit(out, d, records, 'v2')
        full = []
        with ProcessPoolExecutor(3) as pool:
            full = list(pool.map(independent_audit, [(out / cohort, p, model) for p in files]))
        corrections = []
        for link, tab in model['links'].items():
            for b, old in enumerate(tab['s_m']):
                if old is None:
                    continue
                cells = [c for trial in full for c in trial['cells'] if c['link'] == link and c['bin'] == b]
                # Full I1 ownership roles include delayed measured headers,
                # signed, issued and braking commands on the same material.
                required = max([old] + [1.2 * max(0., c['proved_material_upper_m'] -
                    (0. if c['source'].startswith('measured_header/') else tab['e_m'][b])) for c in cells])
                if b:
                    required = max(required, tab['s_m'][b-1])
                if required > old:
                    corrections.append(dict(link=link, bin=b, old_s_m=old, new_s_m=required))
                tab['s_m'][b] = required
                tab['r_m'][b] = model['hard_floor_m'] + tab['e_m'][b] + required
        model.update(version='round17_full_I1_fit', independent_validation_used=False,
                     full_source_fitting=dict(trials=len(full), source_age_max_s=.05,
                         roles='all audit_g2_material roles and contiguous physical settling', changes=corrections))
        save(out / 'brake_start_envelope.json', model)
        immutable(out / 'freeze.json', dict(sha256=sha(out / 'brake_start_envelope.json'),
                  fit_trials=len(files), fit_design_sha256=sha(out / cohort / 'design.json'),
                  independent_exposure_must_follow=True, full_source_audit_before_freeze=True))
    else:
        model = load(out / 'brake_start_envelope.json')
        with ProcessPoolExecutor(3) as pool:
            rows = list(pool.map(independent_audit, [(out / cohort, p, model) for p in files]))
        failed = [r for r in rows if not r['passed']]
        save(out / cohort / 'assessment.json', dict(trials=len(rows), passed=not failed,
             failed_trials=len(failed), outside_domain_trials=sum(bool(r['domain']) for r in rows),
             frozen_sha256=sha(out / 'brake_start_envelope.json'), validation_used_for_fit=False, rows=rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['enroll', 'collect', 'assess'])
    p.add_argument('workspace', type=Path)
    p.add_argument('--setting', choices=['R0', 'R'], required=True)
    p.add_argument('--cohort', choices=['main', 'independent'], default='main')
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if a.action == 'enroll':
        enroll(a.workspace); design(a.workspace, a.setting, a.cohort)
    elif a.action == 'collect':
        collect(a.workspace, a.setting, a.cohort, a.limit)
    else:
        assess(a.workspace, a.setting, a.cohort)
