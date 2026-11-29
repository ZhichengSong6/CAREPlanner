"""Pre-enroll independent planned stops on archived start poses before physical collection."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from brake_start_trials import ACCEL,MODEL,STUDY,RobotGeometry,joint_limits,pose_floor,profile,read
from calibrate_tracking_envelope import save_json,sha
from round9_physical_sources import W,groups


def enrollment(root):
    dest=root/STUDY/'612_round9/i5';dest.mkdir(parents=True,exist_ok=True)
    d=dest/'prospective_planned_hold';d.mkdir(exist_ok=True);target=d/'design.json'
    seed=6195017;template=root/STUDY/'612_round7/g1/main/design.json';base=read(template);geom=RobotGeometry(W/MODEL)
    model=read(root/STUDY/'612_round7/g1/v3_age50_brake_start.json');levers=np.array([r['lever_m'] for r in model['links'].values()]);caps=np.array([r['max_calibrated_speed_mps'] for r in model['links'].values()])
    rng=np.random.default_rng(seed);rows=[];lim=joint_limits(geom);qpool=np.asarray([r['q'] for r in base['poses']]);n=147
    for idx in range(n):
        for _ in range(500):
            which=int(rng.integers(len(qpool)));q=qpool[which];v=rng.normal(size=7);v/=np.max(np.abs(v))
            # Independent directions, amplitudes and exposure clocks. The higher
            # seventh of the design challenges faster planned decelerations.
            lo,hi=(.15,.55) if idx%7==6 else (.009,.15)
            peak=float(np.exp(rng.uniform(np.log(lo),np.log(hi))));plateau=float(rng.uniform(.14,.38));hold=float(rng.uniform(2.2,3.2))
            terminal=2*peak/ACCEL+plateau
            row=dict(index=idx,kind='planned_stop',split='prospective_planned_hold',pose=which,q_initial=q.tolist(),direction=v.tolist(),
                     acceleration=ACCEL,plateau_s=plateau,peak_rad_s=peak,requested_peak_rad_s=peak,
                     planned_stop_phase_s=terminal,planned_trigger_phase_s=terminal+hold,endpoint_hold_s=hold+.70,post_stop_hold_s=.20)
            end=profile(row,q)[-1][1]
            if (np.all((lim[:,0]+.08<=end)&(end<=lim[:,1]-.08)) and np.all(levers@np.abs(v)*peak<.97*caps)
                    and pose_floor(geom,row)>.004):break
        else:raise ValueError('Unable to pre-enroll a physically admissible hold')
        rows.append(row)
    result=dict(base,schema='care_i5_prospective_plan_hold_v1',cohort=d.name,seed=seed,rows=rows,
         planned_stops=n,minimum_completed_physical_planned_stops=100,source_pose_design_sha256=sha(template),
         enrollment='All 147 attempts count, including native rejection, preemption or missing physical settlement. A completed hold requires the original owner to reach planned zero velocity before intervention, and ≥50ms measured rest at ≤0.001 rad/s under its unchanged terminal reference. No model refit on holdout.')
    if target.exists() and result!=read(target):raise ValueError('The pre-registered design changed')
    if not target.exists():save_json(target,result)
    target.with_suffix('.sha256').write_text(sha(target)+'\n')
    def roster(cs):
        return [dict(cohort=c.name,index=r['index'],session=r['session'],owner=r['execution_stamp_ns'],sha=r['raw_npz_sha256'])
                for c in cs for f in sorted((c/'trials').glob('*.json')) for r in [read(f)]]
    fit=roster(groups(root,True));held=roster(groups(root,False)[:2]);unique=lambda rs:{r['sha'] for r in rs}
    if (len(unique(fit))!=1081 or len(unique(held))!=183 or unique(fit)&unique(held)):
        raise ValueError('Leaked or duplicate physical trial')
    split=dict(training=fit,independent_h2=held,prospective_design_sha256=sha(target),planned_trials=n,
        prospective_new_seed=seed,minimum_completed_stops=100,training_trial_count=len(fit),held_out_prior_trials=len(held),
        experimental_mode='Offline measured/reference candidate only. Private Gazebo acquisition after all I3 runs and authorization.')
    split_path=dest/'split.json'
    if split_path.exists() and read(split_path)!=split:raise ValueError('Different training or evaluation partition')
    if not split_path.exists():save_json(split_path,split)
    print(len(fit),len(held),sha(target),sha(split_path))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);enrollment(p.parse_args().workspace.resolve())
