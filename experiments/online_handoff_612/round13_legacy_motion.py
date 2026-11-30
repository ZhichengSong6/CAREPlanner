"""Measure successful frozen windows without inventing missing request dispositions."""
from pathlib import Path
import numpy as np
from run_round8_regression import STUDY,load,save
from slow_motion_attribution import archive_case
from round11_motion_metrics import motion


def report(root):
    directory=root/STUDY/'612_round13'
    for history in sorted((directory/'xf_conditions/attempts').glob('*.json')):
        matched=[r for r in load(history) if r.get('rtf') and r.get('initial_prior_records')]
        if not matched:continue
        row=matched[-1];tag=row['tag']
        native=load(root/'.runtime_tmp'/tag/'baseline/runs'/(tag+'.json'))['result']
        base=dict(timeline=dict(replacement_windows=[],replacement_events=[],requests=[]),
            state_evidence_waits=[],blocked_intervals=[],metrics=dict(M9_commits=native['commits']))
        _,archive,_=archive_case(root,tag)
        observed=motion(root,archive,directory/'xf_conditions/timing'/tag,base)
        # The raw scorer rejects these frozen tails because it cannot reconcile
        # every request's final disposition. Keep only independently observed
        # motion fields; an empty synthetic timeline is NEVER a zero metric.
        keep={key:value for key,value in observed.items() if key.startswith(('M2_','M3_')) or key in (
            'interval_ros_ns','sample_grid_ros_s','source_max_age_ros_s','durations_ros_s','physical_missing_bins')}
        physical=np.load(directory/'floor'/tag/(tag+'_physical.npz'))
        start=native['benchmark_window']['start_ros_ns'];arrival=native['benchmark_window'].get('first_qualified_pose_ros_ns')
        mid=start+(np.arange(6000)+.5)*10_000_000
        peak=np.max([np.abs(np.interp(mid,physical['t_ns'],v)) for v in physical['dq'].T],axis=0)
        keep.update(tag=tag,partial_metrics=True,request_dependent_metrics=None,
            missing_reason='Frozen terminal-tail planner disposition counters cannot be reconciled by the strict request scorer.',
            near_static_before_arrival_sim_s=float(((peak<=.01)&(mid<arrival)).sum()*.01) if arrival else None,
            near_static_after_arrival_sim_s=float(((peak<=.01)&(mid>=arrival)).sum()*.01) if arrival else None,
            qualified_for_release=False)
        out=directory/'diagnostic_metrics'/tag;save(out/'independent_motion.json',keep)
        print(tag,keep['M2_near_static_ros_s'],keep['near_static_before_arrival_sim_s'],keep['near_static_after_arrival_sim_s'])


if __name__=='__main__':
    import sys;report(Path(sys.argv[1]))
