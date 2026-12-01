"""Native free-cell snapshots and strict-shadow physical minima for retained windows."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID,states_from_grid
from score_hard_floor import POINT_GRID,SHADOW_GRID,states_from_point_grid,score as floor
from run_round8_regression import STUDY,load,save


def analyze(root):
    out=root/STUDY/'612_round15';reports=[]
    for attempt in sorted(out.glob('*/attempts/*.json')):
        for entry in load(attempt):
            if not entry.get('armed') or entry.get('native_locked_prior_cells')!=[1227] or not entry.get('archive_sha256'):continue
            tag=entry['tag'];dest=out/'evidence'/tag/'summary.json'
            if dest.exists():reports.append(load(dest));continue
            row=entry['registered'];folder=attempt.parents[1];clock=load(folder/'timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
            topic=POINT_GRID if row['pipeline']=='phase_e' or row.get('record_map_points') else GRID
            shadow_topic=SHADOW_GRID
            if row.get('diagnostic_grid') and 'S' in row.get('restore_groups',[]):
                topic='/care_planner/diagnostics/tracking_evidence';shadow_topic='/care_planner/diagnostics/tracking_strict_shadow'
            samples={s:None for s in (.5,1.,5.)};prior=None
            with ZipFile(archive) as z:
                with open_bag(z.read('run/geometry_observations.bag')) as bag:
                    for _,m,_ in bag.read_messages(topics=[topic]):
                        at=m.header.stamp.to_nsec()
                        if at>lo+5_300_000_000:break
                        state=states_from_point_grid(m) if topic==POINT_GRID else states_from_grid(m)
                        if at<=lo:prior=int((state==1).sum())
                        for s in samples:
                            if at<=lo+round(s*1e9):samples[s]=dict(stamp_ns=at,free=int((state==1).sum()))
            strict=None;scope=None
            try:
                directory=out/'strict'/tag;existing=directory/(tag+'_summary.json')
                strict=load(existing) if existing.exists() else floor(root,tag,directory,grid_topic=shadow_topic,
                    mask_path=root/STUDY/'612_round13/frozen_mount_voxels.json' if row['pipeline']=='phase_e' else None,
                    interval_ns=(lo,lo+60_000_000_000))
            except ValueError as error:
                if str(error)!='Missing native maps or physical joint samples':raise
                scope='The restored/frozen process did not publish a strict tracking grid; no value is inferred.'
            record=dict(tag=tag,map_topic=topic,native_initial_free_cells=prior,free_samples=samples,
                strict_d_min_m=strict['d_min_m'] if strict else None,strict_scope=scope,
                missing_native_map=all(v is None for v in samples.values()))
            save(dest,record);reports.append(record);print(tag,record['free_samples'],'strict',record['strict_d_min_m'],flush=True)
    save(out/'evidence/summary.json',dict(windows=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
