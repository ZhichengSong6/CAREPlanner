"""Full-segment diagnostic screen; never turn an unavailable gate into a pass."""
import argparse, os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import yaml
from unified_margin import UnifiedMargin, UnsupportedSpeed, JOINTS
from compute_fixed_mount_mask import RobotGeometry
from score_hard_floor import nearest_unknown
from slow_motion_solves import trajectories
from round16_evidence import X, output, runtime, archive, metric, maps, signed_samples
from run_round8_regression import STUDY, load, save, digest


def analyze(root, tag):
    out=output(root)/'c'/tag; out.mkdir(exist_ok=True, parents=True)
    m, folder=metric(root, tag)
    timeline=load(folder/'window_scores'/(tag+'.json'))['timeline']
    g=RobotGeometry(runtime(root,tag)/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
    table_path=Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file'])
    receiving_urdf=runtime(root,'c625m1s014e1')/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    receiver=RobotGeometry(receiving_urdf)
    # Sensor launch formatting changes URDF bytes between stacks. Do not edit
    # the calibration identity to accommodate a donor: validate both collision
    # descriptions, then load the receiving table against its actual URDF.
    if (len(g.primitives)!=len(receiver.primitives) or
            any((p['name'],p['link'],p['type'],str(p['geometry'])) !=
                (r['name'],r['link'],r['type'],str(r['geometry'])) or
                not np.array_equal(p['origin'],r['origin'])
                for p,r in zip(g.primitives,receiver.primitives))):
        raise ValueError('Donor and receiving collision geometries differ')
    table=UnifiedMargin.load(table_path,receiving_urdf,JOINTS)
    links=list(table.rows)
    cfg=yaml.safe_load((root/'.runtime_tmp/c625m1s014e1/baseline/fixed/runtime/src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())['mpc']
    accel=np.array([cfg['joint_acceleration_limits'][j] for j in JOINTS])
    velocity=np.array([cfg['joint_velocity_limits'][j] for j in JOINTS])
    grid=maps(root,tag)
    with ZipFile(archive(root,tag)) as z: paths=trajectories(z,'committed_trajectory')
    records=[]
    for n, seg in enumerate(timeline['trajectories']):
        owner=seg['exec_ns']; dest=out/(str(owner)+'.json')
        if dest.exists(): records.append(load(dest)); continue
        t,q,v,a=signed_samples(paths[owner])
        ix=int(np.searchsorted(grid['stamps'],owner,side='right')-1)
        if ix<0: raise ValueError('No preceding native map')
        ds,cells=nearest_unknown(g,links,q,grid['states'][ix:ix+1],np.zeros(len(q),int))
        reserve=np.full(ds.shape,np.nan); speed=np.zeros(ds.shape)
        for li,link in enumerate(links):
            speed[:,li]=np.abs(v)@np.array(table.rows[link][0])
            for k, vv in enumerate(speed[:,li]):
                try: reserve[k,li]=table.at_speed(link,vv).r_m
                except UnsupportedSpeed: pass
        deficit=reserve-ds
        finite=np.isfinite(deficit); unsupported=int((~finite).sum())
        worst=np.unravel_index(np.nanargmax(deficit),ds.shape) if finite.any() else (0,0)
        c1=bool(np.any(abs(a)>accel+1e-8) or np.any(abs(v)>velocity+1e-8))
        c2=bool(unsupported or np.any(deficit[finite]>0))
        # c1 here independently proves a necessary dynamic bound, without
        # pretending that the unavailable receiving executable-limit service ran.
        checks={
            'c1':dict(status='reject' if c1 else 'partial',
                      reason='acceleration_or_velocity_bound' if c1 else 'executable_limit_model_not_replayed',
                      maximum_accel_rad_s2=np.max(abs(a),axis=0).tolist(),
                      maximum_velocity_rad_s=np.max(abs(v),axis=0).tolist()),
            'c2':dict(status='reject' if c2 else 'sampled_pass', unsupported_samples=unsupported,
                      violating_by_link={l:int(np.count_nonzero((deficit[:,j]>0)|~finite[:,j])) for j,l in enumerate(links)},
                      worst=dict(phase_s=float(t[worst[0]]),link=links[worst[1]],
                                 speed_mps=float(speed[worst]),distance_m=float(ds[worst]),
                                 reserve_m=float(reserve[worst]),deficit_m=float(deficit[worst]),
                                 cell=cells[worst].tolist())),
        }
        for gate in ('c3','c4','c5','c6','c7'):
            checks[gate]=dict(status='not_replayed',reason={
                'c3':'receiving learned GCDF evaluator and request envelope not yet replayed',
                'c4':'point VBC distance retained separately; exact temporal selector and wrist service not yet replayed',
                'c5':'counterfactual receiving clock/state/certificate ownership cannot be inferred from donor timestamps',
                'c6':'receiving online stop predictor not yet invoked on every donor state',
                'c7':'receiving execution-audit service not yet invoked on every donor segment'}[gate])
        # Source lookup found no independent robot/robot collision gate in the
        # receiving final pipeline. The offline PRM pair is a separate test.
        checks['c8']=dict(status='no_independent_gate_found',
                          reason='production planner/continuity source has no explicit robot/robot collision gate; GCDF is separate')
        record=dict(owner=owner,plan=seg.get('plan'),map_stamp_ns=int(grid['stamps'][ix]),
                    map_seq=int(grid['seqs'][ix]),checks=checks,samples=len(t),
                    point_vbc_minimum_m=float(ds.min()),map_lookup='latest published snapshot at segment signature',
                    sampled_dt_max_s=float(np.diff(t).max()),trajectory_source='frozen signed full segment including tail')
        np.savez_compressed(out/(str(owner)+'.npz'),t=t,q=q,v=v,a=a,distances=ds,reserve=reserve,
                            nearest_cells=cells,material_speed=speed)
        save(dest,record); records.append(record)
        print(tag,n+1,len(timeline['trajectories']),checks['c1']['status'],checks['c2']['status'],flush=True)
    counts={k:dict(Counter(r['checks'][k]['status'] for r in records)) for k in records[0]['checks']}
    result=dict(tag=tag,segments=len(records),checks=counts,records=records,
                receiver_acceleration_rad_s2=accel.tolist(),receiver_velocity_rad_s=velocity.tolist(),
                table_sha256=digest(table_path),
                only_gate_rejection='not identifiable until all receiving gates have been replayed',
                ordering='R first if c1 or c2 necessary-condition rejection reaches 50%; this screen does not skip other groups',
                scope='10ms nodal samples against source-stamped native frozen full maps; not a claim of complete receiving production certification')
    save(out/'summary.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--tag',choices=X);a=p.parse_args()
    if os.environ.get('CARE_CROSS_STACK_AUDIT')!='true':raise RuntimeError('CARE_CROSS_STACK_AUDIT defaults off')
    result=[analyze(a.workspace,t) for t in ([a.tag] if a.tag else X)]
    save(output(a.workspace)/'c/summary.json',dict(windows=result))
