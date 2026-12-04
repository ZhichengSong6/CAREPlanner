"""Round22 measured1ms geometry and native outcome records, read-only."""
import argparse
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from common import ROOT,WORKTREE,OUT,STUDY,JOINTS,sha,save

PHYSICS=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
LINKS=['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']


def native_grids(bag):
    import rosbag
    rows=[]
    with rosbag.Bag(str(bag)) as b:
        for _,m,t in b.read_messages(topics=['/care_planner/diagnostics/tracking_evidence']):
            fields={f.name:f for f in m.fields};field=fields['state']
            if (m.height,m.width,field.count)!=(38,38,23):raise RuntimeError('Unexpected actual grid shape')
            state=np.ndarray((38,38,23),np.uint8,buffer=m.data,offset=field.offset,
                strides=(m.row_step,m.point_step,1)).copy().reshape(-1)
            version=0
            if 'care_snapshot_version' in fields:
                words=np.frombuffer(m.data,dtype='<u4',count=2,offset=fields['care_snapshot_version'].offset)
                version=int(words[0])+(int(words[1])<<32)
            rows.append((m.header.stamp.to_nsec(),t.to_nsec(),state,version))
    rows.sort(key=lambda r:r[0]);return rows


def csv_messages(path,lo,hi):
    if not path.exists():return []
    with path.open() as f:
        rows=csv.DictReader(f);return [(int(r['%time']),r.get('field.data','')) for r in rows if lo<=int(r['%time'])<=hi]


def runs(flag,dt):
    longest=cur=total=0.
    for b,d in zip(flag,dt):
        if b:cur+=d;total+=d;longest=max(longest,cur)
        else:cur=0.
    return float(total),float(longest)


def score(tag):
    dest=OUT/'windows'/tag;prepared=json.loads((dest/'prepared.json').read_text());rt=Path(prepared['folder'])/'baseline/fixed/runtime'
    row=json.loads((OUT/'windows/preregistration.json').read_text())['rows'][prepared['index']]
    clock=json.loads((OUT/'windows/timing'/tag/'task_clock.json').read_text());lo=clock['arm_clock_ns'];hi=lo+60_000_000_000
    summary=rt/'outputs/phase_e_r1_mainline_30'/('live_'+tag)/'case_summaries'/('phase_e_goal_'+row['case']+'.json')
    native=json.loads(summary.read_text());run=rt/'outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_'+row['case']+'_live_'+tag)/'run'
    bag=run/'geometry_observations.bag';grids=native_grids(bag)
    if not grids:raise RuntimeError('Actual grid recording missing')
    stamps=np.array([r[0] for r in grids],np.int64)
    phy=np.memmap(dest/'physics.bin',mode='r',dtype=PHYSICS);phy=phy[(phy['ns']>=lo)&(phy['ns']<=hi)].copy()
    if not len(phy) or phy['ns'][0]>lo+1_000_000 or phy['ns'][-1]<hi-1_000_000 or np.any(np.diff(phy['ns'])!=1_000_000):
        raise RuntimeError('Incomplete1ms physical window, cannot claim full-window safety')
    # Pair each pre/post state with its physical-time preceding published map.
    times=np.repeat(phy['ns'],2);times[::2]-=1_000_000
    q=phy['states'].reshape(-1,14)[:,:7].copy();dq=phy['states'].reshape(-1,14)[:,7:].copy()
    valid=(times>=lo)&(times<=hi);times=times[valid];q=q[valid];dq=dq[valid]
    index=np.searchsorted(stamps,times,'right')-1
    if np.any(index<0):raise RuntimeError('Missing map preceding physical state')
    maskfile=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json';mask=json.loads(maskfile.read_text())
    ids=np.array([np.ravel_multi_index(v['index'],(38,38,23)) for v in mask['voxels']],np.int32)
    if len(set(ids))!=22:raise RuntimeError('Mask not22 cells')
    libpath=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so';lib=ct.CDLL(str(libpath));lib.wg_error.restype=ct.c_char_p
    a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.wg_init.argtypes=[ct.c_char_p];lib.wg_batch.argtypes=[a,ct.c_int,b,i,ct.c_int,a,i,i]
    lib.wg_used.argtypes=[a,ct.c_int,b,ct.c_double,b]
    if lib.wg_init(str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').encode()):raise RuntimeError(lib.wg_error().decode())
    distance=np.empty(len(q));cells=np.empty(len(q),np.int32);links=np.empty(len(q),np.int32);begin=time.monotonic()
    from round19_snapshots import blob,backing
    full_container,full_index=backing(dest/'float_map')
    snapshots={r['sha256']:r for r in map(json.loads,Path(full_index).read_text().splitlines())}
    views={r['snapshot_key']:r for r in map(json.loads,(dest/'float_map.versions.jsonl').read_text().splitlines())}
    tracking={int(r['map_version']):r['snapshot_key'] for r in map(json.loads,(dest/'float_map.tracking.jsonl').read_text().splitlines())}
    dependency=np.zeros(33212,np.uint8);missing_prior_versions=set();eligible_cache={}
    boundaries=np.r_[0,np.flatnonzero(np.diff(index))+1,len(index)]
    for n,(left,right) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        if lib.wg_batch(np.ascontiguousarray(q[left:right]),right-left,grids[index[left]][2],ids,len(ids),distance[left:right],cells[left:right],links[left:right]):
            raise RuntimeError(lib.wg_error().decode())
        version=grids[index[left]][3]
        if version not in eligible_cache:
            if version not in tracking or tracking[version] not in views:
                missing_prior_versions.add(version);eligible=None
            else:
                snapshot=views[tracking[version]];record=snapshots[snapshot['sha256']]
                payload=blob(full_container,record['offset'],record['sha256'])
                if len(payload)!=57+33212*135:raise RuntimeError('Full floating map schema differs')
                confidence=np.ndarray((33212,),'<f4',buffer=payload,offset=57+12,strides=(135,))
                bootstrap=np.ndarray((33212,),'<f4',buffer=payload,offset=57+16,strides=(135,))
                occupancy=np.ndarray((33212,),'<f4',buffer=payload,offset=57+28,strides=(135,))
                eligible=np.asarray((bootstrap>.5)&(confidence<=.5)&(occupancy<=.5),np.uint8);eligible[ids]=0
            if len(eligible_cache)>32:eligible_cache.clear()
            eligible_cache[version]=eligible
        eligible=eligible_cache[version]
        if eligible is not None and lib.wg_used(np.ascontiguousarray(q[left:right]),right-left,eligible,.02,dependency):
            raise RuntimeError(lib.wg_error().decode())
        if n%500==0:print(tag,'physical geometry',right,'/',len(q),'wall_s',round(time.monotonic()-begin,1),flush=True)
    worst=int(np.argmin(distance));dmin=max(0.,float(distance[worst]));contact=int(np.count_nonzero(phy['contacts']))
    np.savez_compressed(dest/'physical_distances.npz',t_ns=times,q=q,dq=dq,distance_signed_m=distance,cell=cells,link=links,grid_index=index)
    # Independently cross-check one native closest-point result against the
    # already validated all-points ABI; this is an actual geometry check.
    from b3_probe import Probe
    point=np.array([-.95,-.95,0.])+np.array(np.unravel_index(cells[worst],(38,38,23)))*.05
    exact=Probe().distances(q[worst],point[None])[0,0].min()
    if abs(exact-distance[worst])>1e-10:raise RuntimeError('Offline/native material distance disagreement')
    dt=np.minimum(np.diff(phy['ns'])*1e-9,.001);speed=np.max(abs(phy['states'][:,:7+7][:,7:14]),axis=1)
    near,longest=runs(speed[:-1]<=.01,dt)
    success_ns=lo+int(native['time_to_success_s']*1e9) if native.get('task_success') else hi
    before=phy['ns'][:-1]<=success_ns;near_before,stall_before=runs((speed[:-1]<=.01)&before,dt)
    # Native execution negatives are counted from all actual CSV receipts.
    execution=csv_messages(run/'execution_vbc_summary.csv',lo,hi)
    negatives=[(t,s) for t,s in execution if 'has_violation=1' in s]
    logdir=rt/'logs/c5_5_vbc_gcdf_regime'/('phase_e_goal_'+row['case']+'_live_'+tag)
    trackerlog=logdir/'low_level_tracker.log';text=trackerlog.read_text(errors='replace') if trackerlog.exists() else ''
    stop_lines=[line for line in text.splitlines() if '[TRACKING_STOP_SWEEP]' in line or '[TRACKING_ERROR_STOP]' in line]
    # Seven categories describe the unified brake predictor, absent in F0.
    # Report native other stops separately instead of relabeling them.
    categories={str(k):0 for k in range(1,8)}
    monitor=[]
    for line in (dest/'monitor_summary.jsonl').read_text().splitlines():
        s=json.loads(line)['summary']
        if 'backlog_sim_s=' in s:monitor.append(float(s.split('backlog_sim_s=')[1]))
    original=dest/'f0_after_negative.jsonl';after=len(original.read_text().splitlines()) if original.exists() else 0
    from compute_fixed_mount_mask import RobotGeometry
    from round16_retained import mount
    geometry=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');s6=mount(geometry,q,mask)
    s6.update(passed=not s6['violations'],samples=len(q),mask_sha256=sha(maskfile));save(dest/'S6.json',s6)
    # A snapshot join is meaningful only for saved signoffs. F0 native full
    # maps remain retained, while the new B3 audit stream is correctly absent.
    result=dict(tag=tag,case=row['case'],stack=row['stack'],scene=row['scene'],valid=True,
        reached=bool(native.get('task_success')),arrival_sim_s=native.get('time_to_success_s'),final_distance_cm=100*native['final_position_error_m'],
        near_static_s=near,longest_near_static_s=longest,near_static_before_success_s=near_before,longest_stagnation_before_success_s=stall_before,
        braking_layer_limited_s=0.,brake_categories=categories,brake_category_scope='B3 predictor disabled in F0; native tracking-stop log lines separately retained',
        native_tracking_stops=stop_lines,execution_negative_receipts=len(negatives),
        d_min_m=dmin,raw_min_signed_m=float(distance[worst]),penetration_upper_mm=25-1000*dmin/np.sqrt(3),
        worst=dict(sim_ns=int(times[worst]),link=LINKS[int(links[worst])],cell=int(cells[worst]),point_m=point.tolist()),
        physical_frames=len(phy),physical_pre_post_samples=len(q),moving_contact_frames=contact,original_continuations=after,
        native_execution_predictions_below_h=0 if not (dest/'f0_native_negative.jsonl').exists() else len((dest/'f0_native_negative.jsonl').read_text().splitlines()),
        stop_timing_scope='F0 native summaries lack a decision-emission timestamp; source-stamped subsequent original tracker records are retained; exact publisher-to-receiver gap is unmeasured.',
        observation_count=None,observation_hits=None,prior_dependency_cells=int(dependency.sum()) if not missing_prior_versions else None,
        prior_dependency_definition='F0 measured moving material within20mm of a bootstrap-FREE cell while its exact native snapshot sensor confidence<=.5 and occupancy<=.5; excludes22 fixed mask cells. This is measured use, not an inferred signoff request.',
        prior_dependency_ids=np.flatnonzero(dependency).tolist(),prior_dependency_missing_map_versions=sorted(missing_prior_versions),
        sensor_prior_cells=json.loads((dest/'bootstrap.json').read_text())['free_cells'],S6_passed=s6['passed'],
        external_monitor_max_backlog_sim_s=max(monitor) if monitor else None,
        geometry_abi_sha256=sha(libpath),actual_grid_source_sha256=sha(bag),clock=clock,
        safety_pass=dmin>=.005 and contact==0 and after==0,
        native_summary_path=str(summary),raw_run_directory=str(run))
    save(dest/'result.json',result)
    if not result['safety_pass']:
        marker=OUT/'global_stop.json'
        if not marker.exists():
            with marker.open('x') as f:json.dump(dict(reason='offline_full_resolution_safety_violation',tag=tag,result=result),f)
    print(tag,'reached',result['reached'],'time',result['arrival_sim_s'],'dmin_mm',dmin*1000,'contacts',contact,'continuations',after,flush=True)
    return result


if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    p=argparse.ArgumentParser();p.add_argument('tag');a=p.parse_args();score(a.tag)
