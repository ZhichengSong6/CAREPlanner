"""Compute true physical safety before any data retirement or next start."""
import json
import re
import time
from pathlib import Path
import sys
import zipfile

import numpy as np

from common34 import OUT, ROOT, TMP, read, save, sha
from cube_inputs32 import source_world
from cube_measure32 import intersections
from physical_clearance import Geometry, PHYSICS


def physical_safety(tag):
    folder=OUT/'windows'/tag
    arm=int(read(OUT/'windows/timing'/tag/'task_clock.json')['arm_clock_ns'])
    physics=np.memmap(folder/'physics.bin',mode='r',dtype=PHYSICS)
    t=np.repeat(physics['ns'],2)
    t[::2]-=1_000_000
    keep=(t>=arm)&(t<=arm+60_000_000_000)
    times=t[keep]
    q=np.ascontiguousarray(physics['states'].reshape(-1,14)[keep,:7])
    if len(q)==0 or np.max(np.diff(np.unique(times)),initial=0)>1_000_000:
        raise RuntimeError('Incomplete physical geometry audit coverage')
    world=source_world(OUT,tag)
    geom=Geometry()
    objects,values,links=geom.distances(q,world)
    i,j=np.unravel_index(values.argmin(),values.shape)
    proof=dict(tag=tag,minimum_m=float(values[i,j]),link=geom.links[links[i,j]],object=objects[j],
                instant_ns=int(times[i]),physical_state_count=len(times),
                frozen_URDF_sha256=sha(ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
                world_sha256=world['sha256'],wall_ns=time.time_ns(),moving_bodies_only=True)
    save(OUT/'SAFETY'/f'{tag}.json',proof)
    if proof['minimum_m']<.005:
        save(OUT/'SAFETY/stop.json',dict(proof,reason='real_object_clearance_below_5mm'))
        raise RuntimeError('Measured real-object clearance fell below 5 mm')
    return proof


def trigger(mode, tag, raw):
    folder=OUT/'windows'/tag
    if mode=='EtP':
        path=folder/'viscdf_audit/etp_progress.jsonl'
        calls=0
        if path.exists():
            calls=sum(row.get('kind')=='gain_batch_completed' for row in (
                      json.loads(line) for line in path.read_text().splitlines() if line))
        return dict(kind='gain_batch_completed',count=calls,passed=calls>0)
    if mode=='F0L-KM':
        expected=read(folder/'KM_expected.json')
        prepared=read(folder/'prepared.json')
        private=Path(prepared['folder'])
        runtime=private/'baseline/fixed/runtime'
        log_paths=set((runtime/'logs').rglob('*.log'))
        log_paths.update((runtime/'outputs/cdf_model_ab'/f'{tag}_ros_logs').rglob('*.log'))
        log_paths.add(private/'supervisor.log')
        result=[]
        for log in sorted(p for p in log_paths if p.is_file()):
            for m in re.finditer(r'\[CARE_R34_KM\] initial_occ=(\d+) initial_free=(\d+) initial_unknown=(\d+)',
                                 log.read_text(errors='replace')):
                result.append(tuple(map(int,m.groups())))
        need=tuple(expected[k] for k in ('occupied','free','unknown'))
        from window_score import native_grids
        truth=np.fromfile(folder/'km_initial_lattice.bin',np.uint8)
        maps=native_grids(raw/'geometry_observations.bag')
        arm=read(OUT/'windows/timing'/tag/'task_clock.json')['arm_clock_ns']
        before_arm=[(stamp,int(np.count_nonzero(state!=truth))) for stamp,_,state,_ in maps if stamp<=arm]
        matching=[stamp for stamp,errors in before_arm if errors==0]
        return dict(kind='known_map_initialization',states=result,expected=need,
                    publications_before_arm=len(before_arm),exact_before_arm_matches=matching,
                    minimum_publication_cell_mismatches=min((e for _,e in before_arm),default=None),
                    passed=bool(matching) and (not result or set(result)=={need}))
    return dict(kind='unchanged_frozen_F0L',passed=True)


def finish(tag):
    folder=OUT/'windows'/tag
    prepared=read(folder/'prepared.json')
    plan=read(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][prepared['index']]
    if plan['known_map_diagnostic']:
        from km_records import enable
        enable()
    import finalize_window
    from window_score import native_grids
    from window_retention import process
    real=physical_safety(tag)
    folder=OUT/'windows'/tag
    result=finalize_window.run(tag,closed_review=True)
    active=read(folder/'prepared.json')
    r=read(Path(active['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][active['index']]
    raw=Path(result['raw_run_directory'])
    if (result['d_min_m'] is not None and result['d_min_m']<.005) or result['moving_contact_frames']:
        save(OUT/'SAFETY/stop.json',dict(tag=tag,reason='simulation_safety_endpoint'))
        raise RuntimeError('Simulation safety event')
    world=source_world(OUT,tag)
    box_ids=np.array(sorted({x['cell'] for x in intersections(world) if x['name']!='physical_ground'}),dtype=int)
    seen=np.zeros(len(box_ids),bool)
    clock=result['clock']
    for stamp,_,state,_ in native_grids(raw/'geometry_observations.bag'):
        if clock['arm_clock_ns']<=stamp<=clock['cutoff_ros_ns']:
            seen|=state[box_ids]==1
    real.update(free_cells_intersecting_box=int(seen.sum()),unknown_min_m=result['d_min_m'],
                contacts=result['moving_contact_frames'],continuations=result['original_continuations'])
    save(OUT/'SAFETY'/f'{tag}.json',real)
    from attribution29 import inspect as inspect_progress
    progression=inspect_progress(tag)
    physics=np.memmap(folder/'physics.bin',mode='r',dtype=PHYSICS)
    selected=physics[(physics['ns']>=clock['arm_clock_ns'])&(physics['ns']<=clock['cutoff_ros_ns'])]
    onset=np.flatnonzero(np.max(abs(selected['states'][:, :7]-selected['states'][0,:7]),axis=1)>=1e-3)
    first_motion=(int(selected['ns'][onset[0]])-clock['arm_clock_ns'])*1e-9 if len(onset) else None
    fields=(progression['last_hold_event'] or {}).get('fields',{})
    native_event=fields.get('event')
    classification=None
    if not result['reached']:
        if first_motion is None:
            classification='从未运动'
        elif native_event and ('repair' in native_event.lower() or 'hold_q' in native_event.lower()):
            classification='Q 或 R 保持'
        elif native_event and 'initial' in native_event.lower() and result['d_min_m'] is not None and result['d_min_m']<.020:
            classification='起点陷阱'
        elif progression['last_progress_1mm_s']<55:
            classification='局部卡住'
        else:
            classification='其他（到截止仍有进展）'
        save(OUT/'failure_causes'/f'{tag}.json',dict(tag=tag,checked=True,facility_failure=False,
             primary_name=classification,valid_result_is_final=True,evidence=progression))
    summary=dict(tag=tag,user_stack=r['user_stack'],scene_idx=r['generated_scene_index'],
         source_scene=r['source_scene'],actual_band=r.get('channel_actual_band'),
         reached=result['reached'],arrival_sim_s=result['arrival_sim_s'],
         min_goal_distance_cm=progression['best_error_cm'],last_progress_s=progression['last_progress_1mm_s'],
         last_hold_type=native_event,first_motion_s=first_motion,observations=result['observation_count'],
         failure=classification,physical_safety=real)
    if r['user_stack']=='EtP':
        from etp_metrics29 import run as measure_etp
        etp=measure_etp(tag)
        summary['decision_wall']=etp['full_exploration_decision_wall']
        summary['all_completed_decision_wall']=etp['all_completed_decision_wall']
    save(OUT/'RESULTS'/f'{tag}.json',summary)
    activated=trigger(r['user_stack'],tag,raw)
    save(OUT/'TRIGGER'/f'{tag}.json',activated)
    if r['rehearsal'] and not activated['passed']:
        raise RuntimeError('Rehearsal does not demonstrate the new component')
    audit=OUT/'decision_audit'/tag
    if r['planning_file_trace']:
        proof=read(folder/'NOLEAK.json')
        if not proof['qualified']:
            raise RuntimeError('Unqualified planning-node trace evidence')
        save(audit/'no_leak.json',proof)
        with zipfile.ZipFile(audit/'file_open_traces.zip','w',zipfile.ZIP_DEFLATED) as packet:
            for row in proof['trace_files']:
                path=Path(row['file'])
                if sha(path)!=row['sha256']:
                    raise RuntimeError('Original file-open trace changed')
                packet.write(path,path.name)
    manifest=audit/'round34_retained_audit.json'
    files=[dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size)
           for p in sorted(audit.rglob('*')) if p.is_file() and p!=manifest]
    if not files:
        raise RuntimeError('Missing post-window retained audit')
    save(manifest,dict(qualified=True,files=files))
    import window_retention
    window_retention.OUT,window_retention.TMP=OUT,TMP
    process(tag,manifest,round_number=34,retire_private=True)
    if r['rehearsal']:
        save(OUT/'qualification'/('R34_'+r['user_stack']+'.json'),
             dict(qualified=True,tag=tag,trigger=activated,native_manifest_sha256=active['native_manifest_sha256']))
    print('R34_SCORED',tag,result['reached'],real['minimum_m'],flush=True)


if __name__=='__main__':
    finish(sys.argv[1])
