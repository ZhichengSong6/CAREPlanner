"""Prepare reviewable frozen deployments, then run only registered round22 windows."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
from round22_common import ROOT,WORKTREE,F0_SOURCE,OUT,STUDY,SWITCHES,sha,save

ARCHIVE=ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'
BASE=ROOT/'experiments/unknown_task_lookahead_20261117'
sys.path.extend([str(ARCHIVE),str(BASE/'revisions/terminal_brake_followup'),str(BASE)])
sys.path.append(str(WORKTREE/'src/egocentric_arm_planner/scripts'))


def immutable(p,d):
    if p.exists():
        if json.loads(p.read_text())!=d:raise RuntimeError('Immutable registration/build changed '+str(p))
    else:save(p,d)


def register():
    base=json.loads((STUDY/'612_round19/c/native_xf_exact.json').read_text())
    targets={'trajectory_execution_manager_node','velocity_qp_mpc_waypoint_node',
             'trajectory_vbc_selector_temporal_cluster_node','libcare_velocity_controller.so'}
    for stack,tree in [('F0',F0_SOURCE),('Fplus',WORKTREE)]:
        d=copy.deepcopy(base);d['source_tree']=str(tree);d['round22_stack']=stack
        # Pin every installed scientific source, including new optional helpers.
        d['changed_sources']={str(f.relative_to(tree)):sha(f) for namespace in ('src','scripts')
             for f in (tree/namespace).rglob('*') if f.is_file() and f.suffix in ('.py','.cpp','.hpp','.h','.yaml','.launch','.urdf','.xml','.bash','.sh') and '__pycache__' not in f.parts}
        d['pristine_sha256']={k:v for k,v in base['pristine_sha256'].items() if (tree/k).exists()}
        if stack=='Fplus':
            for k,v in d['binaries'].items():
                if Path(k).name in targets:
                    p=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native'/Path(k).name
                    v.update(file=str(p),sha256=sha(p))
        immutable(OUT/'c'/('native_'+stack+'.json'),d)
        deploy=ROOT/'.runtime_tmp/viscdf_round22'/(stack+'_deploy');deploy.mkdir(parents=True,exist_ok=True)
        if not (deploy/'tree').exists():(deploy/'tree').symlink_to(tree,target_is_directory=True)
        (deploy/'native').mkdir(exist_ok=True)
        planner=Path(d['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file'])
        if not (deploy/'native'/planner.name).exists():(deploy/'native'/planner.name).symlink_to(planner)
    original=json.loads((STUDY/'612_round19/windows_exact/preregistration.json').read_text())['rows'][0]
    rows=[]
    for stack,cases in [('Fplus',['014']*3+['002','005','006','010','007','015']),('F0',['002','005','006','010','007','015'])]:
        for i,case in enumerate(cases):
            row=copy.deepcopy(original)
            row.update(round=22,series='windows',stage='windows',group='fp' if stack=='Fplus' else 'f0',
                stack=stack,case=case,scene={'007':'detour_box','015':'nonblocking_box'}.get(case,'baseline'),
                repeat=i+1 if case=='014' else 1,kind='main',window_sim_s=60.,seed=2026112620,
                runtime_build_dir=str(ROOT/'.runtime_tmp/viscdf_round22'/(stack+'_deploy')),
                native_record='native_'+stack+'.json')
            # This cohort has its own attestation; remove legacy policy dispatch selectors.
            for key in ('geometry_revision','round19_inventory_revision'):row.pop(key,None)
            rows.append(row)
    immutable(OUT/'windows/preregistration.json',dict(round=22,formal_start_limit=15,rows=rows))
    return rows


def prepare(index,attempt=1):
    rows=register();row=rows[index]
    from run_round11_b import tag_for,arguments
    tag=tag_for(row,attempt);dest=OUT/'windows'/tag
    if (dest/'prepared.json').exists():return json.loads((dest/'prepared.json').read_text())
    _,cmd,env=arguments(ROOT,OUT/'windows',OUT/'windows/preregistration.json',row,tag)
    os.environ.update(env)
    os.environ.update(CARE_ROUND22_PREPARATION='true',CARE_DIAG_REBIND_RETAINED_MANIFEST='true',
        CARE_ROUND11_PREARM_WALL_S='180',CARE_ROUND11_TIMING_OPT='true')
    import run_realtime_timing_diagnostic as realtime
    captured=[]
    def capture(folder,window,changes):
        record=dict(index=index,tag=tag,folder=str(folder),window=window,changes=changes,
            environment={k:v for k,v in os.environ.items() if k.startswith('CARE_') or k in ('DISPLAY','XAUTHORITY','PYTHONPATH')},
            status='PREPARED_NO_GAZEBO',native_manifest_sha256=sha(OUT/'c'/row['native_record']))
        immutable(dest/'prepared.json',record);captured.append(record)
        return dest/'prepared.json'
    original_launch=realtime.launch_diagnostic;realtime.launch_diagnostic=capture
    from run_baseline import run_window
    try:
        run_window(ROOT,tag,'empty' if row['scene']=='baseline' else 'clutter','p0',
            Path(row['runtime_build_dir'])/'native/local_sparse_scp_planner_node',source_tree=Path(row['runtime_build_dir'])/'tree')
    finally:realtime.launch_diagnostic=original_launch
    if len(captured)!=1:raise RuntimeError('Did not capture exactly one prepared deployment')
    return captured[0]


def gate(record):
    from round22_start_gate import assert_no_global_stop
    assert_no_global_stop(OUT/'global_stop.json')
    row=json.loads((OUT/'windows/preregistration.json').read_text())['rows'][record['index']]
    required=['B3/qualification.json','S1/assessment.json','S2/real_stops.json','S2/boundary.json',
              'S3/actual_frozen_flags/assessment.json','S4/selftest_final/assessment.json',
              'switch_off/source_projection.json','switch_off/output_boundaries.json','switch_off/continuity.json',
              'switch_off/neural_and_search.json','switch_off/learned_only_search.json','audit_logger_test/assessment.json']
    if row['stack']=='F0':
        # Explicit user fallback2.5. Keep native frozen policy untouched; only
        # the external real-time global-stop observer and disk gate apply.
        qualification=json.loads((OUT/'B3/qualification.json').read_text())
        if qualification['passed']:raise RuntimeError('This fallback is only for failed B3 qualification')
        required=['S4/selftest_final/assessment.json']
    receipts={}
    for name in required:
        p=OUT/name;d=json.loads(p.read_text())
        if not (d.get('passed') is True):raise RuntimeError('Unpassed required gate '+name)
        receipts[name]=sha(p)
    d=json.loads((OUT/'disk/live.json').read_text())
    if time.time_ns()-d['wall_ns']>15e9 or d['project_upper_bytes']+14e9>100e9 or d['project_upper_bytes']>92e9:
        raise RuntimeError('Disk budget not fresh/adequate')
    ledger=OUT/'windows/starts.jsonl';entries=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    exempt=OUT/'windows/pre_gazebo_failures.json'
    exempt_tags=set(json.loads(exempt.read_text())['tags']) if exempt.exists() else set()
    if sum(e['tag'] not in exempt_tags for e in entries)>=15 or any(e['tag']==record['tag'] for e in entries):raise RuntimeError('Formal start limit or duplicate start')
    manifest=OUT/'c'/row['native_record']
    if sha(manifest)!=record['native_manifest_sha256']:raise RuntimeError('Build changed after preparation')
    build=json.loads(manifest.read_text())
    for rel,value in build['changed_sources'].items():
        if sha(Path(build['source_tree'])/rel)!=value:raise RuntimeError('Scientific source changed after freeze '+rel)
    for v in build['binaries'].values():
        if sha(v['file'])!=v['sha256']:raise RuntimeError('Scientific binary changed after freeze')
    return dict(tag=record['tag'],index=record['index'],wall_ns=time.time_ns(),receipts=receipts,disk=d,estimated_peak_growth_bytes=4_000_000_000,reserve_bytes=10_000_000_000,
                status='START_ATTEMPT',counting='Conservative: includes preflight failures, never silently retries')


def launch(index,attempt=1):
    from round22_start_gate import assert_no_global_stop
    record=prepare(index,attempt);entry=gate(record)
    with (OUT/'windows/starts.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n');f.flush();os.fsync(f.fileno())
    os.environ.update(record['environment'])
    import run_realtime_timing_diagnostic as realtime
    receipt=realtime.launch_diagnostic(Path(record['folder']),record['window'],record['changes'])
    actual=json.loads(Path(receipt).read_text())
    if actual.get('status')!='COMPLETE' or not actual.get('result',{}).get('valid_window'):
        raise RuntimeError('A preparation receipt cannot stand in for a completed task window')
    save(OUT/'windows'/record['tag']/'completed.json',dict(receipt=str(receipt),wall_ns=time.time_ns()))
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','prepare','launch']);p.add_argument('index',type=int,nargs='?',default=0);p.add_argument('--attempt',type=int,default=1);a=p.parse_args()
    sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
    print({'register':register,'prepare':lambda:prepare(a.index,a.attempt),'launch':lambda:launch(a.index,a.attempt)}[a.action](),flush=True)
