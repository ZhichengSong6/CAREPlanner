"""Round34 invokes the fixed R32 launcher after isolated registration and gates."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types

from common34 import HERE, MONITOR, OUT, R32, ROOT, STUDY, TMP, WORKTREE, read, save, sha


def require_scope():
    import paths_config31 as config
    if os.environ.get('CARE_ROUND34_NAMESPACE_ACTIVE')!='1' or config.OUT!=OUT:
        raise RuntimeError('Launch isolation has not been initialized')
    previous=read(R32/'windows/c642pc019e1retry1/prepared.json')['environment']
    for key in ('DISPLAY','XAUTHORITY','CARE_RENDERER'):
        if key in previous:
            os.environ[key]=previous[key]
    if any((OUT/name).exists() for name in ('online_stop.json','contact_stop.json','SAFETY/stop.json')):
        raise RuntimeError('Round34 safety stop is latched')
    if not read(OUT/'DK/recheck/after/completed.json')['qualified']:
        raise RuntimeError('Post-retirement package has not been verified')
    from disk_accounting import wait_ready
    wait_ready()
    disk_check()


def disk_check(tag=None):
    from disk_accounting import reasons
    row=read(MONITOR)
    if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:
        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')
    if tag is not None and row.get('watch_tag')!=tag:
        raise RuntimeError('Disk sample does not cover prepared window')
    return row


def launch_counts():
    from launch_evidence import counts
    original=counts()
    # A scheduled experiment that armed and did not move is still a trial.
    trials=sum(row.get('arm_count')==1 and not row.get('rehearsal') for row in original['rows'])
    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])
    return dict(formal=trials,nonformal=others,pending=original['pending'],
                motion_emitting_formal=original['formal'],native_non_motion=original['non_motion'])


def install_km_geometry(row,tag):
    if not row['known_map_diagnostic']:
        return
    import numpy as np
    ix=np.indices((38,38,23)).reshape(3,-1).T
    x=ix*.05+[-.95,-.95,0.]
    occupied=ix[:,2]==0
    for box in row['generated_obstacles']:
        center=np.asarray(box['center_m']); half=np.asarray(box['size_m'])/2
        occupied|=(abs(x-center)<=half+.025+1e-12).all(axis=1)
    folder=OUT/'windows'/tag
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'km_initial_lattice.bin'
    payload=np.where(occupied,2,1).astype('u1').tobytes()
    if path.exists() and path.read_bytes()!=payload:
        raise RuntimeError('Diagnostic lattice changed')
    if not path.exists():
        path.write_bytes(payload)
    save(folder/'KM_expected.json',dict(occupied=int(occupied.sum()),free=int((~occupied).sum()),
        unknown=0,grid_sha256=sha(path),world_sha256=row['generated_world_sha256'],
        injected_into_mapper_only=True,not_a_candidate=True))
    os.environ['CARE_R34_KM_GRID']=str(path)


def prep(cohort,index,attempt):
    os.environ.update(CARE_ROUND25_COHORT=cohort,CARE_FILE_OPEN_AUDIT='false',
                      CARE_READINESS_DRAIN_PIPE='true')
    os.environ.pop('CARE_R34_KM_GRID',None)
    from register_windows import register
    from harness.round25_windows import prepare
    from run_round11_b import tag_for
    from readiness_pipe import install
    row=register(cohort)[index]
    tag=tag_for(row,attempt)
    install_km_geometry(row,tag)
    if row['known_map_diagnostic']:
        import round22_runtime
        observer=read(OUT/'DA/KM_observer_geometry.json')
        observer_file=Path(observer['file'])
        if (observer['qualified'] is not True or TMP/'KM_observer' not in observer_file.parents or
                sha(observer_file)!=observer['sha256']):
            raise RuntimeError('Known-map external observer geometry comparison is missing or invalid')
        previous=round22_runtime.install
        def install_geometry(root,runtime,definition,controls):
            previous(root,runtime,definition,controls)
            controls['environment']['CARE_R34_KM_GRID']=os.environ['CARE_R34_KM_GRID']
            controls['environment']['CARE_GEOMETRY_LIBRARY']=str(observer_file)
            save(OUT/'windows'/tag/'effective_controls.json',controls['environment'])
        round22_runtime.install=install_geometry
    install(OUT/'windows'/tag)
    record=prepare(index,attempt)
    if not Path(record['folder']).is_dir() or record['tag']!=tag:
        raise RuntimeError('Prepared runtime scope changed')
    if row['known_map_diagnostic'] and not record['environment'].get('CARE_R34_KM_GRID'):
        raise RuntimeError('Known-map input was not added to exact preparation')
    if row['known_map_diagnostic'] and record['changes'].get('CARE_GEOMETRY_LIBRARY')!=str(observer_file):
        raise RuntimeError('Known-map observer was not independently bound to the verified implementation')
    return record,row


def gated(record):
    from register_windows import register
    ledger=launch_counts()
    tag=record['tag']
    mode=read(Path(record['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][record['index']]
    if (ledger['pending'] or (mode['rehearsal'] and ledger['nonformal']>=8) or
            (not mode['rehearsal'] and (ledger['formal']>=65 or ledger['nonformal']>=8))):
        raise RuntimeError('Launch counter gate')
    if (OUT/'online_stop.json').exists() or (OUT/'contact_stop.json').exists() or (OUT/'SAFETY/stop.json').exists():
        raise RuntimeError('Latched safety stop')
    smokes=[(OUT/'SMOKE/qualified'/('%s_%02d.json'%(r['report_stack'],r['generated_scene_index'])))
            for r in register('SMOKE')]
    if not all(p.is_file() and read(p)['qualified'] for p in smokes):
        raise RuntimeError('Actual 16 configurations not qualified')
    if not read(OUT/'PREFLT/latest_static.json')['qualified']:
        raise RuntimeError('Current static checks not qualified')
    if not mode['rehearsal']:
        rh=OUT/'qualification'/('R34_'+mode['user_stack']+'.json')
        if not rh.is_file() or not read(rh)['qualified']:
            raise RuntimeError('Current actor rehearsal is not qualified')
    manifest=OUT/'c'/mode['native_record']
    if sha(manifest)!=record['native_manifest_sha256']:
        raise RuntimeError('Prepared native manifest changed')
    if mode['known_map_diagnostic']:
        observer=read(OUT/'DA/KM_observer_geometry.json')
        if (record['changes']['CARE_GEOMETRY_LIBRARY']!=observer['file'] or
                sha(observer['file'])!=observer['sha256']):
            raise RuntimeError('External diagnostic observer geometry changed after preparation')
    native=read(manifest)
    for rel,digest in native['changed_sources'].items():
        if sha(Path(native['source_tree'])/rel)!=digest:
            raise RuntimeError('Frozen source mismatch '+rel)
    for entry in native['binaries'].values():
        if sha(Path(entry['file']))!=entry['sha256']:
            raise RuntimeError('Frozen executable mismatch')
    for name,digest in record['observer_sources'].items():
        if sha(Path(name))!=digest:
            raise RuntimeError('Prepared auxiliary source changed')
    disk=disk_check(tag)
    proof=dict(qualified=True,wall_ns=time.time_ns(),disk=disk,counts=ledger,tag=tag,
               slot=mode['index'],round=34)
    save(OUT/'windows'/tag/'prelaunch_gate.json',proof)
    return proof


def inherited_runner(row,tag):
    import run_task29
    source=Path(run_task29.__file__)
    candidate=source.read_text()
    before="    trace_enabled=row.get('rehearsal')=='R-GEN'\n"
    if candidate.count(before)!=1:
        raise RuntimeError('Unexpected frozen runner file')
    candidate=candidate.replace(before,"    trace_enabled=row.get('planning_file_trace',False) and not dry_run\n")
    module=types.ModuleType('verified_round34_runner')
    module.__file__=str(source)
    exec(compile(candidate,str(source),'exec'),module.__dict__)
    gate=types.ModuleType('start29')
    gate.check=gated
    sys.modules['start29']=gate
    if row['planning_file_trace']:
        import file_probe29
        inherited_review=file_probe29.review

        def review(traced_tag,armed=False):
            proof=inherited_review(traced_tag,armed)
            if tag!=traced_tag or not armed:
                raise RuntimeError('Trace result belongs to a different window')
            folder=OUT/'windows'/tag
            controls=read(folder/'effective_controls.json')
            allowed=controls.get('CARE_ETP_WORLD') if row['user_stack']=='EtP' else None
            allowed_reads=[]
            disallowed=[]
            for item in proof['forbidden']:
                actor=Path(item['trace']).name
                if allowed and item['path']==allowed and actor.startswith('trace_vbc_deadline.'):
                    allowed_reads.append(item)
                else:
                    disallowed.append(item)
            extra=[dict(trace=r['file'],path=p) for r in proof['trace_files'] for p in r['queried_paths']
                   if Path(p).name=='km_initial_lattice.bin']
            proof.update(registered_EtP_O3_world_reads=allowed_reads,
                         forbidden=disallowed+extra,
                         scope='Native planner may not read scene geometry or the known-map seed file. The external EtP O3 score may read exactly its bound development world.')
            proof['qualified']=bool(proof['trace_files']) and proof['mandatory_native_and_waypoint_traced'] \
                and proof['readiness_passed'] and bool(proof['actual_guard_checks']) \
                and all(r['passed'] for r in proof['actual_guard_checks']) and not proof['forbidden'] \
                and read(folder/'launch_classification.json')['arm_count']==1
            save(folder/'NOLEAK.json',proof)
            return proof
        file_probe29.review=review
    return module


def check_chain(record,row):
    from paths_config31 import HERE as original_helpers, PRODUCTION_GPU_PYTHON
    tag=record['tag']
    folder=OUT/'windows'/tag
    manifest=OUT/'c'/row['native_record']
    if sha(manifest)!=record['native_manifest_sha256']:
        raise RuntimeError('Prepared deployment failed manifest binding')
    native=read(manifest)
    if any(sha(Path(entry['file']))!=entry['sha256'] for entry in native['binaries'].values()):
        raise RuntimeError('Binary identity changed before dry-run')
    if sha(Path(row['generated_world']))!=row['generated_world_sha256']:
        raise RuntimeError('Development world identity changed')
    destinations=[folder,Path(record['folder']),OUT/'qualification',OUT/'SAFETY',
                  OUT/'decision_audit'/tag,OUT/'VisCDF_online'/tag]
    for dest in destinations:
        dest.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryFile(dir=dest) as output:
            output.write(b'Round34 launch dry-run')
    calls={
      'ladder29':['--child',tag],
      'ladder_observe':[str(folder),str(os.getpid())],
      'host_monitor':[str(folder),str(os.getpid())],
      'finalize_window':[tag,'--closed-review'],
      'attribution29':[tag],
    }
    if row['planning_file_trace']:
        calls['planner_trace_observer29']=[tag]
    receipts={}
    for helper,args in calls.items():
        script=original_helpers/(helper+'.py')
        completed=subprocess.run([sys.executable,str(script),*args,'--infrastructure-check'],
                                 capture_output=True,text=True)
        if completed.returncode:
            raise RuntimeError(f'{helper} dry-run failed: {completed.stderr}')
        receipts[helper]=dict(sha256=sha(script),arguments=args,stdout=completed.stdout)
    from physical_clearance import Geometry
    Geometry()
    if row['known_map_diagnostic']:
        from km_prearm import install, verify_live
        install(original_helpers/'harness/round22_prearm.py')
        import round22_prearm
        if round22_prearm._round34_verify is not verify_live:
            raise RuntimeError('Known-map prior and full-grid checks are not bound in dry-run')
        receipts['known_map_prior']=dict(sha256=sha(HERE/'km_prearm.py'),scope='Native 1,227-cell prior receipt plus exact published fixture grid')
        from km_records import enable
        enable()
    gpu=subprocess.check_output([str(PRODUCTION_GPU_PYTHON),'-c',
          'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'],text=True).strip()
    save(folder/('dry_run_'+('worktree' if Path.cwd()==WORKTREE else 'root')+'.json'),
         dict(tag=tag,cwd=str(Path.cwd()),wall_ns=time.time_ns(),qualified=True,armed=False,
              simulator_started=False,drivers=gpu,files=[str(p) for p in destinations],
              helper_calls=receipts,manifest_sha256=sha(manifest),source_sha256=sha(Path(__file__))))


def main(action,cohort,index,attempt):
    require_scope()
    if action=='static':
        import static29
        static29.run()
        return
    if action=='smoke':
        import smoke29
        smoke29.run(index,attempt)
        return
    record,row=prep(cohort,index,attempt)
    if action=='prepare':
        check_chain(record,row)
        print('R34_PREPARED_NO_SIMULATION',record['tag'],record['native_manifest_sha256'],flush=True)
        return
    if row['planning_file_trace']:
        receipt=STUDY/'viscdf_round29/NOLEAK/low_overhead_probe.json'
        path=OUT/'NOLEAK/low_overhead_probe.json'
        if not path.exists():
            save(path,read(receipt))
    tag=inherited_runner(row,record['tag']).run(cohort,index,attempt)
    save(OUT/'LC/round34.json',launch_counts())
    print('R34_WINDOW_LAUNCH_CLOSED',tag,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','static','smoke','window'))
    parser.add_argument('cohort',nargs='?',default='SMOKE')
    parser.add_argument('index',type=int,nargs='?',default=0)
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args()
    main(args.action,args.cohort,args.index,args.attempt)
