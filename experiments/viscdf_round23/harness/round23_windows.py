"""Prepare first, review/freeze, then serial registered formal launch only."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent;WORKTREE=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent),str(WORKTREE/'experiments/viscdf_round22/harness')]
from round22_common import ROOT,F0_SOURCE,OUT,OLD,STUDY,TMP,sha,save
ARCHIVE=ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'
BASE=ROOT/'experiments/unknown_task_lookahead_20261117'
REG=OUT/'windows/preregistration_c2.json'
sys.path.extend([str(ARCHIVE),str(BASE/'revisions/terminal_brake_followup'),str(BASE),str(WORKTREE/'src/egocentric_arm_planner/scripts')])

def immutable(p,value):
    if p.exists():
        if json.loads(p.read_text())!=value:raise RuntimeError('Immutable registration changed '+str(p))
    else:save(p,value)

def register():
    spec=json.loads((OUT/'windows/preregistration_tb1.json').read_text())
    base=json.loads((OLD/'c/native_F0.json').read_text())
    da=json.loads((OUT/'qualification/DA.json').read_text())
    for stack,tree in [('F0',F0_SOURCE),('F0L',WORKTREE)]:
        d=copy.deepcopy(base);d.update(source_tree=str(tree),round23_stack=stack)
        d['changed_sources']={str(p.relative_to(tree)):sha(p) for sub in ('src','scripts') for p in (tree/sub).rglob('*')
            if p.is_file() and p.suffix in ('.py','.cpp','.hpp','.h','.yaml','.launch','.urdf','.xml','.bash','.sh') and '__pycache__' not in p.parts}
        if stack=='F0L':
            for rel,v in d['binaries'].items():
                if Path(rel).name in ('trajectory_execution_manager_node','trajectory_vbc_selector_temporal_cluster_node'):
                    p=TMP/'production_build/native'/Path(rel).name;v.update(file=str(p),sha256=sha(p))
        immutable(OUT/'c'/('native_'+stack+'_c2.json'),d)
        deploy=TMP/(stack+'_deploy');deploy.mkdir(exist_ok=True)
        if not (deploy/'tree').exists():(deploy/'tree').symlink_to(tree,target_is_directory=True)
        (deploy/'native').mkdir(exist_ok=True)
        planner=Path(d['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file'])
        if not (deploy/'native'/planner.name).exists():(deploy/'native'/planner.name).symlink_to(planner)
    template=json.loads((OLD/'windows/preregistration.json').read_text())['rows'][9]
    rows=[];planned=copy.deepcopy(spec['rows'])
    for i,kind in enumerate(('R-A','R-B'),18):
        planned.append(dict(index=i,group=kind,stack='F0L',case='010',scene='baseline',repeat=1,
            rehearsal=kind,model_payload_audit=True,window_sim_s=60,seed=2026112620))
    for row in planned:
        actual=copy.deepcopy(template);actual.update(row)
        actual.update(round=23,series='windows',stage='windows',kind='main',
            group={'F0L-SAN':'lsan','HO-F0L':'lho','F+014':'p014','DEV-F+':'pdev','R-A':'rha','R-B':'rhb'}[row['group']],report_group=row['group'])
        if row['stack']=='F0L' and not da['qualified']:
            # User-authorized fallback retains the same preregistered tasks.
            actual['stack']='F0';actual['model_payload_audit']=False
        stack=actual['stack']
        actual['runtime_build_dir']=str(TMP/(stack+'_deploy'))
        actual['native_record']='native_'+stack+'_c2.json'
        rows.append(actual)
    immutable(REG,dict(round=23,revision='continuation2',formal_start_limit=20,non_motion_start_limit=10,rehearsal_limit=3,rows=rows))
    return rows

def prepare(index,attempt=1):
    rows=register();row=rows[index]
    if row['stack']=='Fplus':raise RuntimeError('P2/P3 not qualified')
    from run_round11_b import tag_for,arguments
    tag=tag_for(row,attempt);dest=OUT/'windows'/tag
    if (dest/'prepared.json').exists():return json.loads((dest/'prepared.json').read_text())
    private=ROOT/'.runtime_tmp'/tag
    if (private/'control_manifest.json').exists():
        ledger=OUT/'windows/starts.jsonl'
        if ledger.exists() and any(json.loads(l)['tag']==tag for l in ledger.read_text().splitlines()):
            raise RuntimeError('Never reprepare a started window')
        stamp=str(time.time_ns());retained=private.with_name(private.name+'_prepare_failed_'+stamp)
        private.rename(retained)
        if dest.exists():dest.rename(dest.with_name(dest.name+'_prepare_failed_'+stamp))
        for evidence in (OUT/'contacts'/tag,OUT/'windows/timing'/tag):
            if evidence.exists():evidence.rename(evidence.with_name(evidence.name+'_prepare_failed_'+stamp))
        save(OUT/'preparation_failures'/(tag+'_'+stamp+'.json'),dict(task_started=False,
            counted_formal_start=False,retained_private=str(retained),reason='Incomplete preparation retained before clean reconstruction'))
    _,cmd,env=arguments(ROOT,OUT/'windows',REG,row,tag)
    env['CARE_ROUND23_REGISTRATION_FILE']=str(REG)
    os.environ.update(env);os.environ.update(CARE_DIAG_REBIND_RETAINED_MANIFEST='true',CARE_ROUND11_PREARM_WALL_S='180',CARE_ROUND11_TIMING_OPT='true',CARE_ROUND22_PREPARATION='true')
    import run_realtime_timing_diagnostic as realtime
    captured=[]
    def capture(folder,window,changes):
        r=dict(index=index,tag=tag,folder=str(folder),window=window,changes=changes,
            environment={k:v for k,v in os.environ.items() if k.startswith('CARE_') or k in ('DISPLAY','XAUTHORITY','PYTHONPATH')},
            status='PREPARED_NO_GAZEBO',native_manifest_sha256=sha(OUT/'c'/row['native_record']),
            observer_sources={str(p):sha(p) for p in [*HERE.glob('*.py'),HERE.parent/'window_supervisor.py',HERE.parent/'controller_binding.py']})
        immutable(dest/'prepared.json',r);captured.append(r);return dest/'prepared.json'
    old=realtime.launch_diagnostic;realtime.launch_diagnostic=capture
    from run_baseline import run_window
    try:run_window(ROOT,tag,'empty' if row['scene']=='baseline' else 'clutter','p0',
        Path(row['runtime_build_dir'])/'native/local_sparse_scp_planner_node',source_tree=Path(row['runtime_build_dir'])/'tree')
    finally:realtime.launch_diagnostic=old
    if len(captured)!=1:raise RuntimeError('No unique prepared deployment')
    from disk_accounting import watch
    watch(tag,Path(captured[0]['folder']))
    return captured[0]

def gate(record):
    from start_gate import check
    ledger=OUT/'windows/starts.jsonl';entries=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    if any(r['tag']==record['tag'] for r in entries):raise RuntimeError('Duplicate start')
    from launch_evidence import counts
    c=counts()
    if c['pending']:raise RuntimeError('Prior launch classification still unresolved')
    if c['formal']>=20 or c['non_motion']>=10:raise RuntimeError('Formal/non-motion start allowance exhausted')
    row=json.loads(REG.read_text())['rows'][record['index']]
    rehearsal=bool(row.get('rehearsal'))
    if rehearsal and c['rehearsals']>=3:raise RuntimeError('Three-rehearsal limit exhausted')
    # Every attempt before the first actually armed task must satisfy70GB,
    # including a retry after a preflight failure.
    result=check('F+' if row['stack']=='Fplus' else row['stack'],first=c['formal']==0,rehearsal=rehearsal)
    if not result['allowed']:raise RuntimeError('Start gate rejected '+str(result['reasons']))
    if result['disk'].get('watch_tag')!=record['tag']:raise RuntimeError('Disk scan does not cover the registered window')
    if record['index']>=2 and row['report_group']=='HO-F0L':
        for n in (0,1):
            p=OUT/'windows'/('SAN_qualified_'+str(n)+'.json')
            if not p.exists() or json.loads(p.read_text()).get('qualified') is not True:raise RuntimeError('SAN diagnosis not complete')
    manifest=OUT/'c'/row['native_record']
    if sha(manifest)!=record['native_manifest_sha256']:raise RuntimeError('Manifest changed after preparation')
    native=json.loads(manifest.read_text())
    for p,wanted in record['observer_sources'].items():
        if sha(p)!=wanted:raise RuntimeError('Observer changed after preparation '+p)
    for rel,wanted in native['changed_sources'].items():
        if sha(Path(native['source_tree'])/rel)!=wanted:raise RuntimeError('Science source changed after freeze '+rel)
    for value in native['binaries'].values():
        if sha(value['file'])!=value['sha256']:raise RuntimeError('Native binary changed after freeze')
    return dict(tag=record['tag'],index=record['index'],wall_ns=time.time_ns(),status='START_ATTEMPT',disk=result['disk'],rehearsal=row.get('rehearsal',False),
        counting='Continuation2: classify from benchmark arm and actual committed-trajectory emitter records; rehearsals non-formal; unknown classifications block subsequent starts')

def launch(index,attempt=1):
    from exclusive_compute import allocation
    record=prepare(index,attempt)
    from disk_accounting import watch,wait_ready
    watch(record['tag'],Path(record['folder']));wait_ready()
    entry=gate(record)
    with allocation('Gazebo'):
        with (OUT/'windows/starts.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n');f.flush();os.fsync(f.fileno())
        if index==0 and not (OUT/'windows/first_task_disk.json').exists():save(OUT/'windows/first_task_disk.json',entry['disk'])
        os.environ.update(record['environment'])
        import run_realtime_timing_diagnostic as realtime
        # The retained launcher has its own unrelated module named common.
        # Keep its import namespace explicit instead of binding our protocol
        # module through Python's process-wide module cache.
        old_common=sys.modules.get('common')
        legacy_spec=importlib.util.spec_from_file_location('common',BASE/'common.py')
        legacy_common=importlib.util.module_from_spec(legacy_spec);sys.modules['common']=legacy_common
        legacy_spec.loader.exec_module(legacy_common)
        error=None;receipt=None
        try:receipt=realtime.launch_diagnostic(Path(record['folder']),record['window'],record['changes'])
        except Exception as exception:error=repr(exception)
        finally:
            if old_common is None:sys.modules.pop('common',None)
            else:sys.modules['common']=old_common
        from launch_evidence import assess,counts
        classification=assess(record['tag'],rehearsal=bool(entry['rehearsal']))
        save(OUT/'LC/current.json',counts())
        actual=json.loads(Path(receipt).read_text()) if receipt else dict(status='LAUNCH_EXCEPTION')
        save(OUT/'windows'/record['tag']/'launch_return.json',dict(receipt=str(receipt) if receipt else None,wall_ns=time.time_ns(),status=actual.get('status'),error=error,classification=classification))
        if error:raise RuntimeError(error)
        return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','prepare','launch']);p.add_argument('index',type=int,nargs='?',default=0);p.add_argument('--attempt',type=int,default=1);a=p.parse_args()
    print({'register':register,'prepare':lambda:prepare(a.index,a.attempt),'launch':lambda:launch(a.index,a.attempt)}[a.action](),flush=True)
