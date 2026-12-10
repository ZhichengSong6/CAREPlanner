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
COHORT=os.environ.get('CARE_ROUND25_COHORT','AVR')
REG=OUT/'windows'/('preregistration_'+COHORT+'.json')
sys.path.extend([str(ARCHIVE),str(BASE/'revisions/terminal_brake_followup'),str(BASE),str(WORKTREE/'src/egocentric_arm_planner/scripts')])

def immutable(p,value):
    if p.exists():
        if json.loads(p.read_text())!=value:raise RuntimeError('Immutable registration changed '+str(p))
    else:save(p,value)

def register():
    from register_windows import register as registered
    return registered(COHORT)

def registered_deployment():
    register()
    active=OUT/'windows'/('active_deployment_'+COHORT+'.json')
    if not active.exists():return REG,json.loads(REG.read_text())['rows']
    revision=json.loads(active.read_text());path=Path(revision['file'])
    if sha(path)!=revision['sha256']:raise RuntimeError('Deployment revision changed')
    base=json.loads(REG.read_text());current=json.loads(path.read_text())
    if len(base['rows'])!=len(current['rows']):raise RuntimeError('Task registration changed')
    for before,after in zip(base['rows'],current['rows']):
        expected=dict(before)
        if before['report_stack']=='WINNER' and after['report_stack']!='WINNER':
            from select_p3_winner import verify
            winner=verify()
            if before['report_group']!='DEV' or after['report_stack']!=winner['winner']:raise RuntimeError('DEV mode not bound to preregistered014 comparison')
            expected['report_stack']=winner['winner']
        if {k:v for k,v in expected.items() if k not in ('runtime_build_dir','native_record')}!={k:v for k,v in after.items() if k not in ('runtime_build_dir','native_record')}:
            raise RuntimeError('Only a source/build revision may change after a facility-only rehearsal failure')
    return path,current['rows']

def prepare(index,attempt=1):
    registration,rows=registered_deployment();row=rows[index]
    if row['report_stack']=='WINNER':raise RuntimeError('DEV winner not yet frozen')
    if not (OUT/'c'/row['native_record']).exists():raise RuntimeError('Mode build not enrolled')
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
    _,cmd,env=arguments(ROOT,OUT/'windows',registration,row,tag)
    env['CARE_ROUND25_REGISTRATION_FILE']=str(registration)
    os.environ.update(env);os.environ.update(CARE_DIAG_REBIND_RETAINED_MANIFEST='true',CARE_ROUND11_PREARM_WALL_S='180',CARE_ROUND11_TIMING_OPT='true',CARE_ROUND22_PREPARATION='true')
    import run_realtime_timing_diagnostic as realtime
    captured=[]
    def capture(folder,window,changes):
        runtime=Path(folder)/'baseline/fixed/runtime'
        expected=WORKTREE/'experiments/viscdf_round32/static_scene_monitor_multi.py'
        if sha(runtime/'scripts/static_scene_monitor.py')!=sha(expected):raise RuntimeError('Final deployment overwrote the multi-box recorder')
        r=dict(index=index,tag=tag,folder=str(folder),window=window,changes=changes,
            environment={k:v for k,v in os.environ.items() if k.startswith('CARE_') or k in ('DISPLAY','XAUTHORITY','PYTHONPATH','PATH','BASH_ENV')},
            status='PREPARED_NO_GAZEBO',native_manifest_sha256=sha(OUT/'c'/row['native_record']),
            observer_sources={str(p):sha(p) for p in [*HERE.glob('*.py'),HERE.parent/'window_supervisor.py',HERE.parent/'controller_binding.py',HERE.parent/'readiness_pipe.py']})
        immutable(dest/'prepared.json',r);captured.append(r);return dest/'prepared.json'
    old=realtime.launch_diagnostic;realtime.launch_diagnostic=capture
    from run_baseline import run_window
    from bootstrap_template import retained_protocol
    try:
        with retained_protocol():
            run_window(ROOT,tag,'empty' if row['scene']=='baseline' else 'clutter','p0',
                Path(row['runtime_build_dir'])/'native/local_sparse_scp_planner_node',source_tree=Path(row['runtime_build_dir'])/'tree')
    finally:realtime.launch_diagnostic=old
    if len(captured)!=1:raise RuntimeError('No unique prepared deployment')
    from postprint30 import patch
    patch(captured[0])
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
    if c['formal']>=146 or c['non_motion']>=10:raise RuntimeError('Round28 start allowance exhausted')
    row=json.loads(Path(record['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][record['index']]
    rehearsal=bool(row.get('rehearsal'))
    if rehearsal and c['non_motion']>=10:raise RuntimeError('Nonformal allowance exhausted')
    # Every attempt before the first actually armed task must satisfy70GB,
    # including a retry after a preflight failure.
    result=check(row['report_stack'],first=c['formal']==0 and not rehearsal,rehearsal=rehearsal)
    if not result['allowed']:raise RuntimeError('Start gate rejected '+str(result['reasons']))
    if result['disk'].get('watch_tag')!=record['tag']:raise RuntimeError('Disk scan does not cover the registered window')
    if row['report_stack']=='AV-A' and not rehearsal:
        condition=OUT/'qualification/AVA_CONDITION.json'
        if not condition.exists() or json.loads(condition.read_text()).get('qualified') is not True:
            raise RuntimeError('Conditional AV-A formal comparison not justified')
    manifest=OUT/'c'/row['native_record']
    if sha(manifest)!=record['native_manifest_sha256']:raise RuntimeError('Manifest changed after preparation')
    if not rehearsal:
        rh=json.loads((OUT/'qualification'/('RH_'+row['report_stack']+'.json')).read_text())
        if rh.get('native_manifest_sha256')!=sha(manifest):raise RuntimeError('Rehearsal not bound to this final production build')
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
        if not entry['rehearsal'] and not (OUT/'windows/first_task_disk.json').exists():save(OUT/'windows/first_task_disk.json',entry['disk'])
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
