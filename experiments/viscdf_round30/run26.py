"""One registered Round26 window; pause GEN in RAM, never retry a result."""
import argparse,signal,subprocess,sys
from round26_common import *
from host_control import paused_GEN

def tag_for(row,attempt):
    scene={'baseline':'e','detour_box':'d','nonblocking_box':'n'}[row['scene']]
    return 'c637'+row['group'].lower()+row['case']+scene+str(row['repeat'])+('retry'+str(attempt-1)if attempt>1 else'')

def require_generated_rehearsal(row):
    if row.get('generated_scene_index')is None or row.get('rehearsal'):return
    path=OUT/'qualification/RH_GEN.json'
    if not path.exists():raise RuntimeError('R-GEN qualification is required before a development task')
    proof=json.loads(path.read_text())
    if (proof.get('qualified')is not True or proof.get('kind')!='R-GEN' or
        proof.get('generated_scene_index')!=4 or proof.get('disk_coverage')is not True or
        proof.get('generated_manifest_sha256')!=row['generated_manifest_sha256']or
        proof.get('native_manifest_sha256')!=sha(OUT/'c'/row['native_record'])):
        raise RuntimeError('R-GEN qualification does not bind the current frozen scene/build manifest')
    folder=OUT/'windows'/proof['tag']
    leak=folder/'NOLEAK.json'
    if not leak.exists()or not json.loads(leak.read_text()).get('qualified')or sha(leak)!=proof.get('NOLEAK_sha256'):
        raise RuntimeError('R-GEN must have a complete successful planning file-open audit')
    for file,key in ((folder/'record_qualification.json','LOG_sha256'),
                     (OUT/'RH'/(proof['tag']+'_cycles.json'),'cycles_sha256'),
                     (folder/'result.json','result_sha256')):
        if not file.exists()or sha(file)!=proof.get(key):raise RuntimeError('R-GEN qualification evidence changed: '+str(file))

def run(cohort,index,attempt):
    wall_started=time.time_ns();monotonic_started=time.monotonic_ns()
    if cohort not in('GEN','ETP'):raise RuntimeError('Round27 permits GEN development and EtP rehearsals only; no repetitions/ablations')
    deadline=json.loads((OUT/'revision_C/protocol.json').read_text())['deadline_wall_ns']
    if time.time_ns()>=deadline:raise RuntimeError('Round27 fourteen-hour deadline reached; no new step/window')
    from readiness_pipe import install as install_readiness_adapter
    from register_windows import register
    row=register(cohort)[index];tag=tag_for(row,attempt);folder=OUT/'windows'/tag
    if cohort=='GEN':
        f=OUT/'qualification/LOGF.json'
        if not f.exists()or not json.loads(f.read_text()).get('qualified'):raise RuntimeError('39-scene auxiliary precheck required')
    require_generated_rehearsal(row)
    install_readiness_adapter(folder)
    from launch_evidence import counts
    from start_gate import check
    c=counts();gate=check(row['report_stack'],first=c['formal']==0 and not row.get('rehearsal'),rehearsal=bool(row.get('rehearsal')))
    if row.get('rehearsal')=='R-GEN'and sum(r['tag'].startswith('c637rg')for r in c['rows'])>=2:raise RuntimeError('Round27 R-GEN maximum two actual attempts reached')
    if cohort=='ETP'and sum(r['tag'].startswith('c637etp')for r in c['rows'])>=3:
        raise RuntimeError('R-EtP maximum3 actual starts reached')
    if c['pending']or c['formal']>=12 or c['non_motion']>=5 or not gate['allowed']:
        raise RuntimeError('Outer preflight stopped before launcher: '+str(gate['reasons']))
    reg=OUT/'windows'/('preregistration_'+cohort+'.json')
    for p in(OUT/'windows').glob('*/prepared.json'):
        d=json.loads(p.read_text())
        if d['index']!=index or d['environment'].get('CARE_ROUND25_REGISTRATION_FILE')!=str(reg):continue
        classification=p.parent/'launch_classification.json'
        if classification.exists()and json.loads(classification.read_text())['category']=='formal':
            from facility_exclusion import excluded,REPLACEMENT
            if not excluded(p.parent)or tag!=REPLACEMENT:
                raise RuntimeError('A formal result already exists; no evidence-bound facility replacement')
    base=Path(__file__).resolve().parent;monitor=None;child=None
    folder.mkdir(parents=True,exist_ok=True)
    with paused_GEN('Round26 '+cohort+' index'+str(index)+' '+tag):
        monitor=subprocess.Popen([sys.executable,'-u',str(base/'host_monitor.py'),str(folder),str(os.getpid())],start_new_session=True)
        try:
            deadline=time.monotonic()+10
            while not(folder/'host_census_live.json').exists():
                if monitor.poll()is not None or time.monotonic()>deadline:raise RuntimeError('Host census not ready')
                time.sleep(.05)
            if json.loads((folder/'host_census_live.json').read_text())['errors']:raise RuntimeError('Host not exclusive before launcher')
            env=dict(os.environ,CARE_ROUND25_COHORT=cohort)
            command=[sys.executable,'-u',str(base/'run_registered_window.py'),str(index),'--cohort',cohort,'--attempt',str(attempt)]
            if row.get('rehearsal')=='R-GEN':
                trace=folder/'file_opens';trace.mkdir(exist_ok=True)
                env['CARE_FILE_OPEN_AUDIT']='true'
                command=['/usr/bin/strace','-ff','-qq','-ttt','-s','4096','-e','trace=%file,%process','-o',str(trace/'trace'),*command]
            child=subprocess.Popen(command,env=env,start_new_session=True)
            while child.poll()is None:
                if monitor.poll()is not None:
                    marker=folder/'diagnostic_abort.json'
                    if not marker.exists():save(marker,dict(reason='host_census_process_exited',diagnostic_abort=True,wall_ns=time.time_ns()))
                    raise RuntimeError('Host census exited during launch; abort and retain raw')
                time.sleep(.2)
            code=child.returncode;child=None
            if code:raise RuntimeError('Window/qualification failed; preserve raw and review, no automatic retry')
            from host_monitor import summarize
            host=summarize(folder)
            if host['background_compute_present']or host['max_census_gap_s']>4:raise RuntimeError('Host exclusivity evidence failed')
            save(folder/'HOST.json',host)
            result=json.loads((folder/'result.json').read_text())
            if row.get('rehearsal')=='R-GEN':
                from no_leak import review
                review(tag)
                p=OUT/'qualification/RH_GEN.json';q=json.loads(p.read_text());q['NOLEAK_sha256']=sha(folder/'NOLEAK.json');save(p,q)
            if result['reached']:
                from paper_bundle import prepare,replay,retire
                prepare(27,tag);replay(27,tag) # User revision C retains all new raw; no retirement
                from compact_private_diagnostics import compact
                pass # Retain all new raw diagnostics
                from dedup_static_runtime import dedup
                pass # Preserve the complete new runtime
            print('Round26 completed',cohort,index,tag,'repeat',row['repeat'],'reached',result['reached'],flush=True)
        finally:
            if child is not None and child.poll()is None:
                os.killpg(child.pid,signal.SIGINT)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=10)
            if monitor is not None and monitor.poll()is None:
                os.killpg(monitor.pid,signal.SIGINT);monitor.wait(timeout=10)
            save(folder/'WALL.json',dict(start_wall_ns=wall_started,end_wall_ns=time.time_ns(),
                elapsed_wall_s=(time.monotonic_ns()-monotonic_started)/1e9,
                scope='One registered invocation including private preparation, startup, window, qualification and process cleanup'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cohort',choices=['REP','GEN','RH','ETP']);p.add_argument('index',type=int);p.add_argument('--attempt',type=int,default=1);a=p.parse_args();run(a.cohort,a.index,a.attempt)
