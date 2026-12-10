"""One owned SIGSTOP interval for revision A loading/rehearsal/development.

Interactive commands are metadata/control of the already registered launcher,
never motion publications. No task is retried automatically. EOF/abort resumes
the original calculation after owned Gazebo cleanup, preserving its RAM state.
"""
import sys,traceback
from revision_a import *
from host_control import paused_GEN,checked_pause,group,process,PAUSE,allocation,GEN

def snapshot():
    p=progress();members=[]
    for row in group(GEN):
        text=(Path('/proc')/str(row['pid'])/'stat').read_text();v=text[text.rfind(')')+2:].split()
        members.append(dict(pid=row['pid'],start_ticks=row['start_ticks'],state=row['state'],cpu_ticks=int(v[11])+int(v[12])))
    return dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),checkpoint={k:v for k,v in p.items()if k not in('raw','data')},members=members)

def completed_indices():
    path=OUT/'windows/preregistration_GEN.json'
    if not path.exists():return {}
    found={}
    for p in(OUT/'windows').glob('*/prepared.json'):
        d=json.loads(p.read_text())
        if d['environment'].get('CARE_ROUND25_REGISTRATION_FILE')!=str(path)or d['index']==10:continue
        folder=p.parent;rp=folder/'result.json';qp=folder/'record_qualification.json'
        if not rp.exists()or not qp.exists():continue
        r=json.loads(rp.read_text());q=json.loads(qp.read_text())
        if r.get('valid')and r.get('safety_pass')and q.get('qualified'):
            if d['index']in found:raise RuntimeError('Multiple effective results for one development scene')
            found[d['index']]=folder
    return found

def ready_for_next():
    done=completed_indices()
    for i,folder in done.items():
        r=json.loads((folder/'result.json').read_text())
        if not r['reached']:
            cause=OUT/'failure_causes'/(folder.name+'.json')
            if not cause.exists()or not json.loads(cause.read_text()).get('checked'):raise RuntimeError('Review the first result cause before next task: '+folder.name)
        if not(folder/'paper_retirement.json').exists():raise RuntimeError('Verify paper retention before next task: '+folder.name)
    missing=[i for i in range(10)if i not in done]
    return missing[0]if missing else None

def run():
    freeze();verify_frozen();folder=DR/('pause_session_'+str(time.time_ns()));folder.mkdir()
    before=None;consistent=False;reason='operator_resume';pause=None
    try:
        with paused_GEN('Round26 revision A: load39/R-GEN/development10',allow_descendants=True)as pause:
            checked_pause();before=snapshot();save(folder/'paused.json',before)
            print('REV_A_PAUSED '+json.dumps(dict(folder=str(folder),checkpoint=before['checkpoint'],members=before['members'])),flush=True)
            try:
                while True:
                    print('REV_A_READY load | rgen | dev INDEX | resume | abort',flush=True)
                    line=sys.stdin.readline()
                    if not line:reason='controller_EOF';break
                    command=line.strip().split()
                    if not command:continue
                    event=dict(command=command,wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns())
                    try:
                        verify_frozen();checked_pause()
                        if command==['load']:
                            import verify_gen,check_scene_loading
                            with allocation('Revision A frozen39 load-only check'):
                                verify_gen.run();check_scene_loading.run();verify_gen.run()
                            from register_windows import register
                            register('GEN');event['result']='39 loaded, verified and registered'
                        elif command==['rgen']:
                            from launch_evidence import counts
                            prior=[r for r in counts()['rows']if r['tag'].startswith('c636rg')]
                            if prior:raise RuntimeError('Revision A allows one R-GEN attempt only')
                            from run26 import run as window
                            window('GEN',10,1);event['result']='R-GEN actual attempt finished'
                        elif len(command)==2 and command[0]=='dev':
                            index=int(command[1]);expected=ready_for_next()
                            if index!=expected:raise RuntimeError('Fixed development order requires index '+str(expected))
                            from run26 import run as window
                            window('GEN',index,1);event['result']='first development result finalized'
                        elif command in (['resume'],['abort']):
                            reason=command[0];event['result']='resume requested';save(folder/(str(event['wall_ns'])+'.json'),event);break
                        else:raise RuntimeError('Unknown controller command')
                        event['ok']=True;save(folder/(str(event['wall_ns'])+'.json'),event)
                        print('REV_A_COMMAND_DONE '+json.dumps(event),flush=True)
                    except Exception as exc:
                        event.update(ok=False,error=str(exc));save(folder/(str(event['wall_ns'])+'.json'),event)
                        traceback.print_exc();print('REV_A_COMMAND_FAILED '+json.dumps(event),flush=True)
                        if command==['rgen']:
                            reason='R-GEN failed; no formal development window permitted';break
            finally:
                after=snapshot();verify_frozen();checked_pause()
                same_checkpoint=(before['checkpoint']['file']==after['checkpoint']['file']and before['checkpoint']['sha256']==after['checkpoint']['sha256'])
                original={(r['pid'],r['start_ticks']):r['cpu_ticks']for r in before['members']}
                current={(r['pid'],r['start_ticks']):r['cpu_ticks']for r in after['members']}
                consistent=same_checkpoint and original==current
                save(folder/'before_resume.json',dict(snapshot=after,checkpoint_unchanged=same_checkpoint,process_identity_and_CPU_ticks_unchanged=original==current,passed=consistent,reason=reason))
                if not consistent:
                    d=json.loads(PAUSE.read_text());d['resume_blocked']='Revision A paused checkpoint/process/CPU changed';save(PAUSE,d)
                    raise RuntimeError(d['resume_blocked'])
        states=group(GEN)
        resumed=dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),checkpoint_matched_before_SIGCONT=consistent,
            original_pids=[r['pid']for r in before['members']],observed_after_SIGCONT=states,
            no_Gazebo_concurrent=True,reason=reason,pause_receipt=json.loads(PAUSE.read_text()))
        save(folder/'resumed.json',resumed);save(DR/'latest_pause_session.json',dict(folder=str(folder),resumed=True,passed=consistent))
        print('REV_A_RESUMED '+json.dumps(dict(folder=str(folder),checkpoint_matched=consistent,reason=reason)),flush=True)
    except BaseException as exc:
        save(folder/'driver_error.json',dict(wall_ns=time.time_ns(),error=str(exc),original_calculation_terminated=False))
        raise

if __name__=='__main__':run()
