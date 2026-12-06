"""Finish the bounded offline queue and40 load-only checks; no task launch.

Wait for the explicitly identified current calculation batch, then use the
existing isolated/host-locked commands serially. A failed branch blocks its
dependents; independent offline branches continue. No retries, new physical
trials, task registration, or model qualification.
"""
import signal,subprocess,sys
from round25_common import *

def run(batch):
    batch=Path(batch).resolve()
    if batch.parent!=OUT/'offline_batches':raise RuntimeError('Not a Round25 calculation batch')
    receipt=json.loads((batch/'lease.json').read_text())
    if receipt['jobs']!=['GEN_native50','TB_D2']:raise RuntimeError('Unexpected calculation scope')
    lock=(TMP/'offline_finish.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    folder=OUT/'offline_completion'/str(time.time_ns());folder.mkdir(parents=True)
    state=dict(batch=str(batch),batch_lease_sha256=sha(batch/'lease.json'),source_sha256=sha(__file__),
               active=True,phase='waiting_for_identified_offline_batch',new_physical_trials=0,
               task_windows_allowed=False,formal_starts=0,nonformal_starts=0,commands=[])
    save(folder/'state.json',state);child=None;handle=None
    def interrupted(sig,frame):raise KeyboardInterrupt('Offline completion queue interrupted '+str(sig))
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
    try:
        while not (batch/'lease_ended.json').exists():time.sleep(2.)
        ended=json.loads((batch/'lease_ended.json').read_text())
        if ended['parent_pid']!=receipt['parent_pid']:raise RuntimeError('Identified batch parent differs')
        codes={r['name']:r['returncode']for r in ended['jobs']}
        table=OUT/'TB_D2/filled/error_tables.json';manifest=OUT/'GEN/final_manifest.json'
        tb_ok=codes.get('TB_D2')==0 and table.exists()and json.loads(table.read_text())['trials']==2424
        gen_ok=codes.get('GEN_native50')==0 and manifest.exists()and len(json.loads(manifest.read_text())['scenes'])==40
        state['independent_dependencies']=dict(TB_D2=tb_ok,GEN_native50=gen_ok,returncodes=codes)
        save(folder/'state.json',state)
        base=WORKTREE/'experiments/viscdf_round25'
        commands=[('clear_stopped_restores',['clear_restored_trial_duplicates.py'])]
        if gen_ok:commands += [('verify_geometry',['verify_gen.py']),('GEN_load_only',['check_scene_loading.py']),('verify_loaded_bindings',['verify_gen.py'])]
        if tb_ok:commands += [('CF_M_A',['swept_cf.py','M-A']),('CF_M_C',['swept_cf.py','M-C'])]
        commands.append(('report_evidence',['continuation_report_data.py']))
        failures=[];blocked=set()
        for name,args in commands:
            branch='GEN'if name in('verify_geometry','GEN_load_only','verify_loaded_bindings')else name
            if branch in blocked:
                state['commands'].append(dict(name=name,skipped_failed_dependency=branch));save(folder/'state.json',state);continue
            state.update(phase=name);log=folder/(name+'.log');handle=log.open('wb')
            cmd=[sys.executable,'-u',str(base/args[0]),*args[1:]]
            item=dict(name=name,command=cmd,source_sha256=sha(base/args[0]),log=str(log),began_wall_ns=time.time_ns())
            state['commands'].append(item);save(folder/'state.json',state)
            child=subprocess.Popen(cmd,cwd=WORKTREE,env=dict(os.environ),stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
            item['pid']=child.pid;save(folder/'state.json',state);code=child.wait()
            item.update(returncode=code,ended_wall_ns=time.time_ns());handle.close();handle=None;child=None
            save(folder/'state.json',state)
            if code:
                blocked.add(branch);failures.append(dict(name=name,returncode=code));state['independent_branch_failures']=failures
                save(folder/'state.json',state)
        if failures:raise RuntimeError('Independent offline work completed; failed branches require review, no retries: '+str(failures))
        if not(tb_ok and gen_ok):raise RuntimeError('Available independent follow-on work completed; incomplete dependency requires review: '+str(state['independent_dependencies']))
        state.update(phase='complete',passed=True)
    except BaseException as e:
        state.update(passed=False,error=repr(e));raise
    finally:
        if child is not None and child.poll()is None:
            os.killpg(child.pid,signal.SIGINT)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        if handle is not None:handle.close()
        state.update(active=False,ended_wall_ns=time.time_ns());save(folder/'state.json',state)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    print('Bounded offline queue complete; no task windows started',flush=True)

if __name__=='__main__':run(sys.argv[1])
