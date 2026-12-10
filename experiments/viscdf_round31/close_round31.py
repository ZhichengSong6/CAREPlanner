"""Join existing upstream jobs, then finish only authorized offline outputs.

Never signals/restarts a job, changes its budget, or opens an online window.
The root agent must collect this queue's exit before presenting a final report.
"""
import argparse,subprocess
from common31 import *

def run(check_only=False):
    from host_control import process,gz_processes
    from p0_driver31 import environment
    from paths_config31 import HERE
    original=json.loads((OUT/'HOST/P0_manual_pause.json').read_text())
    generator=next(r for r in original['leaders']if 'devb31.py run'in r['cmdline'])
    post=json.loads((OUT/'HOST/offline_jobs/devb_postprocessing.json').read_text())
    def alive(old):
        current=process(old['pid'])
        return current is not None and current['state']!='Z'and all(current[k]==old[k]for k in('start_ticks','pgid','cmdline'))
    reused=[]
    def remaining_jobs():
        rows=[]
        for p in(OUT/'HOST/offline_jobs').glob('*.json'):
            old=json.loads(p.read_text());current=process(old['pid'])
            if current is None or current['state']=='Z'or current['pid']==os.getpid():continue
            if all(current[k]==old[k]for k in('start_ticks','pgid','cmdline')):rows.append(current)
            else:reused.append(dict(record=str(p),pid=old['pid'],old_start_ticks=old['start_ticks'],current_start_ticks=current['start_ticks'],not_owned_and_never_signaled=True))
        return rows
    assert(OUT/'P0/line_stop.json').exists()and not gz_processes()
    if check_only:
        assert not alive(dict(generator,start_ticks=generator['start_ticks']+1))
        label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE))
        save(OUT/'P9/queue_checks'/(label+'.json'),dict(qualified=True,cwd=os.getcwd(),source_sha256=sha(__file__),generator_original_identity_alive=alive(generator),postprocessor_original_identity_alive=alive(post),changed_PID_identity_not_accepted=True,no_job_signal_or_restart=True,no_join_or_final_receipt_created=True,wall_ns=time.time_ns()))
        print('FINAL_QUEUE_OFFLINE_PREFLIGHT_PASS',os.getcwd(),alive(generator),alive(post),flush=True);return
    own=process(os.getpid());assert own
    save(OUT/'HOST/offline_jobs/final_paper_queue.json',own)
    started=time.time_ns();last_log=0.
    save(OUT/'P9/final_queue.json',dict(status='waiting_for_existing_upstream_jobs',pid=os.getpid(),began_wall_ns=started,source_sha256=sha(__file__),no_new_windows_or_generation=True))
    while alive(generator)or alive(post):
        if time.monotonic()-last_log>=60:
            print('WAIT_UPSTREAM','generator',alive(generator),'postprocessor',alive(post),'raw_accepted',len(list((OUT/'DEVB/accepted').glob('*.json'))),flush=True);last_log=time.monotonic()
        time.sleep(2)
    raw=OUT/'DEVB/final_manifest.json';qualified=OUT/'DEVB/actual_guard_manifest.json'
    assert json.loads(raw.read_text())['all_children_joined']
    state=json.loads((OUT/'DEVB/postprocessing.json').read_text());assert state['status']=='complete'and state['all_generator_children_joined']
    assert json.loads(qualified.read_text())['all_children_joined']
    remaining=remaining_jobs()
    assert not remaining,'Registered upstream work remains; no final paper closure'
    assert not gz_processes()and(OUT/'P0/line_stop.json').exists()
    save(OUT/'P9/jobs_joined.json',dict(wall_ns=time.time_ns(),all_upstream_research_and_postprocessing_joined=True,generator_identity=generator,postprocessor_identity=post,generator_raw_manifest_sha256=sha(raw),qualified_manifest_sha256=sha(qualified),postprocessing_status_sha256=sha(OUT/'DEVB/postprocessing.json'),remaining_upstream_owned_jobs=[],reused_PID_records_not_treated_as_owned=reused,scope='Upstream input producers only. This final collector and its paper subprocess finish afterwards; whole-round final response additionally requires collecting the collector exit and closure_complete receipt.',resident_disk_monitor_exempt=True))
    steps=[]
    for name,args in [('devb_summary31.py',[]),('report_facts31.py',[]),('capture_resources31.py',[]),('capture_resources31.py',['--end']),('package31.py',['--final'])]:
        began=time.time_ns();print('OFFLINE_CLOSE_STEP',name,args,flush=True)
        subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/name),*args],cwd=WORKTREE,env=environment(),check=True)
        steps.append(dict(script=name,args=args,began_wall_ns=began,ended_wall_ns=time.time_ns()))
        save(OUT/'P9/final_queue.json',dict(status='offline_closure_running',pid=os.getpid(),began_wall_ns=started,steps=steps,source_sha256=sha(__file__),no_new_windows_or_generation=True))
    manifest=OUT/'PKG/v4/manifest.json';package=json.loads(manifest.read_text())
    assert package['final_report_mode']and package['legacy_numeric_recompute_in_this_invocation']and package['original36_table_SHA_matches']==36 and package['formal31_core_replays_equal']==38
    assert not gz_processes()and not remaining_jobs()
    save(OUT/'P9/closure_complete.json',dict(qualified=True,began_wall_ns=started,ended_wall_ns=time.time_ns(),upstream_jobs_joined_sha256=sha(OUT/'P9/jobs_joined.json'),all_paper_subprocesses_joined=True,paper_manifest_sha256=sha(manifest),original36_equal=True,formal38_replay_equal=True,steps=steps,no_test_or_other_window_started=True,root_must_collect_this_collector_exit=True,source_sha256=sha(__file__)))
    print('ROUND31_OFFLINE_CLOSURE_COMPLETE',sha(manifest),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args();run(a.check)
