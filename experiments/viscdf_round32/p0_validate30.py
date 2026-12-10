"""One ordered post-cleanup validation; any failure closes the launch line."""
import subprocess,sys
from common30 import *
def command(script,*args):
    p=WORKTREE/'experiments/viscdf_round32'/script
    subprocess.run([sys.executable,'-u',str(p),*[str(x)for x in args]],cwd=WORKTREE,check=True)
def run():
    if not(OUT/'DK/remaining_cleanup_done.json').exists():raise RuntimeError('Finish ordered P0 cleanup first')
    if(OUT/'P0/line_stop.json').exists():raise RuntimeError('P0 validation already stopped; no retries')
    save(OUT/'P0/validation_started.json',dict(wall_ns=time.time_ns(),repeat_forbidden=True,formal=0,nonformal=0))
    try:
        command('audit30.py')
        for index in range(16):
            print('P0_SMOKE_BEGIN',index,flush=True);command('smoke29.py',index)
            save(OUT/'P0/validation_progress.json',dict(wall_ns=time.time_ns(),smokes_completed=index+1,static=False,paper=False,rehearsal=False))
        command('static29.py')
        print('P0_PAPER_RECHECK_BEGIN',flush=True);command('recheck_v2_30.py')
        proof=json.loads((OUT/'DK/protected_verification.json').read_text());assert proof['qualified']
        save(OUT/'DK/prelaunch_validation.json',dict(qualified=True,wall_ns=time.time_ns(),smokes=16,static_sha256=sha(OUT/'PREFLT/latest_static.json'),paper_recheck_sha256=sha(OUT/'DK/paper_recheck/result.json'),protected_verification_sha256=sha(OUT/'DK/protected_verification.json'),scope='First three P0 checks complete, authorizes only the one post-cleanup rehearsal; P0 fully passes only after that actual window.'))
        print('P0_CLEAN_REHEARSAL_BEGIN',flush=True)
        command('audit30.py');command('run_task29.py','GEN',0)
        tag='c640pc019e1';command('finalize_window.py',tag,'--closed-review')
        r=json.loads((OUT/'windows'/tag/'result.json').read_text());q=json.loads((OUT/'windows'/tag/'record_qualification.json').read_text());c=json.loads((OUT/'windows'/tag/'launch_classification.json').read_text())
        if not(r['valid']and r['safety_pass']and q['qualified']and c['arm_count']==1):raise RuntimeError('Post-cleanup actual rehearsal failed')
        command('retention29.py',tag)
        save(OUT/'P0/qualified.json',dict(qualified=True,wall_ns=time.time_ns(),smokes=16,cleanup_rehearsal=tag,arrival=r['reached'],arrival_sim_s=r['arrival_sim_s'],d_min_m=r['d_min_m'],LOG=True,all_required_checks=True,tests_authorized=False))
        print('P0_VALIDATION_PASS',tag,r['reached'],r['arrival_sim_s'],flush=True)
    except BaseException as exc:
        save(OUT/'P0/line_stop.json',dict(wall_ns=time.time_ns(),reason=repr(exc),all_further_launches_stopped=True,further_cleanup_stopped=True,offline_diagnosis_and_P7_only=True,task='Round30 P0 post-cleanup validation'))
        raise
if __name__=='__main__':run()
