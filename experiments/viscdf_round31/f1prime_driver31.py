"""Sole authorized F1-prime deployment and dev-A evaluation; no tuning loop."""
import argparse,subprocess,sys
from common31 import *
HERE=Path(__file__).resolve().parent

def command(script,*args,cwd=None):
    from p0_driver31 import environment
    subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/script),*[str(a)for a in args]],cwd=cwd or WORKTREE,env=environment(),check=True)

def run():
    from devb_pause31 import pause
    from audit31 import run as audit
    active=json.loads((OUT/'F1/active_build.json').read_text());manifest=Path(active['manifest']);assert manifest.name=='native_F1prime_scope2.json'and sha(manifest)==active['sha256']
    base=OUT/'F1prime/qualification_run';assert not(base/'started.json').exists(),'Never automatically restart the single iteration'
    assert not(OUT/'contact_stop.json').exists()and not(OUT/'online_stop.json').exists()and not(OUT/'F1/deployment_line_stop.json').exists()
    save(base/'started.json',dict(wall_ns=time.time_ns(),native_manifest_sha256=active['sha256'],single_devA_iteration=True,original_F1_gate_archive_sha256=sha(OUT/'F1prime/original_F1_gate_archive/manifest.json')))
    audit()
    with pause('New F1prime build: all16 actual selfchecks, no generator concurrency'):
        for index in range(16):
            command('f1_smoke31.py','run','--cohort','F1_PRIME_SMOKE','--index',index)
            value=json.loads((OUT/'F1/SMOKE'/(str(index)+'.json')).read_text());assert value['qualified']and value['native_manifest_sha256']==active['sha256']
            save(base/('selfcheck_%02d.json'%index),value)
            save(base/'progress.json',dict(stage='actual_selfcheck',completed=index+1,total=16,wall_ns=time.time_ns()))
        command('f1_smoke31.py','static','--cohort','F1_PRIME_SMOKE')
    audit()
    for cwd in(ROOT,WORKTREE):
        command('f1_phase31.py','fixture','--prime',cwd=cwd)
        command('f1_task31.py','F1_PRIME_REHEARSAL',0,'--dry-run',cwd=cwd)
    command('f1_phase31.py','prime-rehearsal')
    for index in range(19):
        command('f1_phase31.py','prime-dev','--index',index)
        save(base/'progress.json',dict(stage='devA_and_old9',completed=index+1,total=19,wall_ns=time.time_ns()))
    save(base/'completed.json',dict(wall_ns=time.time_ns(),native_manifest_sha256=active['sha256'],actual_selfchecks=16,rehearsals=1,formal_windows=19,devB_results_not_used_to_change_build=True))
    print('F1PRIME_DEV_A_OLD9_CLOSED',flush=True)
if __name__=='__main__':run()
