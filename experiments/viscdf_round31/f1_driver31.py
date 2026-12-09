"""Serial F1 deployment block; generator pauses parent-first, no automatic retries."""
import argparse,subprocess,sys
from common31 import *
HERE=Path(__file__).resolve().parent

def command(script,*args):
    from p0_driver31 import environment
    subprocess.run(['/usr/bin/python3','-u',str(HERE/script),*[str(v)for v in args]],cwd=WORKTREE,env=environment(),check=True)

def smokes():
    from devb_pause31 import pause
    from audit31 import run
    run()
    save(OUT/'F1/deployment_block_started.json',dict(wall_ns=time.time_ns(),no_other_compute_during_simulation=True))
    with pause('F1 actual16 ready-only deployment self-checks'):
        for index in range(16):
            completed=OUT/'F1/SMOKE'/(str(index)+'.json')
            if completed.exists() and json.loads(completed.read_text())['qualified']:continue
            if completed.exists():
                approval=json.loads((OUT/'DR/F1_user_reopen.json').read_text())
                assert approval['approved'] and approval['failed_smoke_sha256']==sha(completed)
            # The genuine deployment failure remains preserved as attempt2.
            # Corrected attempt3 needs explicit user reopening plus two-cwd proof.
            attempt=4 if index==0 else 1
            command('f1_smoke31.py','run','--index',index,'--attempt',attempt)
            save(OUT/'F1/deployment_progress.json',dict(completed=index+1,total=16,wall_ns=time.time_ns()))
        command('f1_smoke31.py','static')
    print('F1_ACTUAL_DEPLOYMENT_16_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smokes']);a=p.parse_args();smokes()
