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
    if(OUT/'F1/deployment_line_stop.json').exists():raise RuntimeError('F1 deployment line stopped; no implicit retry')
    approval=json.loads((OUT/'DR/F1_user_reopen.json').read_text());assert approval['approved']and approval['queue_fix_explicitly_approved']
    active=json.loads((OUT/'F1/active_build.json').read_text());assert active['sha256']==approval['native_manifest_sha256']
    freeze=json.loads((OUT/'DR/F1_release_auxiliary_freeze.json').read_text())
    def unchanged():
        for r in freeze['files']:assert sha(r['file'])==r['sha256'],'Release helper changed after freeze: '+r['file']
    unchanged();run()
    run_id=approval['release_id'];record=OUT/'F1/release_runs'/run_id/'started.json'
    if record.exists():raise RuntimeError('This release already started; never resume by skipping selfchecks')
    archive=record.parent/'previous_receipts';archive.mkdir(parents=True,exist_ok=True)
    import shutil
    previous=[]
    for old in sorted((OUT/'F1/SMOKE').glob('*.json')):
        target=archive/old.name;shutil.copyfile(old,target);assert sha(old)==sha(target)
        previous.append(dict(original=str(old),preserved=str(target),sha256=sha(target)))
    save(record,dict(wall_ns=time.time_ns(),release_id=run_id,from_scratch=True,indices=list(range(16)),previous_receipts=previous,native_manifest_sha256=active['sha256'],auxiliary_freeze_sha256=sha(OUT/'DR/F1_release_auxiliary_freeze.json')))
    try:
        with pause('Explicit user reopening: complete16 F1 selfchecks from scratch'):
            for index in range(16):
                unchanged()
                command('f1_smoke31.py','run','--index',index,'--attempt',approval['smoke_attempt'])
                value=json.loads((OUT/'F1/SMOKE'/(str(index)+'.json')).read_text());assert value['qualified']and value['native_manifest_sha256']==active['sha256']
                save(record.parent/('selfcheck_%02d.json'%index),value)
                save(OUT/'F1/deployment_progress.json',dict(release_id=run_id,completed=index+1,total=16,wall_ns=time.time_ns()))
            unchanged();command('f1_smoke31.py','static')
    except BaseException as exc:
        stopped=dict(wall_ns=time.time_ns(),release_id=run_id,reason=repr(exc),F1_related_starts_stopped=True,offline_work_allowed=True,automatic_retry=False,metadata_only_preauthorization_remaining=max(0,1-approval['preauthorization'].get('consumed',0)))
        save(OUT/'F1/deployment_line_stop.json',stopped);append(OUT/'DR/exceptions.jsonl',dict(stopped,kind='B',check='conditional_F1_deployment',scope='F1 P6/P7; classify exact cause before any preauthorized metadata-only release'))
        raise
    save(record.parent/'completed.json',dict(qualified=True,wall_ns=time.time_ns(),selfchecks=16,static_sha256=sha(OUT/'F1/deployment_qualified.json'),native_manifest_sha256=active['sha256']))
    print('F1_ACTUAL_DEPLOYMENT_16_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smokes']);a=p.parse_args();smokes()
