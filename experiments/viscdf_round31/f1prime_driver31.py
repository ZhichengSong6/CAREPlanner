"""Sole authorized F1-prime deployment and dev-A evaluation; no tuning loop."""
import argparse,subprocess,sys
from common31 import *
HERE=Path(__file__).resolve().parent

def command(script,*args,cwd=None):
    from p0_driver31 import environment
    subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/script),*[str(a)for a in args]],cwd=cwd or WORKTREE,env=environment(),check=True)

def run(resume_disk=False,check_only=False):
    from devb_pause31 import pause
    from audit31 import run as audit
    active=json.loads((OUT/'F1/active_build.json').read_text());manifest=Path(active['manifest']);assert manifest.name=='native_F1prime_scope2.json'and sha(manifest)==active['sha256']
    base=OUT/'F1prime/qualification_run'
    start=0
    if resume_disk:
        began=json.loads((base/'started.json').read_text());progress=json.loads((base/'progress.json').read_text())
        assert began['native_manifest_sha256']==active['sha256']and progress['stage']=='actual_selfcheck'and not(base/'completed.json').exists()
        start=progress['completed'];assert 0<start<16
        for index in range(start):
            proof=json.loads((base/('selfcheck_%02d.json'%index)).read_text());assert proof['qualified']and proof['native_manifest_sha256']==active['sha256']
        from f1_deploy31 import setup
        setup('F1_PRIME_SMOKE')
        from register_windows import register
        from f1_phase31 import native_tag_helper
        tag=native_tag_helper()(register('F1_PRIME_SMOKE')[start],1)
        assert not(OUT/'windows'/tag/'smoke_started.json').exists(),'Only a pre-launch disk pause may resume without replaying actual selfchecks'
        from disk_accounting import wait_ready
        disk=wait_ready();assert disk['project_upper_bytes']+14e9<=100e9
        if check_only:
            label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE))
            save(OUT/'F1prime/checks'/('disk_resume_'+label+'.json'),dict(qualified=True,cwd=os.getcwd(),driver_sha256=sha(__file__),native_manifest_sha256=active['sha256'],completed_selfchecks=start,blocked_tag=tag,no_simulation_or_arm=True,disk_upper_bytes=disk['project_upper_bytes'],wall_ns=time.time_ns()))
            print('F1PRIME_DISK_RESUME_READONLY_CHECK_PASS',os.getcwd(),start,flush=True);return
        proofs=[json.loads((OUT/'F1prime/checks'/('disk_resume_'+label+'.json')).read_text())for label in('project','worktree')]
        assert {p['cwd']for p in proofs}=={str(ROOT),str(WORKTREE)}and all(p['qualified']and p['driver_sha256']==sha(__file__)and p['native_manifest_sha256']==active['sha256']and p['completed_selfchecks']==start for p in proofs)
        append(OUT/'DR/decisions.jsonl',dict(wall_ns=time.time_ns(),decision='Resume unstarted selfcheck after authorized current-round lossless raw compression',completed_actual_selfchecks=start,blocked_row_had_no_simulation=True,prior_passes_unchanged=True,no_infrastructure_self_release_charged=True,disk_upper_bytes=disk['project_upper_bytes']))
    else:assert not(base/'started.json').exists(),'Never automatically restart the single iteration'
    assert not(OUT/'contact_stop.json').exists()and not(OUT/'online_stop.json').exists()and not(OUT/'F1/deployment_line_stop.json').exists()
    if not resume_disk:save(base/'started.json',dict(wall_ns=time.time_ns(),native_manifest_sha256=active['sha256'],single_devA_iteration=True,original_F1_gate_archive_sha256=sha(OUT/'F1prime/original_F1_gate_archive/manifest.json')))
    audit()
    with pause('New F1prime build: all16 actual selfchecks, no generator concurrency'):
        for index in range(start,16):
            command('f1_smoke31.py','run','--cohort','F1_PRIME_SMOKE','--index',index)
            command('smoke_retention31.py','--apply')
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
        command('extra_retention31.py','--apply')
        command('static29.py')
        save(base/'progress.json',dict(stage='devA_and_old9',completed=index+1,total=19,wall_ns=time.time_ns()))
    save(base/'completed.json',dict(wall_ns=time.time_ns(),native_manifest_sha256=active['sha256'],actual_selfchecks=16,rehearsals=1,formal_windows=19,devB_results_not_used_to_change_build=True))
    print('F1PRIME_DEV_A_OLD9_CLOSED',flush=True)
def resume_qualified_rehearsal():
    active=json.loads((OUT/'F1/active_build.json').read_text());assert active['sha256']=='12bd2613a6314aa8d2003ddb3c772a54ca8c438f732c3f3cf68a8412c72ceed3'
    release=json.loads((OUT/'DR/F1prime_rehearsal_scheduler_release.json').read_text())
    assert release['qualified']and release['native_manifest_sha256']==active['sha256']and release['driver_sha256']==sha(__file__)
    base=OUT/'F1prime/qualification_run';assert not(base/'evaluation_resume_started.json').exists()
    save(base/'evaluation_resume_started.json',dict(wall_ns=time.time_ns(),release_sha256=sha(OUT/'DR/F1prime_rehearsal_scheduler_release.json'),whole_rehearsal_attempt=2,no_completed_formal_window_repeated=True))
    command('f1_phase31.py','prime-rehearsal','--attempt',2)
    for index in range(19):
        command('f1_phase31.py','prime-dev','--index',index)
        command('extra_retention31.py','--apply')
        command('static29.py')
        save(base/'progress.json',dict(stage='devA_and_old9',completed=index+1,total=19,wall_ns=time.time_ns()))
    save(base/'completed.json',dict(wall_ns=time.time_ns(),native_manifest_sha256=active['sha256'],actual_selfchecks=16,rehearsals=2,formal_windows=19,devB_results_not_used_to_change_build=True))
    print('F1PRIME_DEV_A_OLD9_CLOSED',flush=True)

def remaining_formal(check_only=False):
    from f1_deploy31 import setup
    from f1_phase31 import native_tag_helper
    from register_windows import register
    setup('F1_PRIME_DEV');rows=register('F1_PRIME_DEV');tag_for=native_tag_helper()
    active=json.loads((OUT/'F1/active_build.json').read_text());assert active['sha256']=='12bd2613a6314aa8d2003ddb3c772a54ca8c438f732c3f3cf68a8412c72ceed3'
    start=0
    for index,row in enumerate(rows):
        tag=tag_for(row,1);receipt=OUT/'F1/closed_reviews'/(tag+'.json')
        if not receipt.exists():break
        value=json.loads(receipt.read_text());assert value['qualified']and value['native_manifest_sha256']==active['sha256'];start+=1
    assert 0<start<19
    for row in rows[start:]:
        tag=tag_for(row,1);assert not(OUT/'windows'/tag/'result.json').exists(),'Never rerun an existing result'
    from disk_accounting import wait_ready
    disk=wait_ready();assert disk['project_upper_bytes']+14e9<=100e9
    if check_only:
        label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE))
        save(OUT/'F1prime/checks'/('remaining_formal_'+label+'.json'),dict(qualified=True,cwd=os.getcwd(),driver_sha256=sha(__file__),native_manifest_sha256=active['sha256'],next_index=start,completed_formal_windows_preserved=start,no_simulation_or_arm=True,wall_ns=time.time_ns()))
        print('F1PRIME_REMAINING_FORMAL_OFFLINE_PASS',os.getcwd(),start,flush=True);return
    proofs=[json.loads((OUT/'F1prime/checks'/('remaining_formal_'+label+'.json')).read_text())for label in('project','worktree')]
    assert {p['cwd']for p in proofs}=={str(ROOT),str(WORKTREE)}and all(p['qualified']and p['driver_sha256']==sha(__file__)and p['next_index']==start and p['native_manifest_sha256']==active['sha256']for p in proofs)
    assert not(OUT/'F1/deployment_line_stop.json').exists()and not(OUT/'contact_stop.json').exists()and not(OUT/'online_stop.json').exists()
    base=OUT/'F1prime/qualification_run';receipt=base/('remaining_from_%02d.json'%start);assert not receipt.exists()
    save(receipt,dict(wall_ns=time.time_ns(),next_index=start,previous_results_not_repeated=True,native_manifest_sha256=active['sha256']))
    for index in range(start,19):
        command('f1_phase31.py','prime-dev','--index',index)
        command('extra_retention31.py','--apply')
        command('static29.py')
        save(base/'progress.json',dict(stage='devA_and_old9',completed=index+1,total=19,wall_ns=time.time_ns()))
    save(base/'completed.json',dict(wall_ns=time.time_ns(),native_manifest_sha256=active['sha256'],actual_selfchecks=16,rehearsals=2,formal_windows=19,devB_results_not_used_to_change_build=True))
    print('F1PRIME_DEV_A_OLD9_CLOSED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume-disk-pause',action='store_true');p.add_argument('--check-disk-resume',action='store_true');p.add_argument('--resume-qualified-rehearsal',action='store_true');p.add_argument('--resume-remaining-formal',action='store_true');p.add_argument('--check-remaining-formal',action='store_true');a=p.parse_args();remaining_formal(a.check_remaining_formal)if(a.resume_remaining_formal or a.check_remaining_formal)else resume_qualified_rehearsal()if a.resume_qualified_rehearsal else run(a.resume_disk_pause or a.check_disk_resume,a.check_disk_resume)
