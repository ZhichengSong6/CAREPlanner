"""Registered reversible consolidation plus mandatory full P0 revalidation."""
import argparse,shutil,subprocess
from common31 import *
HERE=Path(__file__).resolve().parent
FOLDER=OUT/'DK/hardlinks_followup_1'

def next_attempt():
    from register_windows import register
    from harness import round25_windows
    from run_round11_b import tag_for
    rows=[*register('SMOKE'),register('CLEAN')[0]];used=[]
    for row in rows:
        base=tag_for(row,1)
        for old in(OUT/'windows').glob(base+'*'):
            if old.name==base:used.append(1)
            elif old.name.startswith(base+'retry')and old.name[len(base+'retry'):].isdigit():used.append(int(old.name[len(base+'retry'):])+1)
    return max(used,default=0)+1

def check():
    from audit31 import frozen
    frozen();plan=json.loads((FOLDER/'plan.json').read_text())
    assert sha(FOLDER/'plan.json')==json.loads((FOLDER/'plan_SHA.json').read_text())['sha256']
    assert not(FOLDER/'applied.json').exists()
    assert plan['root']==str(TMP.parent)and not plan['fixture']
    for group in plan['groups']:
        for r in group['entries']:
            p=Path(r['path']);assert under(p,TMP.parent)and not under(p,TMP)and not p.is_symlink()
            st=p.stat();assert(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(r['dev'],r['inode'],r['size'],r['mtime_ns'])
    # A no-arm smoke does not enter the production CUDA shell preflight.
    # Check the real production interpreter in the same host execution context
    # before touching link topology or spending another actual launch.
    from paths_config31 import PRODUCTION_GPU_PYTHON
    gpu=subprocess.run([str(PRODUCTION_GPU_PYTHON),'-c',"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"],cwd=os.getcwd(),check=True,capture_output=True,text=True)
    attempt=next_attempt();label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE))
    save(FOLDER/('precheck_'+label+'.json'),dict(qualified=True,cwd=os.getcwd(),source_sha256=sha(__file__),plan_sha256=sha(FOLDER/'plan.json'),groups=len(plan['groups']),next_attempt=attempt,no_simulation_or_arm=True,production_CUDA_preflight=True,GPU=gpu.stdout.strip(),wall_ns=time.time_ns()))
    print('FOLLOWUP_DEDUP_PREFLIGHT_PASS',os.getcwd(),attempt,flush=True)
    return attempt

def run():
    from p0_driver31 import validation,command,environment
    from devb_pause31 import pause
    from dedup31 import apply,restore
    from audit31 import frozen
    assert not(OUT/'P0/line_stop.json').exists(),'P0 is stopped; offline fixes do not authorize another recovery attempt'
    proofs=[json.loads((FOLDER/('precheck_'+label+'.json')).read_text())for label in('project','worktree')]
    assert{p['cwd']for p in proofs}=={str(ROOT),str(WORKTREE)}and all(p['qualified']and p['production_CUDA_preflight']and p['source_sha256']==sha(__file__)and p['plan_sha256']==sha(FOLDER/'plan.json')for p in proofs)
    attempt=next_attempt();assert all(p['next_attempt']==attempt for p in proofs)
    assert not(FOLDER/'applied.json').exists()
    before=json.loads((STUDY/'viscdf_round23/disk_v2/live.json').read_text())['project_upper_bytes']
    archive=FOLDER/'before_validation';archive.mkdir(parents=True,exist_ok=True)
    for src in[OUT/'P0/qualified.json',OUT/'PREFLT/latest_static.json',*sorted((OUT/'SMOKE/qualified').glob('*.json'))]:
        target=archive/src.relative_to(OUT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target);assert sha(src)==sha(target)
    save(FOLDER/'validation_started.json',dict(wall_ns=time.time_ns(),attempt=attempt,source_sha256=sha(__file__),plan_sha256=sha(FOLDER/'plan.json'),all16_from_scratch=True,old_qualification_preserved=True,before_used_bytes=before))
    with pause('Authorized followup immutable hardlink consolidation and all16 P0 revalidations; generator budget preserved'):
        apply(FOLDER);frozen()
        try:
            # The previous reserve refusal happened before the last selfcheck
            # began. Validate the repaired infrastructure before restarting
            # the complete actual16 stage, with no weakened live gate.
            for cwd in(ROOT,WORKTREE):
                subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/'run_task29.py'),'CLEAN','0','--attempt',str(attempt),'--dry-run'],cwd=cwd,env=environment(),check=True)
            reviewed={r['file']:r['sha256']for r in json.loads((OUT/'DA/runtime_review.json').read_text())['rows']}
            proofs=[dict(file=str(p),sha256=sha(p),**json.loads(p.read_text()))for p in(OUT/'F1/checks/full_chain').glob('*.json')]
            proofs=[p for p in proofs if p.get('qualified')is True and p.get('auxiliary_sources')==reviewed and p.get('native_manifest_sha256')==sha(OUT/'c/native_F0L_scope2.json')]
            assert{str(ROOT),str(WORKTREE)}.issubset({p['cwd']for p in proofs})
            pending=OUT/'DR/P0_retention_recovery_pending.json';release=OUT/'DR/P0_retention_recovery_release.json'
            if pending.exists()and not release.exists():
                request=json.loads(pending.read_text());assert request['auto_release_number']==1
                value=dict(qualified=True,wall_ns=time.time_ns(),canonical_stage='P0_serial_selfcheck_retention',stage='Selfcheck batch retention',auto_release_number=1,stage_auto_release_cap=3,reason='Capacity refused last no-arm configuration before launch; defer-all archival schedule was wrong',repair_commit=request['repair_commit'],two_cwd_regressions=request['two_cwd_regressions'],full_chain_both_CWD=proofs,planning_build_changed=False,frozen_builds_changed=False,six_mandatory_user_stop_conditions_present=False,action='Restart all16 with immediate per-item verified compression and static precheck; reserve checks unchanged')
                save(release,value);append(OUT/'DR/self_releases.jsonl',value)
            path_request=OUT/'DR/absolute_freeze_recovery_pending.json';path_release=OUT/'DR/absolute_freeze_recovery_release.json'
            if path_request.exists()and not path_release.exists():
                request=json.loads(path_request.read_text());assert request['auto_release_number']==2
                value=dict(qualified=True,wall_ns=time.time_ns(),stage='Full-chain no-simulation preflight',canonical_stage='full_chain_preflight',auto_release_number=2,stage_auto_release_cap=3,reason='Freeze helper emitted cwd-relative paths; project-root full-chain dry run correctly rejected them before simulation',repair_commit=request['repair_commit'],two_cwd_regressions=request['two_cwd_regressions'],full_chain_both_CWD=proofs,planning_build_changed=False,frozen_builds_changed=False,six_mandatory_user_stop_conditions_present=False,result='Both actual current-source dry runs passed; allow the complete selfcheck-stage restart')
                save(path_release,value);append(OUT/'DR/self_releases.jsonl',value)
            validation(attempt)
            tag=json.loads((OUT/'P0/qualified.json').read_text())['rehearsal']
            command('retention29.py',tag)
            command('smoke_retention31.py','--apply')
            command('extra_retention31.py','--apply')
            command('static29.py')
            command('f1_smoke31.py','static','--cohort','F1_PRIME_SMOKE')
            frozen()
        except BaseException as error:
            save(FOLDER/'validation_failure.json',dict(wall_ns=time.time_ns(),reason=repr(error),starts_stopped=True,restoration_requested=True))
            restore(FOLDER)
            save(OUT/'P0/line_stop.json',dict(wall_ns=time.time_ns(),reason='Followup hardlink validation failed; original bytes/modes/links restored',evidence=str(FOLDER/'validation_failure.json'),offline_work_allowed=True))
            raise
        save(FOLDER/'qualified.json',dict(qualified=True,wall_ns=time.time_ns(),attempt=attempt,selfchecks=16,static_and_original36_SHA_passed=True,scene04_rehearsal=tag,P0_qualification_sha256=sha(OUT/'P0/qualified.json'),F1prime_static_sha256=sha(OUT/'F1/deployment_qualified.json'),restoration_manifest_sha256=sha(FOLDER/'restoration_manifest.json'),all_frozen_byte_fingerprints_unchanged=True))
    print('FOLLOWUP_DEDUP_AND_REQUIRED_REVALIDATION_PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--transaction',default='hardlinks_followup_1');a=p.parse_args()
    assert a.transaction.startswith('hardlinks_followup_')and a.transaction[len('hardlinks_followup_'):].isdigit()
    FOLDER=OUT/'DK'/a.transaction
    check()if a.check else run()
