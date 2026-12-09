"""Round31 gate regression, reversible dedup, then real deployment qualification."""
import argparse,subprocess,sys
from common31 import *
from exceptions31 import record,auxiliary
HERE=Path(__file__).resolve().parent
def environment():
    scratch();return dict(os.environ,PYTHONPATH=':'.join([str(HERE),str(HERE/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness'),'/opt/ros/noetic/lib/python3/dist-packages',str(ROOT/'devel/lib/python3/dist-packages')]),LD_LIBRARY_PATH=str(ROOT/'devel/lib')+':/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
def command(script,*args):
    subprocess.run(['/usr/bin/python3','-u',str(HERE/script),*[str(a)for a in args]],cwd=WORKTREE,env=environment(),check=True)
def regress():
    for label,cwd in [('worktree',WORKTREE),('project',ROOT)]:
        result=auxiliary('gate_suite_'+label,['/usr/bin/python3','-u',str(HERE/'aux31.py'),'fixture'],cwd,environment())
        if not result['qualified']:return False
    command('aux31.py','freeze');return True
def prelaunch_dependencies():
    command('audit31.py');proof=json.loads((OUT/'AUX/qualified.json').read_text());assert proof['qualified']
    for r in json.loads((OUT/'AUX/frozen_gates.json').read_text())['files']:assert sha(r['file'])==r['sha256']
def validation(attempt):
    prelaunch_dependencies()
    for index in range(16):
        command('smoke29.py',index,'--attempt',attempt)
        command('smoke_retention31.py','--apply')
        command('smoke_zip_delta31.py','--apply')
        command('static29.py')
        save(OUT/'P0/progress.json',dict(wall_ns=time.time_ns(),attempt=attempt,smokes_completed=index+1,static=False,rehearsal=False))
    command('static29.py');command('aux31.py','paper');command('audit31.py')
    save(OUT/'DK/prelaunch_validation.json',dict(qualified=True,wall_ns=time.time_ns(),smokes=16,static_sha256=sha(OUT/'PREFLT/latest_static.json'),paper36_sha256=sha(OUT/'AUX/paper36.json'),scope='Allows only one R-CLEAN rehearsal before P0 completes'))
    for cwd in(ROOT,WORKTREE):
        subprocess.run(['/usr/bin/python3','-u',str(HERE/'run_task29.py'),'CLEAN','0','--attempt',str(attempt),'--dry-run'],cwd=cwd,env=environment(),check=True)
    pending=OUT/'DR/GPU_recovery_pending.json';release=OUT/'DR/GPU_recovery_release.json'
    if pending.exists()and not release.exists():
        request=json.loads(pending.read_text());assert request['self_release_number']==3 and request['six_mandatory_stop_conditions_present']is False
        reviewed={r['file']:r['sha256']for r in json.loads((OUT/'DA/runtime_review.json').read_text())['rows']}
        proofs=[dict(file=str(p),sha256=sha(p),**json.loads(p.read_text()))for p in(OUT/'F1/checks/full_chain').glob('*.json')]
        proofs=[p for p in proofs if p.get('qualified')is True and p.get('auxiliary_sources')==reviewed and p.get('native_manifest_sha256')==sha(OUT/'c/native_F0L_scope2.json')and p.get('production_GPU_preflight')]
        assert{str(ROOT),str(WORKTREE)}.issubset({p['cwd']for p in proofs})
        value=dict(qualified=True,wall_ns=time.time_ns(),stage='Rehearsal',canonical_stage='rehearsal',auto_release_number=3,stage_auto_release_cap=3,reason='Production CUDA unavailable in prior invocation context before simulation',repair_commit=request['repair_commit'],planning_build_changed=False,frozen_builds_changed=False,two_cwd_actual_regressions=request['two_cwd_regressions'],full_chain_both_CWD=proofs,six_mandatory_user_stop_conditions_present=False,failed_tag='c641pc019e1retry5',failed_arm_count=0,failed_motion_count=0,whole16_revalidation_complete=True,whole_rehearsal_attempt=attempt,result='Allow one complete04 rehearsal in verified host CUDA context; another rehearsal-stage failure exhausts this stage')
        save(release,value);append(OUT/'DR/self_releases.jsonl',value)
    command('run_task29.py','CLEAN',0,'--attempt',attempt)
    close_rehearsal(attempt)

def close_rehearsal(attempt):
    from register_windows import register
    from harness.round25_windows import prepare  # retained import paths before tag helper
    sys.path[:0]=[str(HERE/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    from run_round11_b import tag_for
    tag=tag_for(register('CLEAN')[0],attempt);command('finalize_window.py',tag,'--closed-review')
    folder=OUT/'windows'/tag;r=json.loads((folder/'result.json').read_text());q=json.loads((folder/'record_qualification.json').read_text());c=json.loads((folder/'launch_classification.json').read_text())
    if not(r['valid']and r['safety_pass']and q['qualified']and c['arm_count']==1 and c['planner_motion_commands_after_arm']>0):raise RuntimeError('Actual cleanup rehearsal failed')
    save(OUT/'qualification/RH_F0L.json',dict(qualified=True,tag=tag,native_manifest_sha256=sha(OUT/'c/native_F0L_scope2.json')))
    save(OUT/'P0/qualified.json',dict(qualified=True,wall_ns=time.time_ns(),smokes=16,rehearsal=tag,reached=r['reached'],arrival_sim_s=r['arrival_sim_s'],d_min_m=r['d_min_m'],model='V1'))
    print('ROUND31_P0_PASS',tag,r['reached'],flush=True)
def run():
    if(OUT/'P0/line_stop.json').exists():raise RuntimeError('Production/deployment line already stopped')
    if not regress():print('AUX_STAGE_WAITING_FOR_OFFLINE_REPAIR',flush=True);return
    command('dedup31.py','apply')
    try:validation(1)
    except BaseException as exc:
        # User explicitly authorizes one complete revalidation after restoring
        # changed link groups. No other failed deployment is automatically retried.
        d=json.loads((OUT/'DK/hardlinks/applied.json').read_text())
        append(OUT/'DR/exceptions.jsonl',dict(wall_ns=time.time_ns(),kind='B',check='P0_validation_after_dedup',reason=repr(exc),attempt=1,action='Stop starts; restore and use only the explicitly authorized post-restore validation'if d['groups']else'Stop starts; no links changed to restore'))
        if d['groups']:
            command('dedup31.py','restore')
            try:validation(2)
            except BaseException as second:record('P0_validation_after_restore','B',repr(second),2,'Every launch');raise
        else:record('P0_validation','B',repr(exc),1,'Every launch');raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['regress','run','validate']);a=p.parse_args()
    if a.action=='regress':sys.exit(0 if regress()else 1)
    elif a.action=='validate':validation(1)
    else:run()
