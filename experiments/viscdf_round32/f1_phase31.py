"""One F1 rehearsal/evaluation only, with explicit gates and no automatic retry."""
import argparse,subprocess,sys
from common31 import *
HERE=Path(__file__).resolve().parent

def resolve(phase,index):
    if type(index)is not int:raise ValueError('Index must be an integer')
    if phase=='rehearsal'and index==0:return 'F1_REHEARSAL'
    if phase=='dev'and 0<=index<19:return 'F1_DEV'
    if phase=='prime-rehearsal'and index==0:return 'F1_PRIME_REHEARSAL'
    if phase=='prime-dev'and 0<=index<19:return 'F1_PRIME_DEV'
    raise ValueError('Only the authorized04 rehearsal and19 dev-A/old-task rows are supported')

def command(script,*args):
    from p0_driver31 import environment
    subprocess.run(['/usr/bin/python3','-u',str(HERE/script),*[str(a)for a in args]],cwd=WORKTREE,env=environment(),check=True)

def native_tag_helper():
    # The retained harness initializes the legacy protocol module paths.
    # Importing tag_for first bypasses that required initialization.
    from harness import round25_windows
    from run_round11_b import tag_for
    return tag_for

def close_receipt(phase,index,attempt=1):
    """Resume only the derived receipt, including after verified raw retirement."""
    import hashlib,zipfile
    from f1_deploy31 import setup
    cohort=resolve(phase,index);setup(cohort)
    from register_windows import register
    row=register(cohort)[index];tag=native_tag_helper()(row,attempt);folder=OUT/'windows'/tag
    compression=json.loads((OUT/'compression29'/(tag+'.json')).read_text())
    assert compression['status']=='completed'
    def retained(name):
        local=folder/name
        if local.exists():return local.read_bytes()
        packet=Path(compression['core']);assert sha(packet)==compression['core_sha256']
        with zipfile.ZipFile(packet)as z:return z.read('window/'+name)
    result_bytes=retained('result.json');result=json.loads(result_bytes);prepared=json.loads(retained('prepared.json'))
    value=dict(qualified=True,tag=tag,phase=phase,index=index,native_manifest_sha256=prepared['native_manifest_sha256'],result_sha256=hashlib.sha256(result_bytes).hexdigest(),wall_ns=time.time_ns(),closed_analysis_only=True,no_window_or_retirement_repeated=True)
    if row.get('planning_file_trace'):
        raw=retained('F1_NOLEAK.json');leak=json.loads(raw);assert leak['qualified']
        target=OUT/'F1/NOLEAK'/(tag+'.json');target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert target.read_bytes()==raw
        else:target.write_bytes(raw)
        value['NOLEAK_sha256']=sha(target)
    save(OUT/'F1/closed_reviews'/(tag+'.json'),value)
    print('F1_WINDOW_CLOSED',tag,'reached',result['reached'],'arrival',result['arrival_sim_s'],flush=True)
    return value

def fixture(prime=False):
    rehearsal_cohort='F1_PRIME_REHEARSAL'if prime else'F1_REHEARSAL'
    assert resolve('rehearsal',0)=='F1_REHEARSAL'and resolve('dev',18)=='F1_DEV'
    for phase,index in [('TEST',0),('dev',19),('dev',-1),('rehearsal',1),('dev',True)]:
        try:resolve(phase,index)
        except ValueError:pass
        else:raise AssertionError('Unauthorized row accepted')
    from f1_deploy31 import setup,prepare
    setup(rehearsal_cohort)
    tag_helper=native_tag_helper()
    from register_windows import register
    base_tag=tag_helper(register(rehearsal_cohort)[0],1)
    # Never prepare again over a completed scientific window.
    ledger=OUT/'windows/starts.jsonl';started={json.loads(l)['tag']for l in ledger.read_text().splitlines()}if ledger.exists()else set()
    attempt=1
    while tag_helper(register(rehearsal_cohort)[0],attempt)in started:attempt+=1
    record=prepare(rehearsal_cohort,0,attempt)
    active=json.loads((OUT/'F1/active_build.json').read_text());deployed=json.loads((OUT/'F1/deployment_qualified.json').read_text())
    assert active['sha256']==record['native_manifest_sha256']==deployed['native_manifest_sha256']
    assert deployed['qualified']and len(deployed['rows'])==16
    registration=json.loads(Path(record['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text());row=registration['rows'][0]
    assert row['generated_scene_index']==4 and row['rehearsal']=='R-F1'and row['planning_file_trace']
    assert record['environment']['CARE_FILE_OPEN_AUDIT']=='false'
    save(OUT/'F1/checks'/('phase_fixture_'+str(time.time_ns())+'.json'),dict(qualified=True,cwd=os.getcwd(),wall_ns=time.time_ns(),source_sha256=sha(__file__),native_manifest_sha256=active['sha256'],tag=record['tag'],negative_phase_cases=5,actual_private_preparation=True,no_simulation=True,no_arm=True))
    print('F1_PHASE_OFFLINE_FIXTURE_PASS',os.getcwd(),flush=True)

def run(phase,index,attempt=1):
    cohort=resolve(phase,index)
    assert not(OUT/'P0/line_stop.json').exists()and not(OUT/'F1/deployment_line_stop.json').exists()and not(OUT/'contact_stop.json').exists()
    evidence=[json.loads(p.read_text())for p in(OUT/'F1/checks').glob('phase_fixture_*.json')]
    assert{str(ROOT),str(WORKTREE)}.issubset({r['cwd']for r in evidence if r['qualified']and r['source_sha256']==sha(__file__)and r['native_manifest_sha256']==json.loads((OUT/'F1/active_build.json').read_text())['sha256']})
    from f1_deploy31 import setup
    setup(cohort)
    from register_windows import register
    tag_for=native_tag_helper()
    row=register(cohort)[index];tag=tag_for(row,attempt);folder=OUT/'windows'/tag
    if(folder/'result.json').exists():raise RuntimeError('A completed first result may not be rerun')
    from audit31 import run as audit
    audit()
    from devb_pause31 import pause
    with pause('F1 '+phase+' window; original generator budget preserved'):
        try:command('f1_task31.py',cohort,index,'--attempt',attempt)
        except BaseException as exc:
            stop=dict(wall_ns=time.time_ns(),tag=tag,phase=phase,reason=repr(exc),F1_related_starts_stopped=True,offline_work_allowed=True,automatic_retry=False)
            policy=json.loads((OUT/'DR/infrastructure_policy.json').read_text())
            stop.update(policy_file=str(OUT/'DR/infrastructure_policy.json'),infrastructure_stage_release_cap=policy['infrastructure_stage_release_cap'],six_mandatory_user_stop_conditions_must_be_reviewed=True)
            save(OUT/'F1/deployment_line_stop.json',stop);append(OUT/'DR/exceptions.jsonl',dict(stop,kind='Stage hold pending infrastructure/six-condition evidence review',check='F1_launch_or_rehearsal',scope='Only this F1 stage; infrastructure repair can self-release under current user policy'))
            raise
        # All following work is post-close analysis. Failures here are auxiliary
        # review failures, never fabricated task failures or a reason to rerun.
        command('f1_finalize31.py',tag,'--closed-review')
        command('bind_capture31.py',tag)
        result=json.loads((folder/'result.json').read_text())
        if not result['reached']:
            from attribution29 import inspect
            evidence=inspect(tag);last=evidence['last_progress_1mm_s'];category='still_progressing'if last>=55 else'no_progress'
            explanation='Last additional1mm goal progress at %.3fs; exact native hold/candidate events and1ms physical states retained.'%last
            command('attribution29.py',tag,'--category',category,'--explanation',explanation)
        command('retention29.py',tag)
    close_receipt(phase,index,attempt)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fixture','rehearsal','dev','prime-rehearsal','prime-dev','resume-closed']);p.add_argument('--phase',choices=['rehearsal','dev','prime-rehearsal','prime-dev'],default='rehearsal');p.add_argument('--index',type=int,default=0);p.add_argument('--prime',action='store_true');p.add_argument('--attempt',type=int,default=1);a=p.parse_args()
    fixture(a.prime)if a.action=='fixture'else close_receipt(a.phase,a.index,a.attempt)if a.action=='resume-closed'else run(a.action,a.index,a.attempt)
