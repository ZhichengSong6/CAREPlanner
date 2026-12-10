"""Metadata and installed no-arm hook regression, never starts any process."""
import copy,sys
from common31 import *
def run(prime=False):
    cohort='F1_PRIME_SMOKE'if prime else'F1_SMOKE'
    from f1_smoke_mode31 import is_smoke_row
    good=dict(deployment_smoke=True,report_group='F1_SMOKE',user_stack='F1',f1_features=True,native_record='native_F1_scope2.json')
    assert is_smoke_row(good)
    for key,value in [('deployment_smoke',False),('report_group','SMOKE'),('user_stack','F0L'),('f1_features',False),('native_record','native_F0L_scope2.json')]:
        assert not is_smoke_row(dict(good,**{key:value}))
    from f1_deploy31 import prepare
    prepared=prepare(cohort,0,4)
    active=json.loads((OUT/'F1/active_build.json').read_text());assert prepared['native_manifest_sha256']==active['sha256']
    script=Path(prepared['folder'])/'baseline/fixed/runtime/scripts/wait_for_phase_d_goal.py'
    text=script.read_text();assert text.count('from f1_smoke_mode31 import finish')==1
    assert text.index('from f1_smoke_mode31 import finish')<text.index('arm_pub.publish(args.arm_token)')
    assert prepared['environment']['CARE_FILE_OPEN_AUDIT']=='false'
    old=Path(__file__).with_name('smoke_mode.py')
    result=dict(qualified=True,cwd=os.getcwd(),wall_ns=time.time_ns(),tag=prepared['tag'],installed_goal_script_sha256=sha(script),helper_sha256=sha(Path(__file__).with_name('f1_smoke_mode31.py')),legacy_helper_sha256=sha(old),negative_metadata_cases=5,no_simulation=True,no_arm=True,no_gate_relaxed=True)
    save(OUT/'F1/checks'/('deployment_hook_'+str(time.time_ns())+'.json'),result);print('F1_DEPLOYMENT_HOOK_OFFLINE_PASS',os.getcwd(),flush=True)
if __name__=='__main__':run('--prime'in sys.argv)
