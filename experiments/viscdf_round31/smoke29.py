"""Round29 readiness coverage, with file tracing unconditionally disabled."""
import argparse,subprocess,sys
from round26_common import *
from deployment_identity import fingerprint

def run(index,attempt=1):
    if(OUT/'contact_stop.json').exists()or(OUT/'P0/line_stop.json').exists():raise RuntimeError('Deployment/contact line stopped')
    os.environ.update(CARE_ROUND25_COHORT='SMOKE',CARE_FILE_OPEN_AUDIT='false')
    from register_windows import register
    from harness.round25_windows import prepare
    from run_round11_b import tag_for
    row=register('SMOKE')[index];tag=tag_for(row,attempt);folder=OUT/'windows'/tag
    if(folder/'smoke_started.json').exists():raise RuntimeError('Do not reuse a completed/started smoke')
    from readiness_pipe import install
    install(folder);prepared=prepare(index,attempt)
    assert prepared['environment']['CARE_FILE_OPEN_AUDIT']=='false'
    from disk_accounting import watch,wait_ready
    watch(tag,Path(prepared['folder']));disk=wait_ready()
    if disk['project_upper_bytes']+14e9>100e9:raise RuntimeError('Insufficient14GB reserve; offline work allowed')
    save(folder/'smoke_started.json',dict(index=index,attempt=attempt,wall_ns=time.time_ns(),counted_start=False,tracing=False))
    from exclusive_compute import allocation
    began=time.time_ns()
    with allocation('Round29 ready-only smoke, no tracing or arm'):
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('ladder29.py')),'--child',tag],start_new_session=True)
        observer=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('ladder_observe.py')),str(folder),str(p.pid)])
        code=None
        try:code=p.wait(timeout=650)
        finally:
            save(folder/'ladder_child_ended.json',dict(returncode=code,wall_ns=time.time_ns()));observer.wait(timeout=10)
    from launch_evidence import assess
    c=assess(tag,rehearsal=True)
    inner=Path(prepared['folder'])/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_attempt.json')
    checks=dict(child_completed=code==0,real_ready_receipt=(folder/'smoke_ready.json').exists(),arm_zero=c['arm_count']==0,motion_zero=c['tracker_original_outputs_total']==0,native_cleanup=inner.exists()and not json.loads(inner.read_text()).get('cleanup',{}).get('remaining',['unknown']))
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('review_prearm_stop.py')),tag],check=True)
    independent=json.loads((folder/'prearm_independent_review.json').read_text());checks['independent_safe']=independent['safety_conditions_absent_in_observed_interval']
    receipt=dict(qualified=all(checks.values()),checks=checks,tag=tag,index=index,mode=row['report_stack'],scene=row['generated_scene_index'],began_wall_ns=began,ended_wall_ns=time.time_ns(),counted_start=False,benchmark_arm_count=c['arm_count'],planner_motion_commands=c['tracker_original_outputs_total'],deployment_identity=fingerprint(row),file_tracing=False,raw_retained=True)
    save(folder/'smoke_result.json',receipt)
    if independent['contacts']:save(OUT/'contact_stop.json',dict(tag=tag,contacts=independent['contacts'],wall_ns=time.time_ns()))
    if not receipt['qualified']:raise RuntimeError('Smoke failed '+str(checks))
    save(OUT/'SMOKE/qualified'/('%s_%02d.json'%(row['report_stack'],row['generated_scene_index'])),receipt)
    print('SMOKE PASS',index,tag,'arm0 motion0',flush=True)
    return receipt

if __name__=='__main__':
    sys.path[:0]=[str(Path(__file__).parent/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    p=argparse.ArgumentParser();p.add_argument('index',type=int);p.add_argument('--attempt',type=int,default=1);a=p.parse_args();run(a.index,a.attempt)
