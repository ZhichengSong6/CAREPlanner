"""Actual final deployment preparation only; never launch a child runtime."""
import sys
from common31 import *
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'harness'),str(HERE),str(WORKTREE/'experiments/viscdf_round22/harness')]
def run(attempt):
    assert(OUT/'P0/line_stop.json').exists(),'This is a proposed offline repair, not authority to reopen'
    os.environ.update(CARE_ROUND25_COHORT='SMOKE',CARE_FILE_OPEN_AUDIT='false')
    from register_windows import register
    from harness.round25_windows import prepare
    from run_round11_b import tag_for
    from readiness_pipe import install
    row=register('SMOKE')[0];tag=tag_for(row,attempt);folder=OUT/'windows'/tag;install(folder)
    from harness.round25_windows import prepare
    prepared=prepare(0,attempt);runtime=Path(prepared['folder'])/'baseline/fixed/runtime';env=dict(prepared['environment'],**prepared['changes'])
    expected=HERE/'static_scene_monitor_multi.py';assert sha(runtime/'scripts/static_scene_monitor.py')==sha(expected)
    assert env['CARE_DEPLOYMENT_SMOKE']=='true'and env['CARE_FIXED_MASK_FILE']
    assert env['CARE_ROUND25_STACK']=='F0L'and env['CARE_AV_RANDOM_VIEW']=='false'and env['CARE_AV_GEOMETRIC_GUIDANCE']=='false'
    assert env['ACTUATOR_COMMAND_WATCHDOG']=='false'and env['CARE_VISCDF_ONLY_VIEW_SEARCH']=='false'
    assert(folder/'readiness_install.json').exists();assert(folder/'generated_scene_binding.json').exists()
    watcher=(runtime/'scripts/wait_for_phase_d_goal.py').read_text();assert 'finish(args)'in watcher and 'round22_prearm.before_arm()'in watcher
    assert json.loads((folder/'generated_scene_binding.json').read_text())['index']==4
    from audit31 import frozen
    proof=frozen()
    result=dict(qualified=True,wall_ns=time.time_ns(),cwd=os.getcwd(),tag=tag,attempt=attempt,prepared_runtime=str(runtime),smoke_motion_disabled_in_generated_observer=True,actual_final_multibox_SHA=sha(expected),readiness_drain_present=True,generated_world_bound=True,frozen_builds_unchanged=proof,Gazebo_or_ROS_master_launched=False,line_stop_preserved_sha256=sha(OUT/'P0/line_stop.json'))
    save(OUT/'checks/installation_repair'/('attempt_'+str(attempt)+'.json'),result);print('FULL_DEPLOYMENT_PREPARATION_FIXTURE_PASS',os.getcwd(),tag,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
