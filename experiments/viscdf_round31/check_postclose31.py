"""Read-only postclosed tag/source lookup, never launches or scores a task."""
import sys
from common31 import *
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'harness'),str(HERE),str(WORKTREE/'experiments/viscdf_round22/harness')]
def run():
    from register_windows import register
    from harness.round25_windows import prepare
    from run_round11_b import tag_for
    row=register('CLEAN')[0];tag=tag_for(row,5);assert tag=='c641pc019e1retry4';folder=OUT/'windows'/tag
    assert json.loads((folder/'ladder_native_return.json').read_text())['error']is None
    classification=json.loads((folder/'launch_classification.json').read_text());assert classification['arm_count']==1 and classification['planner_motion_commands_after_arm']>0
    save(OUT/'AUX/postclose_lookup'/('check_'+str(time.time_ns())+'.json'),dict(qualified=True,cwd=os.getcwd(),tag=tag,p0_driver_sha256=sha(HERE/'p0_driver31.py'),no_repeat_launch_or_smoke=True));print('POSTCLOSED_LOOKUP_PASS',os.getcwd(),tag,flush=True)
if __name__=='__main__':run()
