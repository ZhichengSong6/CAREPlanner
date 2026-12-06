"""Complete the explicit failed-TB2 branch; never starts a task window."""
import subprocess,sys
from round24_common import *

def run():
    receipt=OUT/'host_allocations/failed_model_offline_completion.json';state=dict(active=True,started_wall_ns=time.time_ns(),M_qualified=False,formal_task_starts=0,completed=[])
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous.get('active'):raise RuntimeError('Previous offline completion driver still enrolled active')
        archive=receipt.with_name('failed_model_offline_previous_'+str(time.time_ns())+'.json')
        archive.write_bytes(receipt.read_bytes())
        state.update(completed=previous.get('completed',[])[:],previous_receipt=str(archive),previous_receipt_sha256=sha(archive))
    try:
        if json.loads((OUT/'TB2/V4/assessment.json').read_text())['qualified']:raise RuntimeError('This driver is only for the failed-model branch')
        for script in('generate_scenes.py','check_scene_loading.py','revise_av_cf.py'):
            if script in state['completed']:
                print('FAILED-MODEL OFFLINE reuse completed',script,flush=True);continue
            state.update(phase=script);save(receipt,state);print('FAILED-MODEL OFFLINE',script,flush=True)
            subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(script)),*(['--workers','4']if script=='generate_scenes.py'else[])],cwd=WORKTREE,check=True)
            state['completed'].append(script);save(receipt,state)
        state.update(qualified=True,phase='Failed-model branch offline requirements complete; no F+ task window')
    except BaseException as exc:state.update(qualified=False,error=repr(exc));raise
    finally:state.update(active=False,ended_wall_ns=time.time_ns());save(receipt,state)

if __name__=='__main__':run()
