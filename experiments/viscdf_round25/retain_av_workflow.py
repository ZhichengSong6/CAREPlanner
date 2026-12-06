"""Serial replay-qualified retirement of exactly the18 old AV containers."""
import subprocess,sys
from round25_common import *

def run():
    tags=sorted(p.parent.name for p in(R24/'windows').glob('c634av*/result.json'))
    if len(tags)!=18:raise RuntimeError('Expected fixed18 AV windows')
    # Finish/retires the already checked pilot first, freeing restore reserve.
    tags.remove('c634ava022e1');tags.insert(0,'c634ava022e1')
    state=dict(tags=tags,completed=[],active=True)
    try:
        for tag in tags:
            packet=OUT/'retention/old_AV/current_retention'/tag
            if(packet/'retired.json').exists():state['completed'].append(tag);continue
            actions=[]
            if not(packet/'prepared.json').exists():actions.append(('retain_old_av.py','prepare',tag))
            if not(packet/'replay.json').exists()or not json.loads((packet/'replay.json').read_text()).get('passed'):actions.append(('retain_old_av.py','replay',tag))
            if not(packet/'corrected_CF_replay.json').exists()or not json.loads((packet/'corrected_CF_replay.json').read_text()).get('passed'):actions.append(('replay_corrected_old_av.py',tag))
            actions.append(('retain_old_av.py','retire',tag))
            for action in actions:
                state.update(current_tag=tag,action=list(action));save(OUT/'retention/old_AV/workflow.json',state)
                subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(action[0])),*action[1:]],cwd=WORKTREE,check=True)
            state['completed'].append(tag);save(OUT/'retention/old_AV/workflow.json',state)
        state['passed']=True
    except BaseException as e:state.update(passed=False,error=repr(e));raise
    finally:state.update(active=False,ended_wall_ns=time.time_ns());save(OUT/'retention/old_AV/workflow.json',state)

if __name__=='__main__':run()
