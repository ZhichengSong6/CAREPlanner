"""Fault tests of the exact final-arm guard without any ROS/Gazebo process."""
import ast
import json
from pathlib import Path
import types
import time
from common import WORKTREE,OUT,TMP,save,sha

def run():
    source=WORKTREE/'experiments/viscdf_round23/harness/round22_prearm.py'
    tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='assert_can_arm')
    root=TMP/('arm_guard_'+str(time.time_ns()));root.mkdir();rows=[]
    for name in ('healthy','hard_stop','diagnostic_abort','not_ready','dead_supervisor','stale_physics','future_physics'):
        folder=root/name;folder.mkdir();window=folder/'window';window.mkdir()
        ns=dict(OUT=folder,folder=lambda:window,json=json,_ready=name!='not_ready',
            _monitor=types.SimpleNamespace(poll=lambda:1 if name=='dead_supervisor' else None),
            rospy=types.SimpleNamespace(Time=types.SimpleNamespace(now=lambda:types.SimpleNamespace(to_nsec=lambda:1_000_000_000))))
        save(window/'supervisor_live.json',dict(ready=True,checked_physics_ns=700_000_000 if name=='stale_physics' else 1_001_000_000 if name=='future_physics' else 999_000_000))
        if name=='hard_stop':save(folder/'online_stop.json',dict(test_fixture=True))
        if name=='diagnostic_abort':save(window/'diagnostic_abort.json',dict(test_fixture=True))
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
        error=None
        try:ns['assert_can_arm']()
        except RuntimeError as e:error=str(e)
        if (error is None)!=(name=='healthy'):raise RuntimeError('Final-arm guard fault case failed '+name)
        rows.append(dict(case=name,allowed=error is None,reason=error))
    result=dict(passed=True,rows=rows,production_guard_source_sha256=sha(source),
        live_stop_files_touched=False,task_starts=0,scope='Exact production final-arm guard function, isolated filesystem/clock fixtures; all fixture markers retained')
    save(OUT/'checks/final_arm_guard.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':run()
