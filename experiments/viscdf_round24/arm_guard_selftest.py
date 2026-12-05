"""Fault tests of the exact final-arm guard without any ROS/Gazebo process."""
import ast
import json
import os
from pathlib import Path
import types
import time
from round24_common import WORKTREE,OUT,TMP,save,sha

def run():
    source=WORKTREE/'experiments/viscdf_round24/harness/round22_prearm.py'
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
    poll_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='poll_stop')
    poll_rows=[];poll_root=root/'poll';poll_root.mkdir()
    for name in ('live_no_abort','dead_supervisor','existing_diagnostic','retained_hard_stop'):
        folder=poll_root/name;folder.mkdir();window=folder/'window';window.mkdir();holds=[]
        marker=folder/'online_stop.json';diagnostic=window/'diagnostic_abort.json'
        if name=='retained_hard_stop':save(marker,dict(test_fixture=True,reason='contact'))
        if name=='existing_diagnostic':save(diagnostic,dict(test_fixture=True,reason='previous_diagnostic'))
        preserved={p:p.read_bytes() for p in (marker,diagnostic) if p.exists()}
        ns=dict(OUT=folder,folder=lambda:window,json=json,os=os,time=time,_stationary=.9,_stop_start=0.,
            _monitor=types.SimpleNamespace(poll=lambda:None if name=='live_no_abort' else 1),
            _state=types.SimpleNamespace(velocity=[0.]*7),_token=0,_hold=types.SimpleNamespace(publish=holds.append),
            Bool=lambda **values:values,rospy=types.SimpleNamespace(Time=types.SimpleNamespace(now=lambda:types.SimpleNamespace(to_sec=lambda:1.))))
        exec(compile(ast.Module(body=[poll_node],type_ignores=[]),str(source),'exec'),ns)
        stopped=ns['poll_stop']()
        if stopped!=(name!='live_no_abort'):raise RuntimeError('Stop polling fault case failed '+name)
        for path,contents in preserved.items():
            if path.read_bytes()!=contents:raise RuntimeError('Retained marker changed '+name)
        if name in ('dead_supervisor','existing_diagnostic'):
            if marker.exists() or not diagnostic.exists():raise RuntimeError('Observer health failure polluted hard-stop channel')
        if name=='retained_hard_stop' and diagnostic.exists():raise RuntimeError('Hard stop was relabelled diagnostic')
        poll_rows.append(dict(case=name,stopped=stopped,hold_publications=len(holds),
            hard_marker_present=marker.exists(),diagnostic_present=diagnostic.exists(),retained_marker_bytes_unchanged=True))
    rehearsal_rows=[]
    helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('assert_can_arm','arm_record','before_arm','arm_emitted')]
    for kind in ('R-A','R-B'):
        folder=root/('rehearsal_'+kind);folder.mkdir();window=folder/'window';window.mkdir();holds=[]
        save(window/'supervisor_live.json',dict(ready=True,checked_physics_ns=999_000_000))
        ns=dict(OUT=folder,folder=lambda:window,json=json,time=time,
            os=types.SimpleNamespace(environ={'CARE_REHEARSAL_KIND':kind},fsync=os.fsync),_ready=True,
            _monitor=types.SimpleNamespace(poll=lambda:None),_hold=types.SimpleNamespace(publish=holds.append),Bool=lambda **v:v,
            rospy=types.SimpleNamespace(Time=types.SimpleNamespace(now=lambda:types.SimpleNamespace(to_nsec=lambda:1_000_000_000))))
        exec(compile(ast.Module(body=helpers,type_ignores=[]),str(source),'exec'),ns)
        emitted=0;error=None
        try:ns['before_arm']();emitted+=1;ns['arm_emitted']()
        except RuntimeError as e:error=str(e)
        events=[json.loads(l) for l in (window/'arm_events.jsonl').read_text().splitlines()]
        wanted=0 if kind=='R-A' else 1
        if emitted!=wanted or sum(r['event']=='arm_emitted' for r in events)!=wanted:raise RuntimeError('Rehearsal final-arm hook failed '+kind)
        if (window/'diagnostic_abort.json').exists()!=(kind=='R-A'):raise RuntimeError('Rehearsal diagnostic isolation failed')
        rehearsal_rows.append(dict(kind=kind,emitted=emitted,error=error,events=events))
    result=dict(passed=True,rows=rows,poll_cases=poll_rows,rehearsal_hook_cases=rehearsal_rows,production_guard_source_sha256=sha(source),
        live_stop_files_touched=False,task_starts=0,scope='Exact production final-arm guard function, isolated filesystem/clock fixtures; all fixture markers retained')
    save(OUT/'checks/final_arm_guard.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':run()
