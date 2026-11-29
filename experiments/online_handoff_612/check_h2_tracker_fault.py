"""Invoke the exact H6 tracker object on measured states on a private ROS master, without a plant."""
import argparse
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from xmlrpc.client import ServerProxy

from brake_start_trials import MODEL,STUDY,read
from calibrate_tracking_envelope import save_json,sha
from run_disposition_component import descendant


def build(work,root,native,out,phase):
    rt=root/"outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    recipe=rt/"build/egocentric_arm_planner/CMakeFiles/trajectory_execution_manager_node.dir"
    outdated=str(rt).replace("r1_unknown_task_lookahead_","r1_unknown_task_continuation_")
    var=dict(row.split(" = ",1) for row in (recipe/"flags.make").read_text().splitlines() if " = " in row)
    flags=[a for key in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS") for a in shlex.split(var[key].replace(outdated,str(rt)))]
    frozen=out/("terminal_fixture_headers" if phase else "hard_cap_fixture_headers")
    for name,expected in read(native/"build.json")["sources"].items():
        if not name.endswith(".hpp"):
            continue
        target=frozen/name;target.parent.mkdir(exist_ok=True,parents=True)
        if sha(work/name)==expected:
            target.write_bytes((work/name).read_bytes())
        else:
            data=subprocess.check_output(["git","show","65337ed:"+name],cwd=work)
            target.write_bytes(data)
        if sha(target)!=expected:raise ValueError("Unmatched compiled production header: "+name)
    packages=("egocentric_arm_planner","care_confidence_map")
    includes=["-I"+str(tree/"src"/p/"include") for tree in (frozen,work) for p in packages]
    source=Path(__file__).resolve().with_name("test_h2_tracker_fault.cpp")
    stem="h2_tracker_fixture_terminal" if phase else "h2_tracker_fixture"
    obj=out/(stem+".o");exe=out/stem
    extra=["-DH2_TERMINAL_MONITOR_FIXTURE"] if phase else []
    subprocess.run(["/usr/bin/c++",*includes,*flags,*extra,"-O1","-fno-access-control","-c",source,"-o",obj],check=True)
    link=shlex.split((recipe/"link.txt").read_text().replace(outdated,str(rt)))
    i=next(i for i,s in enumerate(link) if s.endswith(".cpp.o"))
    link[i:i+1]=[str(obj),str(native/"trajectory_execution_manager.o")]
    link[link.index("-o")+1]=str(exe)
    subprocess.run([*link,"-lcrypto"],cwd=recipe.parents[1],check=True)
    return exe


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--compile-only",action="store_true")
    p.add_argument("--skip-build",action="store_true")
    p.add_argument("--phase-model",type=Path)
    a=p.parse_args();root=a.workspace.resolve();work=Path(__file__).resolve().parents[2]
    base=root/STUDY;out=base/"612_round8/h2/native";out.mkdir(exist_ok=True,parents=True)
    native=root/".runtime_tmp"/("c618_issued_phase_native" if a.phase_model else "c618_h6_safety_native")
    stem="h2_tracker_fixture_terminal" if a.phase_model else "h2_tracker_fixture"
    binary=out/stem if a.skip_build else build(work,root,native,out,a.phase_model)
    if a.compile_only:sys.exit(0)
    with socket.socket() as s:
        s.bind(("127.0.0.1",0));port=s.getsockname()[1]
    uri="http://127.0.0.1:"+str(port)
    with tempfile.TemporaryDirectory(prefix="care_h2_cap_") as private:
        env=dict(os.environ,ROS_MASTER_URI=uri,ROS_IP="127.0.0.1",ROS_HOME=private,ROS_LOG_DIR=private)
        with (out/"tracker_fault_master.log").open("w") as log:
            master=subprocess.Popen(["roscore","-p",str(port)],env=env,start_new_session=True,stdout=log,stderr=log)
            try:
                for _ in range(100):
                    try:
                        code,_,pid=ServerProxy(uri).getPid("/h2_speed_callback_preflight")
                        if code==1 and descendant(pid,master.pid):
                            break
                    except OSError:
                        pass
                    time.sleep(.1)
                else:
                    raise RuntimeError("The private ROS fixture master did not start")
                args=[binary,work/MODEL,base/"612_round7/g1/v3_age50_brake_start.json"]
                if a.phase_model:args.append(a.phase_model)
                data=subprocess.run(args,
                                    capture_output=True,text=True,timeout=10,check=True,env=env)
            finally:
                os.killpg(master.pid,signal.SIGINT)
                master.wait(timeout=10)
    if "physical_callback_checks 6 3 12345678" not in data.stdout:
        raise ValueError("Missing real production callback evidence")
    if a.phase_model and ("terminal_hold_missing_map_retired 87654321" not in data.stdout or
            "issued_phase_handoff 1 2 8 16 31" not in data.stdout):
        raise ValueError("Missing native issued-phase history or terminal-hold brake takeover")
    snapshots=[]
    if a.phase_model:
        sys.path.insert(0,str(work/"src/egocentric_arm_planner/scripts"))
        from phase_envelope import issued_phase_at
        for line,encoded in re.findall(r"^phase_snapshot (.+?)\n(.*?)^phase_snapshot_end$",data.stdout,re.M|re.S):
            t,mask,stamp,owner=map(int,line.split())
            actual=issued_phase_at(encoded,sha(a.phase_model),t,t)
            if actual[:3]!=(mask,stamp,owner):raise ValueError("Different native and Python issued-phase attestation")
            snapshots.append(dict(source_ns=t,native_mask=mask,python_mask=actual[0],last_actual_issue_ns=stamp,issued_owner_ns=owner))
        if len(snapshots)!=7:raise ValueError('Missing native cold-start, hold/handoff, start, decel, brake, or unknown trace')
    save_json(out/("tracker_terminal_hold.json" if a.phase_model else "tracker_fault.json"),dict(callback_tests=6,observed_over_cap_samples=3,
        retired_execution=12345678,terminal_owned_brake=87654321 if a.phase_model else None,
        issued_handoff_phases=["hold","start","decel","brake","unknown"] if a.phase_model else [],
        closed_issued_reference_snapshots=snapshots,
        production_object_sha256=sha(native/"trajectory_execution_manager.o"),
        log=data.stdout+data.stderr,scope="Supplied JointState messages to the compiled production callback; no physical overspeed was induced"))
