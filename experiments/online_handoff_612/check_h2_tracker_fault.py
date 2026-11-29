"""Invoke the exact H6 tracker object on measured states on a private ROS master, without a plant."""
import argparse
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from xmlrpc.client import ServerProxy

from brake_start_trials import MODEL,STUDY
from calibrate_tracking_envelope import save_json,sha
from run_disposition_component import descendant


def build(work,root,native,out):
    rt=root/"outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    recipe=rt/"build/egocentric_arm_planner/CMakeFiles/trajectory_execution_manager_node.dir"
    outdated=str(rt).replace("r1_unknown_task_lookahead_","r1_unknown_task_continuation_")
    var=dict(row.split(" = ",1) for row in (recipe/"flags.make").read_text().splitlines() if " = " in row)
    flags=[a for key in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS") for a in shlex.split(var[key].replace(outdated,str(rt)))]
    includes=["-I"+str(work/"src"/p/"include") for p in ("egocentric_arm_planner","care_confidence_map")]
    source=Path(__file__).resolve().with_name("test_h2_tracker_fault.cpp")
    obj=out/"h2_tracker_fixture.o";exe=out/"h2_tracker_fixture"
    subprocess.run(["/usr/bin/c++",*includes,*flags,"-O1","-fno-access-control","-c",source,"-o",obj],check=True)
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
    a=p.parse_args();root=a.workspace.resolve();work=Path(__file__).resolve().parents[2]
    base=root/STUDY;out=base/"612_round8/h2/native";out.mkdir(exist_ok=True,parents=True)
    binary=out/"h2_tracker_fixture" if a.skip_build else build(work,root,root/".runtime_tmp/c618_h6_safety_native",out)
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
                data=subprocess.run([binary,work/MODEL,base/"612_round7/g1/v3_age50_brake_start.json"],
                                    capture_output=True,text=True,timeout=10,check=True,env=env)
            finally:
                os.killpg(master.pid,signal.SIGINT)
                master.wait(timeout=10)
    if "physical_callback_checks 6 3 12345678" not in data.stdout:
        raise ValueError("Missing real production callback evidence")
    save_json(out/"tracker_fault.json",dict(callback_tests=6,observed_over_cap_samples=3,
        retired_execution=12345678,production_object_sha256=sha(root/".runtime_tmp/c618_h6_safety_native/trajectory_execution_manager.o"),
        log=data.stdout+data.stderr,scope="Supplied JointState messages to the compiled production callback; no physical overspeed was induced"))
