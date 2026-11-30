"""Build an isolated Gazebo actuator library and matching CARE tracker for J5."""
import argparse
import hashlib
import json
import shlex
from pathlib import Path
import shutil
import subprocess

W = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(root, prefix):
    runtime = root / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    old = str(runtime).replace("r1_unknown_task_lookahead_", "r1_unknown_task_continuation_")
    include = ["-I"+str(W/"src"/pkg/"include") for pkg in
               ("care_velocity_controller", "care_confidence_map", "egocentric_arm_planner")]
    libdir=prefix/"lib"; libdir.mkdir(parents=True,exist_ok=True)
    artifacts={}
    for pkg,target,units,source_root,dest in [
            ("care_velocity_controller","care_velocity_controller",["expiring_velocity_controller"],root,libdir/"libcare_velocity_controller.so"),
            ("egocentric_arm_planner","trajectory_execution_manager_node",["trajectory_execution_manager_node","trajectory_execution_manager"],runtime,libdir/"trajectory_execution_manager_node")]:
        b=source_root/"build"/pkg
        recipe=b/"CMakeFiles"/(target+".dir")
        data=dict(line.replace(old,str(runtime)).split(" = ",1) for line in (recipe/"flags.make").read_text().splitlines() if " = " in line)
        flags=[arg for key in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS") for arg in shlex.split(data[key])]
        objs=[]
        for unit in units:
            obj=prefix/(unit+".o")
            subprocess.run(["/usr/bin/c++",*include,*flags,"-O2","-c",str(W/"src"/pkg/"src"/(unit+".cpp")),"-o",str(obj)],cwd=b,check=True)
            objs.append(str(obj))
        link=shlex.split((recipe/"link.txt").read_text().replace(old,str(runtime)))
        pos=next(i for i,word in enumerate(link) if word.endswith(".cpp.o"))
        link=[word for word in link if not word.endswith(".cpp.o")];link[pos:pos]=objs
        link[link.index("-o")+1]=str(dest)
        subprocess.run([*link,"-lcrypto"],cwd=b,check=True);artifacts[dest.name]=sha(dest)
    package=prefix/"share/care_velocity_controller";package.mkdir(parents=True,exist_ok=True)
    for name in ("package.xml","controller_plugins.xml"):
        shutil.copy2(W/"src/care_velocity_controller"/name,package/name)
    (prefix/".catkin").write_text("")
    sources=list((W/"src/care_velocity_controller/include/care_velocity_controller").glob("sim_*.hpp"))
    sources += [W/path for path in ("src/care_velocity_controller/include/care_velocity_controller/expiring_velocity_core.hpp",
              "src/care_velocity_controller/src/expiring_velocity_controller.cpp","src/egocentric_arm_planner/src/trajectory_execution_manager.cpp",
              "src/egocentric_arm_planner/include/egocentric_arm_planner/trajectory_execution_manager.hpp",
              "src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py","src/egocentric_arm_planner/scripts/sim_brake_owner.py")]
    (prefix/"build.json").write_text(json.dumps(dict(artifacts=artifacts,sources={str(p.relative_to(W)):sha(p) for p in sources}),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();build(a.workspace.resolve(),a.output.resolve())
