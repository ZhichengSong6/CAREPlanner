"""Build the separately fingerprinted stock output safety layer, not a plugin."""
import shlex
import subprocess
import os
from common import WORKTREE, TMP, OUT, sha, save

def build():
    source=WORKTREE/'experiments/viscdf_round23/stock_output_gate.cpp';TMP.mkdir(parents=True,exist_ok=True)
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','gazebo'],text=True))
    libs=shlex.split(subprocess.check_output(['pkg-config','--libs','gazebo'],text=True))
    dest=TMP/'libstock_output_gate.so'
    if dest.exists():
        archive=TMP/'build_archive';archive.mkdir(exist_ok=True)
        copy=archive/(sha(dest)+'.so')
        if not copy.exists():os.link(dest,copy)
    args=['c++','-std=c++14','-O3','-shared','-fPIC','-I/opt/ros/noetic/include',
        '-I/usr/include/eigen3','-I'+str(WORKTREE/'src/care_velocity_controller/include'),
        *flags,str(source),'-o',str(dest)+'.new','-L/opt/ros/noetic/lib','-lroscpp','-lrostime','-lrosconsole',*libs,'-ldl','-pthread']
    subprocess.run(args,check=True);__import__('os').replace(str(dest)+'.new',dest)
    save(OUT/'build/stock_output_gate.json',dict(file=str(dest),sha256=sha(dest),source_sha256=sha(source),
        command=args,controller_plugin_replaced=False,watchdog=False,
        headers_sha256={str(p):sha(p) for p in [
            WORKTREE/'src/care_velocity_controller/include/care_velocity_controller/command_audit.hpp',
            WORKTREE/'src/care_velocity_controller/include/care_velocity_controller/shared_stop_latch.hpp',
            __import__('pathlib').Path('/opt/ros/noetic/include/forward_command_controller/forward_joint_group_command_controller.h'),
            __import__('pathlib').Path('/opt/ros/noetic/include/gazebo_ros_control/default_robot_hw_sim.h')]},
        scope='ELF interposition of unchanged stock callback/update and DefaultRobotHWSim write. ABI and live preemption still require qualification.',qualified=False))
    print(dest,sha(dest))

if __name__=='__main__':build()
