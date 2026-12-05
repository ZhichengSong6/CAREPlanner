"""Isolated TB1 candidate; never overwrites frozen F0L artifacts."""
import os
from pathlib import Path
import shlex
import subprocess
from round23_common import WORKTREE,TMP,OUT,sha,save

def limiter_source():
    source=WORKTREE/'src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py'
    text=source.read_text()
    before='        self._output_latch = SharedStopLatch()\n'
    after=before+'''        self._brake_channel = None
        if self._output_latch.enabled:
            from tb1_brake_channel import BrakeChannel
            self._brake_channel = BrakeChannel(os.environ['CARE_STOP_LATCH_FILE'])
'''
    if text.count(before)!=1:raise RuntimeError('Limiter enrollment anchor changed')
    text=text.replace(before,after)
    before='            audit_begin = command_audit.begin()\n            self.pub.publish(msg)\n'
    after='''            if self._brake_channel is not None:
                self._brake_channel.publish(stop, now.to_nsec(), msg.data)
'''+before
    if text.count(before)!=1:raise RuntimeError('Limiter publication anchor changed')
    text=text.replace(before,after)
    return text,source

def build():
    source=WORKTREE/'experiments/viscdf_round23/tb1_stock_output_gate.cpp'
    destination=TMP/'tb1_build';destination.mkdir(parents=True,exist_ok=True)
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','gazebo'],text=True))
    libs=shlex.split(subprocess.check_output(['pkg-config','--libs','gazebo'],text=True))
    binary=destination/'libtb1_stock_output_gate.so'
    command=['c++','-std=c++14','-O3','-shared','-fPIC','-I/opt/ros/noetic/include',
        '-I/usr/include/eigen3','-I'+str(WORKTREE/'src/care_velocity_controller/include'),
        *flags,str(source),'-o',str(binary)+'.new','-L/opt/ros/noetic/lib','-lroscpp','-lrostime','-lrosconsole',*libs,'-ldl','-pthread']
    subprocess.run(command,check=True);os.replace(str(binary)+'.new',binary)
    text,base=limiter_source();limiter=destination/'joint_velocity_rate_limiter_node.py';limiter.write_text(text)
    save(OUT/'TB1/actuation_candidate_build.json',dict(qualified=False,controller_plugin_replaced=False,
        stock_gate=str(binary),stock_gate_sha256=sha(binary),limiter=str(limiter),limiter_sha256=sha(limiter),
        command=command,base_limiter_sha256=sha(base),
        files={str(p):sha(p) for p in [source,source.with_name('tb1_brake_channel.hpp'),source.with_name('tb1_brake_channel.py'),source.with_name('tb1_stock_enrollment.hpp')]},
        scope='Unqualified candidate. Stock output forwards trusted100Hz limiter brake profile. Private bench may enroll a fresh latch only after preceding latch and50ms measured rest; previous files never reset.'))
    return binary,limiter

if __name__=='__main__':print(build())
