import subprocess
import os
from common import WORKTREE, TMP, OUT, sha, save

def build():
    source=WORKTREE/'experiments/viscdf_round23/stock_virtual_probe.cpp';dest=TMP/'stock_virtual_probe'
    args=['c++','-std=c++14','-O3','-I/opt/ros/noetic/include','-I/usr/include/class_loader',
        '-I/usr/include/eigen3','-I'+str(WORKTREE/'src/care_velocity_controller/include'),
        str(source),'-o',str(dest)+'.new','-L/opt/ros/noetic/lib','-Wl,-rpath,/opt/ros/noetic/lib',
        '-lclass_loader','-lroscpp','-lrostime','-lrosconsole','-lconsole_bridge','-lboost_thread','-ldl','-pthread']
    subprocess.run(args,check=True);os.replace(str(dest)+'.new',dest)
    save(OUT/'build/stock_virtual_probe.json',dict(file=str(dest),sha256=sha(dest),source_sha256=sha(source),command=args))
    print(dest)

if __name__=='__main__':build()
