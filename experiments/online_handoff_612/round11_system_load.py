"""Sample the CPU, runqueue and GPU load of the current private ROS/Gazebo window."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import psutil


def owned(p,port,tag):
    try:
        environment=p.environ()
        uri=environment.get("ROS_MASTER_URI","").rstrip("/")
        identifies=any(tag in environment.get(k,"") for k in ("ROS_HOME","ROS_LOG_DIR","CARE_DEPLOYMENT","OUT","PWD","PATH"))
        return identifies and uri.endswith(":"+str(port))
    except (psutil.AccessDenied,psutil.NoSuchProcess):return False


def evidence(p):
    with p.oneshot():
        arg=p.cmdline();name=p.name()
        python=next((Path(v).name for v in arg[1:] if v.endswith(".py")),None)
        t=p.cpu_times();c=p.num_ctx_switches()
        row=dict(pid=p.pid,name=name,role=python or name,user_system_s=t.user+t.system,
                 voluntary=c.voluntary,involuntary=c.involuntary,rss_bytes=p.memory_info().rss,
                 threads=p.num_threads(),cpu=p.cpu_num())
    if name.startswith("gzserver"):
        threads=[]
        for thread in p.threads():
            base=Path("/proc")/str(p.pid)/"task"/str(thread.id)
            try:
                stat=(base/"schedstat").read_text().split()
                threads.append(dict(id=thread.id,name=(base/"comm").read_text().strip(),cpu_s=thread.user_time+thread.system_time,
                                    runqueue_s=int(stat[1])*1e-9,wait_channel=(base/"wchan").read_text().strip()))
            except (OSError,IndexError):pass
        row["thread_load"]=threads
    return row


def record(folder,port):
    folder.mkdir(parents=True,exist_ok=True);start=time.monotonic();pids=set();seen=False
    until=time.monotonic()+12
    while not (folder/"renderer_trial.json").exists() and time.monotonic()<until:time.sleep(.1)
    trial=json.loads((folder/"renderer_trial.json").read_text())["argv"]
    tag=trial[trial.index("--tag")+1];root=Path(trial[trial.index("--workspace")+1])
    completed=root/".runtime_tmp"/tag/"supervisor.cleanup.json"
    with (folder/"host_load.jsonl").open("x",buffering=1) as stream:
        while time.monotonic()-start<550:
            if completed.is_file() or (folder/"task_clock.json").is_file():break
            rows=[]
            for p in psutil.process_iter(["pid","name"]):
                try:
                    if p.pid in pids or owned(p,port,tag):
                        rows.append(evidence(p));pids.add(p.pid)
                except (OSError,psutil.Error):pass
            seen=seen or len(rows)>0
            if seen and not rows:break
            result=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,utilization.memory,memory.used,clocks.current.graphics",
                "--format=csv,noheader,nounits"],text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=3)
            stream.write(json.dumps(dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),nodes=rows,
                gpu=result.stdout.strip(),host_cpu=psutil.cpu_times()._asdict()))+"\n")
            time.sleep(2.)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("--port",type=int,default=12900)
    args=p.parse_args();record(args.folder,args.port)
