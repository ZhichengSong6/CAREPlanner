"""Passive 1 Hz per-thread/GPU telemetry for the explicitly registered 30 sim-s diagnostics."""
import json,os,time,subprocess
from pathlib import Path


def main():
    if os.getenv('CARE_DIAGNOSTIC_HOST_PROBE')!='true':return
    import rospy,psutil
    from rosgraph_msgs.msg import Clock
    rospy.init_node('round15_host_probe',disable_signals=True);clock=[0]
    sub=rospy.Subscriber('/clock',Clock,lambda m:clock.__setitem__(0,m.clock.to_nsec()),queue_size=1)
    folder=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']);folder.mkdir(parents=True,exist_ok=True)
    previous={};last=time.monotonic_ns();master=os.environ['ROS_MASTER_URI'];owners={}
    with (folder/'host_threads.jsonl').open('x',buffering=1) as f:
        while not rospy.is_shutdown():
            begin=time.monotonic();now=time.monotonic_ns();elapsed=(now-last)/1e9;last=now
            for process in psutil.process_iter(['pid','name']):
                try:
                    if process.pid not in owners and process.name() in ('gzserver','confidence_map_node') and process.environ().get('ROS_MASTER_URI')==master:owners[process.pid]=process.name()
                except (psutil.NoSuchProcess,psutil.AccessDenied):continue
            items=[]
            for pid,name in owners.items():
                tasks=Path('/proc')/str(pid)/'task'
                if not tasks.exists():continue
                for task in tasks.iterdir():
                    try:
                        fields=(task/'stat').read_text().split(') ',1)[1].split();run=(int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK')
                        sched=[int(x) for x in (task/'schedstat').read_text().split()];key=(pid,int(task.name));prev=previous.get(key);previous[key]=(run,sched[1]);wait=(sched[1]-prev[1])/1e9 if prev else None
                        items.append(dict(pid=pid,role=name,tid=int(task.name),name=(task/'comm').read_text().strip(),state=fields[0],wchan=(task/'wchan').read_text().strip(),
                            cpu_percent=100*(run-prev[0])/elapsed if prev and elapsed else None,run_queue_wait_s=wait,
                            estimated_offcpu_s=max(0.,elapsed-(run-prev[0])-wait) if prev else None))
                    except (OSError,ValueError):continue
            gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
            f.write(json.dumps(dict(ros_ns=clock[0],wall_ns=time.time_ns(),monotonic_ns=now,interval_s=elapsed,threads=items,gpu=gpu.stdout.strip(),gpu_status=gpu.returncode))+'\n')
            time.sleep(max(.001,1-(time.monotonic()-begin)))


if __name__=='__main__':main()
