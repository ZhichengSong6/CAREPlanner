"""Out-of-process read-only one-second diagnostic sampling; no ROS endpoints."""
import argparse,os,struct,time
from pathlib import Path
from round26_common import save

def sample(folder,child_pid):
    folder=Path(folder);previous={};last=None;hz=os.sysconf('SC_CLK_TCK');previous_wall=time.monotonic_ns()
    with(folder/'ladder_host_samples.jsonl').open('a')as stream:
        while not(folder/'ladder_child_ended.json').exists():
            now=time.monotonic_ns();seconds=(now-previous_wall)/1e9;processes=[];current={}
            for p in Path('/proc').glob('[0-9]*'):
                try:
                    stat=(p/'stat').read_text();fields=stat[stat.rfind(')')+2:].split();pid=int(p.name)
                    args=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
                    if folder.name not in args and not any(x in args for x in('gzserver','gzclient')):continue
                    ticks=int(fields[11])+int(fields[12]);current[pid]=ticks
                    processes.append(dict(pid=pid,ppid=int(fields[1]),state=fields[0],cmd=args[:600],
                        CPU_percent=None if pid not in previous or seconds<=0 else 100*(ticks-previous[pid])/hz/seconds))
                except(OSError,ValueError,IndexError):continue
            physics=folder/'physics.bin';record=dict(wall_ns=time.time_ns(),monotonic_ns=now,load=os.getloadavg(),processes=processes)
            try:
                n=physics.stat().st_size//236
                if n:
                    with physics.open('rb')as f:f.seek((n-1)*236);sim=struct.unpack('<q',f.read(8))[0]
                    record.update(physical_records=n,last_physics_ns=sim)
                    if last and n>last[0]and sim>=last[1]:
                        elapsed=(now-last[2])/1e9;record.update(RTF=(sim-last[1])/1e9/elapsed,
                            wall_ms_per_written_physics_step=1000*elapsed/(n-last[0]),
                            physics_step_timing_scope='Averagewall/record over1s sampling intervals, includes simulator/sensor scheduling; not internal single-step profiling')
                    last=(n,sim,now)
            except(OSError,ValueError,struct.error):pass
            import json
            stream.write(json.dumps(record)+'\n');stream.flush();previous=current;previous_wall=now;time.sleep(1.)

if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('ladder_observe',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('child_pid',type=int);a=p.parse_args();sample(a.folder,a.child_pid)
