"""Independent2s heartbeat,120s whole scan, and registered fast-root growth."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from round23_common import ROOT,OUT,DISK,save

def configuration():
    file=DISK/'watch_roots.json'
    row=json.loads(file.read_text()) if file.exists() else dict(tag=None,roots=[])
    paths=[DISK,Path.home()/'.ros/log',Path.home()/'.gazebo',*[Path(p) for p in row['roots']]]
    result=[]
    for path in sorted(set(paths),key=lambda p:(len(p.parts),str(p))):
        if not any(path==parent or parent in path.parents for parent in result):result.append(path)
    import hashlib
    generation=hashlib.sha256(json.dumps([str(p) for p in result],separators=(',',':')).encode()).hexdigest()
    return dict(tag=row.get('tag'),roots=[str(p) for p in result],generation=generation)

def allocated(paths):
    existing=[str(p) for p in map(Path,paths) if p.exists()]
    totals={str(p):0 for p in paths}
    if existing:
        result=subprocess.run(['du','-sx','-B1','--null','--files0-from=-'],input=('\0'.join(existing)+'\0').encode(),capture_output=True)
        errors=[line for line in result.stderr.decode(errors='replace').splitlines() if 'No such file or directory' not in line]
        if result.returncode and errors:raise RuntimeError('\n'.join(errors))
        for row in result.stdout.split(b'\0'):
            if row:
                size,path=row.split(b'\t',1);totals[path.decode()]=int(size)
    return totals

def quick(config):
    start=time.monotonic_ns();wall=time.time_ns();values=allocated(config['roots'])
    return dict(config,root_bytes=values,total_bytes=sum(values.values()),began_wall_ns=wall,
        completed_wall_ns=time.time_ns(),completed_mono_ns=time.monotonic_ns(),duration_s=(time.monotonic_ns()-start)/1e9)

def whole(config):
    # Charge all watched-root growth during the whole scan, rather than taking
    # a newer fast baseline that could hide concurrent writes.
    reference=quick(config);start=time.monotonic_ns();wall=time.time_ns();values=allocated([str(ROOT)])
    return dict(config,project_bytes=values[str(ROOT)],quick_reference=reference,began_wall_ns=wall,
        completed_wall_ns=time.time_ns(),completed_mono_ns=time.monotonic_ns(),duration_s=(time.monotonic_ns()-start)/1e9)

def append(path,row):
    with path.open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())

def run():
    DISK.mkdir(parents=True,exist_ok=True)
    lock=(DISK/'process.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=json.loads((DISK/'live.json').read_text()) if (DISK/'live.json').exists() else json.loads((OUT/'disk/live.json').read_text())
    max_gap=previous['max_record_gap_s'];peak=previous['peak_upper_bytes'];n=previous['samples'];last_wall=previous['wall_ns']
    save(DISK/'process.json',dict(pid=os.getpid(),start_wall_ns=time.time_ns(),legacy_monitor_last_wall_ns=last_wall))
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=2);config=configuration()
    fast_future=pool.submit(quick,config);whole_future=pool.submit(whole,config)
    fast=full=None;fast_error=whole_error=None;healthy=0;full_sequence=0;quick_sequence=0
    try:
        while True:
            began=time.monotonic();wall=time.time_ns();mono=time.monotonic_ns();config=configuration()
            if fast_future.done():
                try:
                    fast=fast_future.result();fast_error=None;quick_sequence+=1;fast['sequence']=quick_sequence
                    append(DISK/'quick_scans.jsonl',fast);save(DISK/'quick_latest.json',fast)
                except Exception as error:fast_error=repr(error)
                fast_future=pool.submit(quick,config)
            if whole_future.done():
                try:
                    full=whole_future.result();whole_error=None;full_sequence+=1
                    full['sequence']=full_sequence;full['scan_id']=str(full['completed_wall_ns'])
                    append(DISK/'whole_scans.jsonl',full);save(DISK/'whole_latest.json',full)
                except Exception as error:whole_error=repr(error)
                whole_future=pool.submit(whole,config)
            gap=(wall-last_wall)/1e9;max_gap=max(max_gap,gap)
            full_age=(mono-full['completed_mono_ns'])/1e9 if full else None
            fast_age=(mono-fast['completed_mono_ns'])/1e9 if fast else None
            coherent=bool(full and fast and full['generation']==fast['generation']==config['generation'])
            growth=max(0,fast['total_bytes']-full['quick_reference']['total_bytes']) if coherent else None
            estimate=full['project_bytes']+growth if coherent else None
            accounting=coherent and not fast_error and not whole_error and 0<=full_age<=120 and 0<=fast_age<=4
            healthy=healthy+1 if gap<=4 and accounting else 0
            if estimate is not None:peak=max(peak,estimate)
            n+=1
            row=dict(schema=2,wall_ns=wall,monotonic_ns=mono,samples=n,record_gap_s=gap,max_record_gap_s=max_gap,
                consecutive_healthy=healthy,project_upper_bytes=estimate,peak_upper_bytes=peak,
                project_bytes=full['project_bytes'] if full else None,last_scan_age_s=full_age,whole_scan_age_s=full_age,
                whole_scan_id=full['scan_id'] if full else None,whole_scan_duration_s=full['duration_s'] if full else None,
                quick_age_s=fast_age,quick_growth_bytes=growth,quick_total_bytes=fast['total_bytes'] if fast else None,
                roots_generation=config['generation'],watch_tag=config['tag'],roots=config['roots'],
                scan_error=dict(quick=fast_error,whole=whole_error) if fast_error or whole_error else None,
                pause_starts=not accounting or healthy<2 or estimate is None or estimate>92_000_000_000)
            append(DISK/'every_2s.jsonl',row);save(DISK/'live.json',row);last_wall=wall
            if n%30==0:print(json.dumps(row),flush=True)
            if (DISK/'stop_watch').exists():break
            time.sleep(max(0,2-(time.monotonic()-began)))
    finally:pool.shutdown(wait=True)

if __name__=='__main__':run()
