"""Resident accounting with an independent heartbeat; never authorizes experiments.

du runs in a worker so a long scan cannot block the two-second durable record.
Between scans the last upper bound is charged every positive filesystem growth.
Startup gates must independently check freshness, recovery and scan freshness.
"""
import concurrent.futures
import fcntl
import json
import os
import shutil
import subprocess
import time
from common import ROOT, OUT, save

def scan():
    began=time.monotonic_ns(); free=shutil.disk_usage(ROOT).free
    p=subprocess.run(['du','-sx','-B1',str(ROOT)],capture_output=True,text=True)
    errors=[s for s in p.stderr.splitlines() if 'No such file or directory' not in s]
    if p.returncode and errors: raise RuntimeError('\n'.join(errors))
    return dict(project_bytes=int(p.stdout.split()[0]),began_mono_ns=began,
                completed_mono_ns=time.monotonic_ns(),free_at_begin=free,
                free_at_end=shutil.disk_usage(ROOT).free)

def run():
    folder=OUT/'disk';folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'process.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    last=None;peak=0;max_gap=0;healthy=0;n=0;upper=None;last_scan=None;err=None
    if (folder/'live.json').exists():
        last=json.loads((folder/'live.json').read_text())
        peak=last['peak_upper_bytes'];max_gap=last['max_record_gap_s'];n=last['samples']
        upper=last['project_upper_bytes']
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future=pool.submit(scan);previous_free=shutil.disk_usage(ROOT).free
    # A round starts conservatively with no valid accounting sample.
    save(folder/'current_process.json',dict(pid=os.getpid(),start_wall_ns=time.time_ns()))
    while True:
        began=time.monotonic(); now=time.time_ns();free=shutil.disk_usage(ROOT).free
        if future.done():
            try:
                measured=future.result();last_scan=measured
                upper=measured['project_bytes']+max(0,measured['free_at_begin']-free)
                err=None
            except Exception as e: err=repr(e)
            future=pool.submit(scan)
        elif upper is not None:
            upper+=max(0,previous_free-free)
        previous_free=free
        gap=(now-last['wall_ns'])/1e9 if last else 0.
        max_gap=max(max_gap,gap)
        healthy=healthy+1 if gap<=4 and err is None and last_scan else 0
        scan_age=(time.monotonic_ns()-last_scan['completed_mono_ns'])/1e9 if last_scan else None
        if upper is not None: peak=max(peak,upper)
        n+=1
        row=dict(wall_ns=now,monotonic_ns=time.monotonic_ns(),samples=n,
                 record_gap_s=gap,max_record_gap_s=max_gap,consecutive_healthy=healthy,
                 project_upper_bytes=upper,peak_upper_bytes=peak,
                 project_bytes=last_scan['project_bytes'] if last_scan else None,
                 last_scan_age_s=scan_age,scan_error=err,filesystem_free_bytes=free,
                 pause_starts=(upper is None or upper>92_000_000_000 or healthy<2 or
                               scan_age is None or scan_age>4 or err is not None))
        with (folder/'every_2s.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        save(folder/'live.json',row)
        if n==1 or n%30==0: print(json.dumps(row),flush=True)
        last=row
        if (folder/'stop_watch').exists(): break
        time.sleep(max(0,2-(time.monotonic()-began)))
    pool.shutdown(wait=True)

if __name__=='__main__':run()
