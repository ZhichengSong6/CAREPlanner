"""Two-second project accounting. No experiment, deletion, or control authority."""
import argparse
import json
import os
import shutil
import subprocess
import time
from common import ROOT, OUT, save


def measure():
    result=subprocess.run(['du','-sx','-B1',str(ROOT)],text=True,capture_output=True)
    if result.returncode and any('No such file or directory' not in s for s in result.stderr.splitlines()):
        raise RuntimeError(result.stderr)
    return int(result.stdout.split()[0])


def run():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    folder=OUT/'disk';folder.mkdir(exist_ok=True);peak=0;n=0;first=True
    if (folder/'peak.json').exists():
        previous=json.loads((folder/'peak.json').read_text());peak=previous['peak_upper_bytes'];n=previous['samples']
        with (folder/'restarts.jsonl').open('a') as f:
            f.write(json.dumps(dict(restart_wall_ns=time.time_ns(),previous_sample_wall_ns=previous['last']['wall_ns'],
                reason='Monitor process restarted; preserve full historical peak and disclose sampling gap'))+'\n')
    while True:
        began=time.monotonic();before=time.time_ns();free_before=shutil.disk_usage(ROOT).free
        used=measure();duration=time.monotonic()-began
        # du is not atomic. Charge all positive filesystem growth across the
        # scan to the result, retain measured and conservative upper separately.
        free_after=shutil.disk_usage(ROOT).free;upper=used+max(0,free_before-free_after)
        row=dict(wall_ns=time.time_ns(),scan_started_wall_ns=before,scan_seconds=duration,
                 project_bytes=used,project_upper_bytes=upper,filesystem_free_bytes=free_after,
                 budget_exceeded=upper>100_000_000_000,pause_starts=upper>92_000_000_000)
        peak=max(peak,upper);n+=1
        with (folder/'every_2s.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        save(folder/'live.json',row);save(folder/'peak.json',dict(samples=n,peak_upper_bytes=peak,last=row))
        if first:
            if not (folder/'start.json').exists():save(folder/'start.json',dict(pid=os.getpid(),**row))
            save(folder/'current_process.json',dict(pid=os.getpid(),**row));print(row,flush=True);first=False
        if a.once or (folder/'stop_watch').exists():break
        time.sleep(max(0,2-(time.monotonic()-began)))


if __name__=='__main__':run()
