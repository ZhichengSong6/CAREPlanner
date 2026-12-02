"""Bound experiment storage for the whole project, without making cold archives."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path

LIMIT=100_000_000_000
WARNING=90_000_000_000

def project_bytes(root):
    scan=subprocess.run(['du','-sx','-B1',str(root)],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    # Atomic observation files may disappear between du's readdir/stat calls.
    # Keep the completed size rather than killing the storage watcher.
    errors=scan.stderr.splitlines()
    benign=all('No such file or directory' in line for line in errors)
    if scan.returncode and (not benign or not scan.stdout.strip()):
        raise RuntimeError('Project size scan failed: '+scan.stderr[:500])
    return int(scan.stdout.split()[0])

def check_room(used,reserve=0,limit=LIMIT):
    if used+reserve>limit:
        raise RuntimeError('Project storage budget exceeded: used=%d reserve=%d limit=%d bytes; finish/clean existing work before starting more.'%(used,reserve,limit))

def record(root,reserve=0,label='check'):
    root=Path(root).resolve();used=project_bytes(root)
    item=dict(wall_ns=time.time_ns(),label=label,project_bytes=used,limit_bytes=LIMIT,
              reserve_bytes=reserve,filesystem_free_bytes=shutil.disk_usage(root).free,
              warning=used>=WARNING,allowed=used+reserve<=LIMIT)
    folder=root/'outputs/storage_budget_20261202';folder.mkdir(parents=True,exist_ok=True)
    (folder/'latest.json').write_text(json.dumps(item,indent=2)+'\n')
    with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
    check_room(used,reserve)
    return item

def watch(root,parent,seconds):
    root=Path(root).resolve();folder=root/'outputs/storage_budget_20261202';folder.mkdir(parents=True,exist_ok=True)
    baseline=record(root,label='watch_start');last_full=time.monotonic()
    while True:
        try:os.kill(parent,0)
        except ProcessLookupError:return
        stop=folder/'stop_watch'
        if stop.exists():return
        if time.monotonic()-last_full>=seconds:
            try:baseline=record(root,label='periodic_full_scan')
            except Exception as error:
                with (folder/'watch_errors.jsonl').open('a') as f:
                    f.write(json.dumps(dict(wall_ns=time.time_ns(),error=str(error)))+'\n')
                if (folder/'latest.json').exists():baseline=json.loads((folder/'latest.json').read_text())
            last_full=time.monotonic()
        free=shutil.disk_usage(root).free
        # Between full scans, all filesystem growth is conservatively charged
        # to this project. This observer never sends robot/control commands.
        upper=baseline['project_bytes']+max(0,baseline['filesystem_free_bytes']-free)
        (folder/'live.json').write_text(json.dumps(dict(wall_ns=time.time_ns(),project_upper_bytes=upper,
            filesystem_free_bytes=free,budget_exceeded=upper>LIMIT))+'\n')
        time.sleep(2)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--watch-parent',type=int);p.add_argument('--period',type=int,default=180);p.add_argument('--reserve-gb',type=float,default=0);a=p.parse_args()
    if a.watch_parent:watch(a.root,a.watch_parent,a.period)
    else:print(json.dumps(record(a.root,round(a.reserve_gb*1e9))))
