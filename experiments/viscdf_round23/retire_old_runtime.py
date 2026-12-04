"""Authorized round23 retirement of superseded runtime copies, explicit allowlist.

Never traverses protected study directories or build/source worktrees. Unique
weights are retained by content hash before retiring a runtime tree. This is
irreversible retirement of old runtime logs, not lossless compression.
"""
import argparse
import gzip
import json
import os
import shutil
import time
from pathlib import Path
from common import ROOT, OUT, sha, save

NAMES=['c631oldlv4014e1','c630soldwlv3014e2','c630soldwlv3014e3',
       'c628hvwlv014e1','c628hvwlv014e2','c628hvwlv014e3',
       'c629ewlv2c014e1','c629ewlv2014e1','c629wlv2014e1','c629wlv2014e2','c629wlv2014e3',
       'c628hvwlv0014e1','c628ewlv014e1','c628ewlv014e2','c628ewlv014e3',
       'c628fvwlv014e1','c628fvwlv0014e1','c628fwlv0014e1','c628fvwlv014e2',
       'c628ewlv0014e1retry1']

def run(apply=False):
    folder=OUT/'disk';assert (folder/'largest_15_before_deletion.json').exists()
    receipt=folder/'old_runtime_retirement.json'
    if receipt.exists():raise RuntimeError('Immutable retirement already recorded')
    roots=[ROOT/'.runtime_tmp'/n for n in NAMES]
    weight_dir=folder/'retained_weights';weight_dir.mkdir(exist_ok=True)
    canonical={}
    for p in (ROOT/'src').rglob('*'):
        if p.is_file() and p.suffix in ('.pt','.pth','.ckpt'):canonical.setdefault(sha(p),str(p))
    inventory=[];weights=[]
    for root in roots:
        if not root.is_dir():raise RuntimeError('Unexpected missing retirement root '+str(root))
        assert root.parent==ROOT/'.runtime_tmp' and root.name in NAMES
        for current,dirs,files in os.walk(root,followlinks=False):
            for name in files:
                p=Path(current)/name
                if p.is_symlink():inventory.append(dict(path=str(p),symlink=os.readlink(p)));continue
                stat=p.stat();digest=sha(p)
                inventory.append(dict(path=str(p),bytes=stat.st_size,allocated=stat.st_blocks*512,
                                      inode=stat.st_ino,nlink=stat.st_nlink,sha256=digest))
                if p.suffix in ('.pt','.pth','.ckpt'):
                    dst=canonical.get(digest)
                    if dst is None:
                        target=weight_dir/(digest+p.suffix)
                        if apply and not target.exists():shutil.copy2(p,target)
                        dst=str(target);canonical[digest]=dst
                    weights.append(dict(source=str(p),sha256=digest,retained=dst))
    plan=dict(wall_ns=time.time_ns(),roots=[str(p) for p in roots],files=len(inventory),
        logical_bytes=sum(v.get('bytes',0) for v in inventory),weights=weights,
        scope='Superseded round17–21 runtime trees only; XG/XD, round22 six F0, B3, D1/D2 and source/build directories excluded',
        irreversible=True,applied=False)
    save(folder/'old_runtime_retirement_plan.json',plan)
    with gzip.open(folder/'old_runtime_retirement_files.jsonl.gz','wt') as f:
        for row in inventory:f.write(json.dumps(row)+'\n')
    if apply:
        for row in weights:
            if sha(row['retained'])!=row['sha256']:raise RuntimeError('Weight preservation verification failed')
        for p in roots:shutil.rmtree(p)
        plan.update(applied=True,completed_wall_ns=time.time_ns())
        save(receipt,plan)
    print(json.dumps({k:v for k,v in plan.items() if k!='weights'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args();run(a.apply)
