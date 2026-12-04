"""Retire explicitly authorized archived 612 raw files, retaining provenance and D1."""
import argparse
import json
from pathlib import Path
import time
from common import ROOT, STUDY, OUT, sha, save
from disk_watch import measure

TAGS21=['c631oldxrprime014e'+str(i) for i in (1,2,3)]+['c631oldlv4014e1']
TAGS20=['c630soldxr014e'+str(i) for i in (1,2,3)]+['c630soldwlv3014e1']
RAW={'.zip','.bag','.bin','.dblocks'}


def run(execute=False):
    protected=[STUDY/'612_round21/views/library.npz',STUDY/'612_round21/views/library.json',
               STUDY/'612_round21/observers/inputs.json',STUDY/'612_round21/online_stop.json']
    before={str(p):sha(p) for p in protected};files=set()
    # Round21 binary original sets include excluded smoke captures. Keep all
    # numerical summaries, event JSONL, joins and archive inventories.
    for folder in [STUDY/'612_round21/retained',STUDY/'612_round21/snapshots']:
        for p in folder.rglob('*'):
            if p.is_file() and not p.is_symlink() and p.suffix in RAW:files.add(p)
    for tag in TAGS20:
        for folder in [STUDY/'612_round20/retained'/tag,STUDY/'612_round20/snapshots'/tag]:
            for p in folder.rglob('*'):
                if p.is_file() and not p.is_symlink() and p.suffix in RAW:files.add(p)
    for tag in TAGS21+TAGS20:
        folder=ROOT/'.runtime_tmp'/tag
        for p in folder.rglob('*'):
            if p.is_file() and not p.is_symlink() and p.suffix in RAW:files.add(p)
    rows=[]
    for p in sorted(files):
        rows.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,
                         allocated_bytes=p.stat().st_blocks*512,sha256=sha(p)))
    plan=dict(wall_ns=time.time_ns(),authorization='Round22 user plan section7: archived 612 window originals may be deleted; D1 must remain',
              retained_protected=before,files=rows,total_logical_bytes=sum(x['bytes'] for x in rows),
              project_bytes_before=measure(),executed=False)
    stamp=str(plan['wall_ns'])
    save(OUT/'disk'/('deletion_plan_'+stamp+'.json'),plan)
    if not (OUT/'disk/deletion_plan.json').exists():save(OUT/'disk/deletion_plan.json',plan)
    print('Retirement plan',len(rows),'files',plan['total_logical_bytes'],'bytes',flush=True)
    if not execute:return
    deleted=[]
    for row in rows:
        p=ROOT/row['path']
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:
            raise ValueError('Archived raw changed after inventory: '+str(p))
        p.unlink();deleted.append(row)
    assert before=={str(p):sha(p) for p in protected}
    result=dict(plan,executed=True,deleted=deleted,project_bytes_after=measure(),
                protected_hashes_unchanged=True,finished_wall_ns=time.time_ns())
    save(OUT/'disk'/('deletion_result_'+stamp+'.json'),result)
    if not (OUT/'disk/deletion_result.json').exists():save(OUT/'disk/deletion_result.json',result)
    print('Retired authorized originals; D1, old stop, summaries and XG/XD originals retained',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');a=p.parse_args();run(a.execute)
