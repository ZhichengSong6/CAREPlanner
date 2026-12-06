"""Share byte-identical ended replay copies; preserve every original path.

Only derived replay/retention files can be replaced. Original window inputs,
datasets, models, build trees and raw archives are never replacement targets.
No numerical comparison is relaxed: full bytes and permission mode must match.
Derived filesystem mtime may become the anchor's; its old value is receipted.
"""
import argparse,collections,stat
from round25_common import *

def run(apply=False):
    targets=[R24/x for x in ('retention_staging','retention_replay','current_retention','current_replay')]
    targets += [OUT/x for x in ('current_retention','current_replay','retention')]
    anchors=[r/x for r in (R22,R23,R24,OUT) for x in ('CF','windows')]
    groups=collections.defaultdict(list);seen=set()
    for root in targets+anchors:
        for base,dirs,names in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if not(Path(base)/d).is_symlink()]
            for name in names:
                p=Path(base)/name
                if p in seen or p.is_symlink():continue
                seen.add(p)
                if p.suffix!='.npz'and not name.endswith('_samples.json'):continue
                s=p.stat()
                if s.st_size<100_000 or not stat.S_ISREG(s.st_mode):continue
                eligible=any(t in p.parents for t in targets)and s.st_nlink==1
                groups[(s.st_size,stat.S_IMODE(s.st_mode))].append((p,eligible))
    rows=[]
    for paths in groups.values():
        if len({(p.stat().st_dev,p.stat().st_ino)for p,_ in paths})<2:continue
        if not any(flag for _,flag in paths):continue
        exact=collections.defaultdict(list)
        for p,flag in paths:exact[sha(p)].append((p,flag))
        for digest,items in exact.items():
            items.sort(key=lambda r:(r[1],str(r[0])))
            anchor=items[0][0]
            for p,eligible in items[1:]:
                s=p.stat()
                if not eligible or s.st_ino==anchor.stat().st_ino:continue
                rows.append(dict(anchor=str(anchor),path=str(p),sha256=digest,bytes=s.st_size,
                    allocated_bytes=s.st_blocks*512,mode=stat.S_IMODE(s.st_mode),old_mtime_ns=s.st_mtime_ns,
                    new_mtime_ns=anchor.stat().st_mtime_ns,inode=s.st_ino))
    receipt=OUT/'disk'/('replayed_array_duplicate_'+str(time.time_ns())+'.json')
    record=dict(rows=rows,completed=False,apply=apply,source_sha256=sha(__file__),
        potential_allocated_bytes=sum(r['allocated_bytes']for r in rows),
        all_original_paths_preserved=True,unique_information_deleted=False,
        numerical_contents_unchanged=True,derived_filesystem_mtime_change_receipted=True,
        restore='copy2 the linked bytes into a sibling, verify SHA and mode, restore old_mtime_ns, then replace only the derived path. Never modify a shared inode in place.')
    save(receipt,record)
    if apply:
        for r in rows:
            a=Path(r['anchor']);p=Path(r['path']);s=p.stat()
            if p.is_symlink()or s.st_nlink!=1 or s.st_ino!=r['inode']or sha(p)!=r['sha256']or sha(a)!=r['sha256']:
                raise RuntimeError('Replay copy changed; leave it intact')
            temporary=p.with_name(p.name+'.exact_link_'+str(os.getpid()))
            os.link(a,temporary);os.replace(temporary,p)
            if sha(p)!=r['sha256']or stat.S_IMODE(p.stat().st_mode)!=r['mode']:raise RuntimeError('Post-link verification failed')
        record.update(completed=True,completed_wall_ns=time.time_ns(),allocated_bytes_released=record['potential_allocated_bytes'])
        save(receipt,record)
    print('Replayed exact copies',len(rows),'potential GB',record['potential_allocated_bytes']/1e9,'applied',apply,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    with allocation('Ended exact replay array duplicate encoding'):run(args.apply)
