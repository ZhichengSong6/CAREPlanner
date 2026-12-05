"""Explicit obsolete round18/21 and round23 rehearsal raw retirement.

No protected XG/XD, six F0 task, datasets, models, stopping evidence, TB1 fitting
trials, or current round24 recordings are selected. Metadata/summaries survive.
This is irreversible raw retirement, not lossless compression.
"""
import json,os,sys,time
from round24_common import *

def run(apply=False):
    roots=[ROOT/'.runtime_tmp'/name for name in ('c633rhb010e1','c628epd014e1','c631oldxrprime014e1','c631oldxrprime014e2','c631oldxrprime014e3','c631oldsmokelv4w014e1','c631oldsmokexr014e1')]+[R23/'windows/c633rhb010e1']
    # Display/persist largest disjoint candidate recording directories before deletion.
    inventory=[]
    for path in (TMP/'du_tmp_current.txt').read_text().splitlines():
        n,p=path.split('\t',1);name=Path(p).name
        if name.startswith(('c628','c630','c631','c633rh','c633lsan002e1')) and name not in ('c633lsan002e1retry3',):inventory.append(dict(directory=p,bytes=int(n)))
    inventory=sorted(inventory,key=lambda r:r['bytes'],reverse=True)[:15]
    for r in inventory:print('OLD TOP15',r['bytes']/1e9,r['directory'],flush=True)
    rows=[];inodes={}
    for root in roots:
        if not root.exists():continue
        for p in root.rglob('*'):
            if not p.is_file() or p.is_symlink() or p.suffix not in ('.zip','.bag','.lz4blocks','.dblocks','.bin'):continue
            if any(x in str(p).lower() for x in ('exg','sxd','exd','/models/','/training/','/datasets/')):raise RuntimeError('Protected-path overlap')
            st=p.stat();rows.append(dict(path=str(p),bytes=st.st_size,sha256=sha(p),device=st.st_dev,inode=st.st_ino,nlink=st.st_nlink));inodes[(st.st_dev,st.st_ino)]=st.st_size
    stop=STUDY/'612_round21/online_stop.json';stop_sha=sha(stop)
    if stop_sha!='f584b71109a29554f3c0c8e2f444772a3acbebe9a8c4cea59914b162c2ec6b4d':raise RuntimeError('612 stop differs')
    report=dict(top15=inventory,files=rows,unique_candidate_bytes=sum(inodes.values()),authorized='Round24 section6: old-round data outside retention list; prior round22 also explicitly allowed obsolete612 raw removal',irreversible=True,not_lossless=True,protected_stop_sha256=stop_sha,metadata_summaries_and_source_code_retained=True,current_round24_raw_untouched=True)
    save(OUT/'disk/obsolete_raw_plan.json',report)
    if apply:
        for r in rows:
            p=Path(r['path'])
            if sha(p)!=r['sha256']:raise RuntimeError('Changed obsolete source')
        save(OUT/'disk/obsolete_raw_retirement_before.json',report)
        for r in rows:Path(r['path']).unlink()
        if sha(stop)!=stop_sha:raise RuntimeError('612 stop changed')
        report['completed_wall_ns']=time.time_ns();save(OUT/'disk/obsolete_raw_retired.json',report)
    print('Obsolete raw',len(rows),'files, unique GB',sum(inodes.values())/1e9,'applied',apply,flush=True)

if __name__=='__main__':
    with allocation('obsolete unprotected old-round raw retirement'):run('--apply'in sys.argv)
