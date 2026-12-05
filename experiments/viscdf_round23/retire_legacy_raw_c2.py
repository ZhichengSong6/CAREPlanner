"""User-authorized retirement of old raw data outside the retained list.

Plan first, immutable per-file hashes, metadata/results retained. Current
round22/23, every XG/XD artifact, all P2 pools and every model are excluded.
"""
import json
from pathlib import Path
import subprocess
import time
from round23_common import ROOT,STUDY,OUT,save,sha

PLAN=OUT/'disk/legacy_raw_c2_plan.json'
RECEIPT=OUT/'disk/legacy_raw_c2_retirement.json'
CALIBRATION=['612_round17/calibration','612_round16/r','612_round16/sv','612_round7/g1','612_round8',
    '612_round10/j1','612_round10/j5']

def protected(path):
    rel=path.relative_to(STUDY)
    return (any(k in str(rel).lower() for k in ('xg014','xd014')) or
        any(k.lower() in ('views','d1','d2','checkpoints','models','src','window_inputs','closure') for k in rel.parts))

def retain_fingerprints():
    original=json.loads((OUT/'checks/protected_retention.json').read_text())['rows']
    paths=[Path(r['path']) for r in original]
    paths+=list((STUDY/'612_round20/retained').glob('*xd*/*.zip'))
    return {str(p):sha(p) for p in paths}

def plan():
    if PLAN.exists():return json.loads(PLAN.read_text())
    lines=subprocess.check_output(['du','-B1','-d','3',str(STUDY)],text=True).splitlines()
    largest=sorted((dict(bytes=int(line.split('\t',1)[0]),path=line.split('\t',1)[1]) for line in lines),key=lambda r:r['bytes'],reverse=True)[:15]
    save(OUT/'disk/top15_before_legacy_raw_c2.json',dict(wall_ns=time.time_ns(),rows=largest))
    candidates={}
    for number in range(1,22):
        for p in (STUDY/('612_round'+str(number))).rglob('*'):
            if not p.is_file() or p.is_symlink() or protected(p):continue
            reason=None
            if p.name=='physics.bin' or p.suffix in ('.bag','.pbstream'):reason='Old non-retained physical/window raw; scalar results and summaries retained'
            elif p.name in ('native_original.zip','minimal_raw.zip','full_float_deltas.zip'):reason='Old non-XG/non-XD window raw; no current CF object'
            elif number in (19,20,21) and 'snapshots' in p.parts and p.name.startswith('float_map') and p.name.endswith(('.lz4blocks','.dblocks')):reason='Archived non-XG/non-XD numerical map; D1/D2 and current CF maps excluded'
            if reason:candidates[str(p)]=reason
    for rel in CALIBRATION:
        for p in (STUDY/rel).rglob('*.npz'):
            if p.is_file() and not p.is_symlink() and not protected(p):candidates[str(p)]='Old calibration trial arrays; current TB1 and its stock retrospective trials excluded'
    rows=[]
    for name,reason in sorted(candidates.items()):
        p=Path(name);st=p.stat();rows.append(dict(path=name,bytes=st.st_size,allocated_bytes=st.st_blocks*512,
            inode=st.st_ino,mtime_ns=st.st_mtime_ns,sha256=sha(p),reason=reason))
    result=dict(wall_ns=time.time_ns(),authorization='Round23 continuation2 carries forward permission to delete old data outside retention list after listing15largest directories',
        files=rows,files_count=len(rows),logical_bytes=sum(r['bytes'] for r in rows),
        protected_before=retain_fingerprints(),retained='All JSON/CSV results, P2 pools/graphs, model weights, XG/XD artifacts, D1/D2, entire round22/23 and612 stop')
    save(PLAN,result);return result

def apply():
    if RECEIPT.exists():raise RuntimeError('Already applied; never broaden the retirement plan')
    row=json.loads(PLAN.read_text())
    for name,wanted in row['protected_before'].items():
        if sha(name)!=wanted:raise RuntimeError('Protected fingerprint changed before retirement')
    # Recheck every candidate before any irreversible unlink.
    for record in row['files']:
        p=Path(record['path']);st=p.stat()
        if protected(p) or (st.st_ino,st.st_size,st.st_mtime_ns)!=(record['inode'],record['bytes'],record['mtime_ns']) or sha(p)!=record['sha256']:
            raise RuntimeError('Legacy raw changed since plan')
    removed=0
    for record in row['files']:
        Path(record['path']).unlink();removed+=1
    after=retain_fingerprints()
    if after!=row['protected_before']:raise RuntimeError('Protected evidence mismatch after retirement')
    save(RECEIPT,dict(plan_sha256=sha(PLAN),files_removed=removed,logical_bytes_removed=row['logical_bytes'],
        protected_after=after,all_protected_hashes_unchanged=True,stop612_unchanged=True,metadata_results_models_untouched=True,wall_ns=time.time_ns()))
    print('Legacy raw retired',removed,'files',row['logical_bytes']/1e9,'GB; all protected hashes unchanged')

if __name__=='__main__':
    import sys
    from exclusive_compute import allocation
    with allocation('offline authorized legacy raw retirement'):
        if sys.argv[1]=='plan':
            r=plan();print('planned',r['files_count'],'files',r['logical_bytes']/1e9,'GB')
        elif sys.argv[1]=='apply':apply()
        else:raise ValueError(sys.argv[1])
