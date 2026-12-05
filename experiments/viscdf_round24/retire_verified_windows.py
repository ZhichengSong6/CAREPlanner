"""Explicitly authorized, irreversible old-R23 bag retirement AFTER replay.

XG/XD, round22 ZIPs, D1/D2, models and612 stop are outside the allowlist.
Retained numerical streams, whole float maps, D3/D4 and producer records survive.
"""
import argparse,gzip,hashlib,json,os,subprocess,time,zipfile
from round24_common import *
NEW=['c633lsan002e1retry3','c633lsan015n1','c633lho025e1','c633lho022e1','c633lho019e1','c633lho005d1','c633lho005n1','c633lho007n1','c633lho015d1']

def plan():
    qualification=json.loads((OUT/'retention_staging/qualification.json').read_text())
    if not qualification['passed'] or len(qualification['rows'])!=9:raise RuntimeError('Nine complete replay proofs are required')
    chosen=[];manifests=[]
    for tag in NEW:
        old=R23/'windows'/tag;packet=OUT/'retention_staging'/tag
        result=json.loads((old/'result.json').read_text())
        if not result['reached'] or not result['safety_pass']:raise RuntimeError('Anomalous window must retain complete raw '+tag)
        proof=json.loads((packet/'qualification.json').read_text())
        if not proof['passed']:raise RuntimeError('Missing retention proof '+tag)
        original=old/'native_original.zip';stat=original.stat();digest=sha(original)
        private=Path(json.loads((old/'prepared.json').read_text())['folder'])
        if not private.is_relative_to(ROOT/'.runtime_tmp') if hasattr(private,'is_relative_to') else not str(private).startswith(str(ROOT/'.runtime_tmp')+'/'):
            raise RuntimeError('Unexpected private directory')
        aliases=[original]+[p for p in private.rglob('*.zip') if p.is_file() and p.stat().st_ino==stat.st_ino and p.stat().st_dev==stat.st_dev]
        if stat.st_nlink!=len(aliases):raise RuntimeError('Unaccounted original ZIP hardlink '+tag)
        for p in aliases:
            if sha(p)!=digest:raise RuntimeError('ZIP alias changed')
            chosen.append(dict(path=str(p),tag=tag,sha256=digest,inode=stat.st_ino,device=stat.st_dev,bytes=stat.st_size,allocated_bytes=stat.st_blocks*512))
        retained=[]
        # Existing immutable numeric files remain at their recorded paths.
        for root in [old,packet,R23/'CF'/tag,R23/'VisCDF_online'/tag,OUT/'CF_M'/tag,OUT/'CF_S'/tag,R23/'contacts'/tag]:
            for p in sorted(root.rglob('*')):
                if not p.is_file() or p.is_symlink() or p==original or p.name=='retained_manifest.json' or '.tmp.' in p.name or 'redundant_v0' in p.name:continue
                retained.append(dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512))
        manifest=dict(tag=tag,retained=retained,unique_logical_bytes=sum(r['bytes'] for r in retained),
            replay_proof_sha256=sha(packet/'qualification.json'),original_ZIP_sha256=digest,
            irreversible_omission='Original bag topics not in the reduced numerical/ROS retention set; original container bytes cannot be restored after retirement.',
            full_float_maps_preserved=True,D3_D4_and_producer_records_preserved=True)
        save(packet/'retained_manifest.json',manifest);manifests.append(dict(tag=tag,bytes=manifest['unique_logical_bytes'],manifest_sha256=sha(packet/'retained_manifest.json')))
    value=dict(wall_ns=time.time_ns(),files=chosen,windows=manifests,applied=False,
        unique_allocated_bytes=sum(next(r['allocated_bytes'] for r in chosen if r['tag']==tag) for tag in NEW),
        authorization='Round24 section6: fitTB2 and CF first; actual window/CF recomputation identical; then retire the remainder.',irreversible=True)
    save(OUT/'disk/old_F0L_retirement_plan.json',value);return value

def apply(value):
    # Recheck all original bytes and exact file identities before the first unlink.
    for row in value['files']:
        p=Path(row['path']);s=p.stat()
        if (s.st_ino,s.st_dev,s.st_size)!=(row['inode'],row['device'],row['bytes']) or sha(p)!=row['sha256']:raise RuntimeError('Original changed before retirement')
    save(OUT/'disk/old_F0L_retirement_begin.json',value)
    for row in value['files']:
        Path(row['path']).unlink()
        with (OUT/'disk/retired_files.jsonl').open('a') as f:f.write(json.dumps(dict(row,wall_ns=time.time_ns(),irreversible=True))+'\n');f.flush();os.fsync(f.fileno())
    value.update(applied=True,completed_wall_ns=time.time_ns());save(OUT/'disk/old_F0L_retirement.json',value)
    print('Retired nine verified old F0L ZIPs; unique GB',value['unique_allocated_bytes']/1e9,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');args=p.parse_args()
    with allocation('Verified round24 old F0L data retention'):
        value=plan();print(json.dumps(dict(windows=9,links=len(value['files']),unique_GB=value['unique_allocated_bytes']/1e9,irreversible=True)))
        if args.apply:apply(value)
