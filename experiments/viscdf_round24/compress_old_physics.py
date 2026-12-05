"""Reversible gzip conversion of old TB1 physical bytes AFTER fit and CF.

Every original byte is independently hashed after decompression before unlink.
No material frame, trial, command, contact, state age or model input is omitted.
Only the three old development cohorts are allowed. New V3/V4 are excluded.
"""
import argparse,gzip,hashlib,json,os,time
from round24_common import *

def run(apply):
    fit=json.loads((OUT/'TB2/fit.json').read_text())
    if len(fit['development'])!=1260:raise RuntimeError('All old development must be fitted first')
    from importlib.util import spec_from_file_location,module_from_spec
    sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
    from cf_tb1 import NEW,XG,WINDOWS
    for tag in WINDOWS+XG+NEW:
        if not json.loads((OUT/'CF_M'/tag/'result.json').read_text())['all_requested_samples_evaluated']:raise RuntimeError('CF incomplete '+tag)
        if not json.loads((OUT/'CF_S'/tag/'result_v3.json').read_text())['complete']:raise RuntimeError('CF_S incomplete '+tag)
    sessions=set()
    for cohort in ('fit','validation1','validation2'):
        for p in (R23/'TB1'/cohort/'trials').glob('*.json'):sessions.add(Path(json.loads(p.read_text())['session']))
    rows=[]
    for folder in sorted(sessions):
        if not str(folder).startswith(str(R23/'TB1')+'/'):raise RuntimeError('Unexpected old physical session')
        file=folder/'physics.bin';dest=folder/'physics.bin.gz';previous=OUT/'disk/old_physics_receipts'/(folder.name+'.json')
        if not file.exists():
            receipt=json.loads(previous.read_text())
            if not dest.exists() or sha(dest)!=receipt['compressed_sha256']:raise RuntimeError('Missing retained old physics')
            rows.append(receipt);continue
        row=dict(source=str(file),source_bytes=file.stat().st_size,source_sha256=sha(file),destination=str(dest),conversion='lossless gzip; all1ms physical frames/28states/contact bytes preserved')
        if not apply:rows.append(row);continue
        temporary=Path(str(dest)+'.new')
        if dest.exists():raise RuntimeError('Unenrolled compressed original already exists')
        with file.open('rb') as a,temporary.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as b:
                for chunk in iter(lambda:a.read(4<<20),b''):b.write(chunk)
            raw.flush();os.fsync(raw.fileno())
        h=hashlib.sha256();n=0
        with gzip.open(temporary,'rb') as b:
            for chunk in iter(lambda:b.read(4<<20),b''):h.update(chunk);n+=len(chunk)
        if n!=row['source_bytes'] or h.hexdigest()!=row['source_sha256'] or sha(file)!=row['source_sha256']:raise RuntimeError('Physical raw roundtrip differs')
        os.replace(temporary,dest);row.update(compressed_sha256=sha(dest),compressed_bytes=dest.stat().st_size,decompressed_SHA_verified=True,wall_ns=time.time_ns())
        save(previous,row);file.unlink();rows.append(row);print('Old physical bytes lossless GB',round(n/1e9,3),'->',round(row['compressed_bytes']/1e9,3),flush=True)
    save(OUT/'disk/old_physics_compression.json',dict(applied=apply,rows=rows,unique_information_deleted=False,fit_role_SHA={r:fit['role_tables'][r]['sha256'] for r in ('M','S')}))

if __name__=='__main__':
    import sys
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args()
    with allocation('Old TB1 physical byte-preserving compression'):run(a.apply)
