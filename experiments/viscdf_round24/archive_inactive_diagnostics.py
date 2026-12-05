"""Lossless archive of explicitly inactive, unprotected diagnostic text.

No XG/XD originals, current-window data, D1/D2 labels, weights, PG donor inputs,
model parameters, source/binaries or stop marker is selected. Every source byte
is restored by gzip decoding and checked against the durable manifest SHA.
"""
import gzip,hashlib,json,os,time
from round24_common import *

def run():
    selected=[STUDY/'612_round18/report_data.json']
    for name in('612_round20','612_round21'):
        selected.extend((STUDY/name/'retained').glob('*/native_events.jsonl'))
    selected.extend((STUDY/'612_round18/contacts').glob('*/*/contacts.csv'))
    for name in('612_round18','612_round19','612_round20','612_round21'):
        selected.extend((STUDY/name/'fingerprints').glob('*/prospective_package_native.json'))
    selected.extend((OUT/'CF_M_final_pre_pending21').glob('*/*_samples.json'))
    files=[]
    for p in selected:
        if not p.exists()or p.is_symlink()or not p.is_file():continue
        if any('xg'in part.lower()or'xd'in part.lower()for part in p.parts):continue
        if p.stat().st_nlink!=1 or p.stat().st_size<1_000_000:continue
        files.append(p)
    groups={}
    for p in files:groups[str(p.parent)]=groups.get(str(p.parent),0)+p.stat().st_size
    save(OUT/'disk'/('inactive_diagnostic_top15_'+str(time.time_ns())+'.json'),[dict(directory=k,bytes=v)for k,v in sorted(groups.items(),key=lambda x:x[1],reverse=True)[:15]])
    rows=[];registry=OUT/'disk/inactive_diagnostic_archives.jsonl'
    for p in files:
        destination=Path(str(p)+'.gz');temporary=Path(str(destination)+'.new')
        if destination.exists()or temporary.exists():raise RuntimeError('Existing archive must be reviewed '+str(p))
        identity=sha(p);size=p.stat().st_size
        with p.open('rb')as a,gzip.open(temporary,'xb',compresslevel=3)as b:
            for block in iter(lambda:a.read(1<<20),b''):b.write(block)
        digest=hashlib.sha256();n=0
        with gzip.open(temporary,'rb')as a:
            for block in iter(lambda:a.read(1<<20),b''):digest.update(block);n+=len(block)
        if n!=size or digest.hexdigest()!=identity or sha(p)!=identity:raise RuntimeError('Lossless diagnostic roundtrip differs')
        os.replace(temporary,destination)
        record=dict(source=str(p),source_sha256=identity,source_bytes=size,archive=str(destination),archive_sha256=sha(destination),archive_bytes=destination.stat().st_size,lossless=True,unique_information_deleted=False,restore='gzip decode into original path; verify source_sha256 before use',wall_ns=time.time_ns())
        with registry.open('a')as f:f.write(json.dumps(record)+'\n');f.flush();os.fsync(f.fileno())
        p.unlink();rows.append(record)
    result=dict(files=len(rows),original_bytes=sum(r['source_bytes']for r in rows),archive_bytes=sum(r['archive_bytes']for r in rows),unique_information_deleted=False,rows=rows)
    save(OUT/'disk'/('inactive_diagnostic_batch_'+str(time.time_ns())+'.json'),result)
    print('Inactive diagnostics lossless',len(rows),'savedGB',(result['original_bytes']-result['archive_bytes'])/1e9,flush=True)

if __name__=='__main__':
    with allocation('lossless explicitly inactive diagnostic text'):run()
