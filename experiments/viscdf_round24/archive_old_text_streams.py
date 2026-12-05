"""Lossless gzip of inactive pre-round22 text streams outside protected XG/XD.

No current window, retained model/dataset, controller/source binary, stop marker
or native ZIP is selected. Aggregate JSON summaries remain at original paths.
"""
import gzip,hashlib,json,os,time
from round24_common import *

def run():
    rows=[]
    for root in (ROOT/'.runtime_tmp').glob('c6*'):
        tag=root.name
        if not any(tag.startswith('c6'+str(n))for n in range(12,32))or any(x in tag.lower()for x in ('xg','xd')):continue
        paths=[*root.glob('baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime/*/ground_timeline.jsonl'),*root.glob('receipts/*.jsonl'),*root.glob('scratch/packing/**/*.log')]
        for p in paths:
            if p.is_file()and not p.is_symlink()and p.stat().st_size>1_000_000:rows.append(p)
    inventory={}
    for p in rows:inventory[str(p.parent)]=inventory.get(str(p.parent),0)+p.stat().st_size
    save(OUT/'disk/old_text_top15.json',[dict(directory=p,bytes=n)for p,n in sorted(inventory.items(),key=lambda x:x[1],reverse=True)[:15]])
    registry=OUT/'disk/old_text_archives.jsonl';total=packed=0
    for p in rows:
        dest=Path(str(p)+'.gz');temporary=Path(str(dest)+'.new')
        if dest.exists()or temporary.exists():raise RuntimeError('Prior text archive needs review '+str(p))
        digest=sha(p);size=p.stat().st_size
        with p.open('rb')as source,gzip.open(temporary,'xb',compresslevel=3)as out:
            for b in iter(lambda:source.read(1<<20),b''):out.write(b)
        h=hashlib.sha256();n=0
        with gzip.open(temporary,'rb')as source:
            for b in iter(lambda:source.read(1<<20),b''):h.update(b);n+=len(b)
        if n!=size or h.hexdigest()!=digest or sha(p)!=digest:raise RuntimeError('Text gzip roundtrip differs')
        os.replace(temporary,dest);r=dict(original=str(p),original_bytes=size,original_sha256=digest,archive=str(dest),archive_bytes=dest.stat().st_size,archive_sha256=sha(dest),irreversible=False,unique_information_deleted=False,wall_ns=time.time_ns())
        with registry.open('a')as f:f.write(json.dumps(r)+'\n');f.flush();os.fsync(f.fileno())
        p.unlink();total+=size;packed+=dest.stat().st_size
    save(OUT/'disk'/('old_text_batch_'+str(time.time_ns())+'.json'),dict(files=len(rows),original_bytes=total,archive_bytes=packed,registry=str(registry),unique_information_deleted=False))
    print('Old text streams lossless',len(rows),'saved GB',(total-packed)/1e9,flush=True)

if __name__=='__main__':
    with allocation('lossless inactive old text stream compression'):run()
