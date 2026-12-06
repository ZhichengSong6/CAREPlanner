"""Lossless inactive diagnostic text storage from a fixed pre16 inventory.

Never selects weights, NPZ labels, XG/XD archives, stop files, or PG16/17 inputs.
"""
import gzip,hashlib,re
from round24_common import *

def run():
    inventory=OUT/'disk/pre_round16_large_text_inventory.json';files=[]
    for row in json.loads(inventory.read_text()):
        p=ROOT/row['file'];relative=p.relative_to(STUDY);match=re.fullmatch('612_round([0-9]+)',relative.parts[0])
        if not match or int(match[1])>=16 or p.suffix not in('.csv','.json','.jsonl')or'stop'in p.name.lower():continue
        if not p.exists()or p.is_symlink()or p.resolve()!=p or p.stat().st_nlink!=1 or p.stat().st_size<1_000_000:continue
        files.append(p)
    groups={}
    for p in files:groups[str(p.parent)]=groups.get(str(p.parent),0)+p.stat().st_size
    stamp=time.time_ns();save(OUT/'disk'/('pre16_text_top15_'+str(stamp)+'.json'),[dict(directory=k,bytes=v)for k,v in sorted(groups.items(),key=lambda x:x[1],reverse=True)[:15]])
    registry=OUT/'disk/pre16_text_archives.jsonl';records=[]
    for p in files:
        dest=Path(str(p)+'.gz');tmp=Path(str(dest)+'.new')
        if dest.exists()or tmp.exists():raise RuntimeError('Review existing archive '+str(p))
        identity=sha(p);size=p.stat().st_size
        with p.open('rb')as src,gzip.open(tmp,'xb',compresslevel=3)as out:
            for block in iter(lambda:src.read(1<<20),b''):out.write(block)
        digest=hashlib.sha256();n=0
        with gzip.open(tmp,'rb')as src:
            for block in iter(lambda:src.read(1<<20),b''):digest.update(block);n+=len(block)
        if n!=size or digest.hexdigest()!=identity or sha(p)!=identity:raise RuntimeError('Inactive text roundtrip differs')
        os.replace(tmp,dest);record=dict(source=str(p),source_sha256=identity,source_bytes=size,archive=str(dest),archive_sha256=sha(dest),archive_bytes=dest.stat().st_size,lossless=True,unique_information_deleted=False,restore='gzip decode into original path; verify source_sha256',wall_ns=time.time_ns())
        with registry.open('a')as out:out.write(json.dumps(record)+'\n');out.flush();os.fsync(out.fileno())
        p.unlink();records.append(record)
    save(OUT/'disk'/('pre16_text_batch_'+str(stamp)+'.json'),dict(inventory_sha256=sha(inventory),records=records,unique_information_deleted=False))
    print('Inactive pre16 diagnostic text lossless',len(records),'savedGB',sum(r['source_bytes']-r['archive_bytes']for r in records)/1e9,flush=True)

if __name__=='__main__':
    with allocation('Lossless inactive pre16 diagnostic text'):run()
