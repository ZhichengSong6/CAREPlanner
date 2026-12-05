"""Lossless storage of inactive pre-round16 contact CSVs only."""
import gzip,hashlib,re
from round24_common import *

def run():
    files=[]
    for folder in STUDY.glob('612_round*'):
        match=re.fullmatch('612_round([0-9]+)',folder.name)
        if not match or int(match[1])>=16:continue
        for p in folder.rglob('contacts.csv'):
            if p.is_symlink()or not p.is_file()or p.stat().st_nlink!=1 or p.stat().st_size<1_000_000:continue
            if any('xg'in part.lower()or'xd'in part.lower()for part in p.parts):continue
            files.append(p)
    groups={}
    for p in files:groups[str(p.parent)]=groups.get(str(p.parent),0)+p.stat().st_size
    stamp=time.time_ns();save(OUT/'disk'/('pre16_contact_top15_'+str(stamp)+'.json'),[dict(directory=k,bytes=v)for k,v in sorted(groups.items(),key=lambda x:x[1],reverse=True)[:15]])
    registry=OUT/'disk/pre16_contact_archives.jsonl';rows=[]
    for p in files:
        target=Path(str(p)+'.gz');temporary=Path(str(target)+'.new')
        if target.exists()or temporary.exists():raise RuntimeError('Review existing archive before storage '+str(p))
        identity=sha(p);size=p.stat().st_size
        with p.open('rb')as source,gzip.open(temporary,'xb',compresslevel=3)as out:
            for block in iter(lambda:source.read(1<<20),b''):out.write(block)
        digest=hashlib.sha256();n=0
        with gzip.open(temporary,'rb')as source:
            for block in iter(lambda:source.read(1<<20),b''):digest.update(block);n+=len(block)
        if n!=size or digest.hexdigest()!=identity or sha(p)!=identity:raise RuntimeError('Contact storage roundtrip differs')
        os.replace(temporary,target)
        row=dict(source=str(p),source_sha256=identity,source_bytes=size,archive=str(target),archive_sha256=sha(target),archive_bytes=target.stat().st_size,lossless=True,unique_information_deleted=False,restore='gzip decode into original path; verify source_sha256',wall_ns=time.time_ns())
        with registry.open('a')as out:out.write(json.dumps(row)+'\n');out.flush();os.fsync(out.fileno())
        p.unlink();rows.append(row)
    save(OUT/'disk'/('pre16_contact_batch_'+str(stamp)+'.json'),dict(rows=rows,original_bytes=sum(r['source_bytes']for r in rows),archive_bytes=sum(r['archive_bytes']for r in rows),unique_information_deleted=False))
    print('Pre16 inactive contacts lossless',len(rows),'savedGB',sum(r['source_bytes']-r['archive_bytes']for r in rows)/1e9,flush=True)

if __name__=='__main__':
    with allocation('Lossless inactive pre16 contact text'):run()
