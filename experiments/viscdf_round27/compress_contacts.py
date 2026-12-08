"""Byte-exact gzip of old inactive contact streams; no contact evidence lost."""
import gzip,hashlib,json,os,time
from runtime_common import *

def run(cohort="round23"):
    report=OUT/'disk'/('contact_compression.json' if cohort=='round23' else 'contact_compression_'+cohort+'.json')
    rows=json.loads(report.read_text())['rows'] if report.exists() else []
    root={'round23':R23,'round22':R22,'round24':R24,'round25':OUT}[cohort]
    sources=sorted((root/'contacts').rglob('*.pbstream'))
    if cohort=='round22':sources=[p for p in sources if any(tag in p.parts for tag in WINDOWS)]
    for source in sources:
        if cohort=='round25' and not (OUT/'windows'/source.relative_to(root/'contacts').parts[0]/'launch_return.json').exists():raise RuntimeError('Contact stream has not ended')
        if source.stat().st_size<1_000_000:continue
        before=source.stat();expected=sha(source);dest=Path(str(source)+'.gz');temporary=Path(str(dest)+'.new')
        if not dest.exists():
            with source.open('rb') as a,temporary.open('wb') as raw:
                with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=6,mtime=0) as b:
                    for block in iter(lambda:a.read(1<<20),b''):b.write(block)
                raw.flush();os.fsync(raw.fileno())
            os.replace(temporary,dest)
        check=hashlib.sha256();n=0
        with gzip.open(dest,'rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):check.update(block);n+=len(block)
        after=source.stat()
        if check.hexdigest()!=expected or n!=before.st_size or (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or sha(source)!=expected:
            raise RuntimeError('Exact contact-stream round trip failed')
        row=dict(source=str(source),compressed=str(dest),raw_sha256=expected,compressed_sha256=sha(dest),
            raw_bytes=n,compressed_bytes=dest.stat().st_size,lossless=True,irreversible=False,verified=True,wall_ns=time.time_ns())
        with (OUT/'disk/contact_compression.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
        source.unlink();rows.append(row);print('Lossless contacts',source.parent.parent.name,round(n/1e6,1),'->',round(dest.stat().st_size/1e6,1),'MB',flush=True)
    save(report,dict(rows=rows,all_verified=True,irreversible=False))

if __name__=='__main__':
    (OUT/'disk').mkdir(parents=True,exist_ok=True)
    import sys
    with allocation('Lossless inactive old contact-stream compression'):run('round25' if '--round25' in sys.argv else 'round24' if '--round24' in sys.argv else 'round22' if '--round22' in sys.argv else 'round23')
