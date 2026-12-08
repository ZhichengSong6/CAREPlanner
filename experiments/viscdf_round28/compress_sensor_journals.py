"""Lossless accepted-FREE stream archives, verified before source removal."""
import gzip,hashlib,json,os,shutil,sys
from runtime_common import *

def run(tag):
    folder=OUT/'windows'/tag
    if not (folder/'launch_return.json').exists():raise RuntimeError('Live recording cannot be archived')
    report=OUT/'disk/sensor_compression'/(tag+'.json')
    rows=json.loads(report.read_text())['files'] if report.exists() else []
    for source in sorted((folder/'sensor_write_audit').glob('sensor_free_*.bin')):
        target=Path(str(source)+'.gz');receipt=Path(str(target)+'.archive.json');digest=sha(source);size=source.stat().st_size
        if target.exists():raise RuntimeError('Incomplete or conflicting prior archive '+str(target))
        with source.open('rb') as a,target.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as b:shutil.copyfileobj(a,b,4<<20)
        h=hashlib.sha256();decoded=0
        with gzip.open(target,'rb') as a:
            for block in iter(lambda:a.read(4<<20),b''):h.update(block);decoded+=len(block)
        if h.hexdigest()!=digest or decoded!=size or sha(source)!=digest:raise RuntimeError('Lossless source verification failed')
        row=dict(original=str(source),original_sha256=digest,original_bytes=size,archive=str(target),archive_sha256=sha(target),archive_bytes=target.stat().st_size,uncompressed_bytes_SHA_verified=True)
        save(receipt,row);source.unlink();rows.append(row)
    save(report,dict(tag=tag,files=rows,unique_information_deleted=False))
    print('Sensor journals losslessly archived',tag,len(rows),flush=True)

if __name__=='__main__':
    with allocation('lossless completed sensor journal compression'):
        for tag in sys.argv[1:]:run(tag)
