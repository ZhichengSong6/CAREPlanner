"""Same-final-build S3 batches with bounded pre-enrollment trace history.

Each subprocess owns a fresh Gazebo; injections pool only when the unchanged
final actor manifest matches. Failed attempts remain in their physical folders.
Closed streams are compressed byte-exactly, never retired.
"""
import argparse,gzip,hashlib,json,os,subprocess,sys,time
from round24_common import *

def compact():
    registry=OUT/'disk/trial_stream_archives.json'
    record=json.loads(registry.read_text())if registry.exists()else dict(rows={})
    changed=[]
    for session in(OUT/'P3/physical/S3').glob('*'):
        cleanup=session/'cleanup.json'
        if not cleanup.exists()or json.loads(cleanup.read_text()).get('remaining'):continue
        files=[session/'physics.bin',*(session/'command_audit').glob('*.bin'),*session.glob('trials/*/audit/*.jsonl')]
        for p in files:
            if not p.is_file()or p.stat().st_size<65536:continue
            dest=Path(str(p)+'.gz');temporary=Path(str(dest)+'.new');before=sha(p);size=p.stat().st_size
            with p.open('rb')as src,gzip.open(temporary,'wb',compresslevel=3)as dst:
                for block in iter(lambda:src.read(4<<20),b''):dst.write(block)
            decoded=hashlib.sha256();count=0
            with gzip.open(temporary,'rb')as src:
                for block in iter(lambda:src.read(4<<20),b''):decoded.update(block);count+=len(block)
            if count!=size or decoded.hexdigest()!=before or sha(p)!=before:raise RuntimeError('Closed S3 stream roundtrip changed')
            os.replace(temporary,dest)
            row=dict(source=str(p),destination=str(dest),source_bytes=size,source_sha256=before,compressed_sha256=sha(dest),compressed_bytes=dest.stat().st_size,lossless=True)
            record['rows'][str(p)]=row;save(registry,record);p.unlink();changed.append(row)
    if changed:save(OUT/'disk'/('S3_lossless_'+str(time.time_ns())+'.json'),dict(rows=changed,unique_information_deleted=False))

def run(total,batch):
    final=sha(OUT/'P3/final_build.json')
    while True:
        rows=[json.loads(p.read_text())for p in(OUT/'P3/S3/trials').glob('*.json')]
        if any(r['final_build_sha256']!=final for r in rows):raise RuntimeError('Never pool builds')
        if len(rows)>=total:return
        target=min(total,len(rows)+batch)
        child=subprocess.run([sys.executable,str(WORKTREE/'experiments/viscdf_round24/s3_production.py'),'--limit',str(target)])
        if sha(OUT/'P3/final_build.json')!=final:raise RuntimeError('Frozen actor identity changed during injections')
        compact()
        if child.returncode:raise RuntimeError('S3 batch failed; retain attempted trial and diagnose before resuming')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=1000);p.add_argument('--batch',type=int,default=20);a=p.parse_args();run(a.limit,a.batch)
