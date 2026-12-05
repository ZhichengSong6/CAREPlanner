"""Same-final-build S3 batches with bounded pre-enrollment trace history.

Each subprocess owns a fresh Gazebo; injections pool only when the unchanged
final actor manifest matches. Failed attempts remain in their physical folders.
Closed streams are compressed byte-exactly, never retired.
"""
import argparse,gzip,hashlib,json,os,subprocess,sys,time
from round24_common import *

def compact(cohorts=('S3',)):
    registry=OUT/'disk/trial_stream_archives.json'
    record=json.loads(registry.read_text())if registry.exists()else dict(rows={})
    changed=[]
    for session in[p for cohort in cohorts for p in(OUT/'P3/physical'/cohort).glob('*')]:
        cleanup=session/'cleanup.json'
        if not cleanup.exists()or json.loads(cleanup.read_text()).get('remaining'):continue
        files=[session/'physics.bin',*(session/'command_audit').glob('*.bin'),*session.glob('trials/*/audit/*.jsonl'),*session.glob('trials/*.events.bin'),*session.glob('smoothing/evidence/*.jsonl')]
        for p in files:
            p=p.resolve()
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

def run(total,batch,hot=False,smoothing=False):
    final=sha(OUT/'P3/final_build.json')
    while True:
        rows=[json.loads(p.read_text())for p in(OUT/'P3/S3/trials').glob('*.json')]
        if any(r['final_build_sha256']!=final for r in rows):raise RuntimeError('Never pool builds')
        counts=dict(boundary=sum(bool(r.get('boundary'))for r in rows),smoothing=sum(bool(r.get('production_smoothing_verified'))for r in rows),queued=sum(bool(r.get('queued'))for r in rows))
        # A trial minimum does not replace the three actual-context minima.
        if len(rows)>=total and min(counts.values())>=100:return
        target=min(total,len(rows)+batch)if len(rows)<total else len(rows)+batch
        child=subprocess.run([sys.executable,str(WORKTREE/'experiments/viscdf_round24/s3_production.py'),'--limit',str(target),*(['--hot']if hot else[]),*(['--smoothing']if smoothing else[])])
        if sha(OUT/'P3/final_build.json')!=final:raise RuntimeError('Frozen actor identity changed during injections')
        compact()
        if child.returncode:raise RuntimeError('S3 batch failed; retain attempted trial and diagnose before resuming')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=1000);p.add_argument('--batch',type=int,default=20);p.add_argument('--hot',action='store_true');p.add_argument('--smoothing',action='store_true');a=p.parse_args();run(a.limit,a.batch,a.hot,a.smoothing)
