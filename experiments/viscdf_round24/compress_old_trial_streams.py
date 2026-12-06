"""Byte-preserving compression of all old1260 TB1 trial input/evidence streams.

Every frame is retained. SHA verified from decompression before original unlink.
FreshV3/V4 are included only by an explicit cohort flag after complete assessment.
No task/model/612 asset is in this whitelist; every physical frame is retained.
"""
import argparse,gzip,hashlib,json,os,time
from round24_common import *

def run(apply):
    fit=json.loads((OUT/'TB2/fit.json').read_text())
    if len(fit['development'])!=1260:raise RuntimeError('1260 old fit receipts required')
    sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
    from cf_tb1 import NEW,XG,WINDOWS
    for tag in WINDOWS+XG+NEW:
        if not json.loads((OUT/'CF_M'/tag/'result.json').read_text())['all_requested_samples_evaluated'] or not json.loads((OUT/'CF_S'/tag/'result_v3.json').read_text())['complete']:raise RuntimeError('CF must precede conversion')
    sessions={Path(json.loads(p.read_text())['session']) for c in ('fit','validation1','validation2') for p in (R23/'TB1'/c/'trials').glob('*.json')}
    fresh='--fresh-V3' in sys.argv or'--fresh-V4'in sys.argv
    fresh_cohort='V4'if'--fresh-V4'in sys.argv else'V3'
    if fresh:
        assessment=json.loads((OUT/'TB2'/fresh_cohort/'assessment.json').read_text())
        if assessment['trial_count']!=480:raise RuntimeError('Fresh assessment incomplete')
        sessions={Path(json.loads(p.read_text())['session']) for p in (OUT/'TB2'/fresh_cohort/'trials').glob('*.json')}
    registry=OUT/'disk/trial_stream_archives.json';known=json.loads(registry.read_text()) if registry.exists() else dict(rows={})
    files=[]
    for folder in sorted(sessions):
        scope=OUT/'TB2'/fresh_cohort if fresh else R23/'TB1'
        if not str(folder).startswith(str(scope)+'/'):raise RuntimeError('Outside enrolled trial scope')
        files += [folder/'physics.bin',*(folder/'command_audit').glob('*.bin'),*(folder/'trials').glob('*.events.bin')]
    candidates=[p for p in files if p.exists() and p.stat().st_size>=32768 and str(p)not in known['rows']]
    save(OUT/'disk'/('fresh_'+fresh_cohort+'_stream_compression_plan.json' if fresh else 'trial_stream_compression_plan.json'),dict(files=[dict(path=str(p),bytes=p.stat().st_size) for p in candidates],apply=apply,unique_bytes_omitted=False))
    if not apply:return
    total_before=total_after=0
    for n,p in enumerate(candidates):
        dest=Path(str(p)+'.gz');tmp=Path(str(dest)+'.new')
        if dest.exists():raise RuntimeError('Unenrolled compressed file '+str(dest))
        digest=sha(p);size=p.stat().st_size
        with p.open('rb') as a,tmp.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=6,mtime=0) as b:
                for block in iter(lambda:a.read(4<<20),b''):b.write(block)
            raw.flush();os.fsync(raw.fileno())
        h=hashlib.sha256();length=0
        with gzip.open(tmp,'rb') as a:
            for block in iter(lambda:a.read(4<<20),b''):h.update(block);length+=len(block)
        if length!=size or h.hexdigest()!=digest or sha(p)!=digest:raise RuntimeError('Non-identical restored trial stream')
        os.replace(tmp,dest);row=dict(source=str(p),destination=str(dest),source_sha256=digest,source_bytes=size,compressed_sha256=sha(dest),compressed_bytes=dest.stat().st_size,decompressed_byte_SHA_verified=True,wall_ns=time.time_ns())
        known['rows'][str(p)]=row;known.update(lossless=True,unique_information_deleted=False)
        save(registry,known);p.unlink();total_before+=size;total_after+=dest.stat().st_size
        if n%100==0:print('Lossless old trial stream',n+1,'/',len(candidates),'freed GB',round((total_before-total_after)/1e9,3),flush=True)
    save(OUT/'disk'/('fresh_'+fresh_cohort+'_stream_compression_result.json' if fresh else 'trial_stream_compression_result.json'),dict(files=len(candidates),before_bytes=total_before,after_bytes=total_after,freed_bytes=total_before-total_after,registry_sha256=sha(registry),unique_information_deleted=False))
    print('Old1260 streams lossless GB',total_before/1e9,'->',total_after/1e9,flush=True)

if __name__=='__main__':
    import sys
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');cohort=p.add_mutually_exclusive_group();cohort.add_argument('--fresh-V3',action='store_true');cohort.add_argument('--fresh-V4',action='store_true');args=p.parse_args()
    with allocation('Old1260 physical/evidence byte-preserving compression'):run(args.apply)
