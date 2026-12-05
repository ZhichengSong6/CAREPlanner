"""Lossless inactive private ROS logs; exact member hashes verified before unlink.

Runs only between Gazebo sessions. Authoritative task ZIPs, maps, journals,
models, stop markers and numerical result files are outside these roots.
"""
import hashlib,os,tarfile,time
from round24_common import *

def run():
    roots=sorted((ROOT/'.runtime_tmp').glob('c6*/baseline/fixed/runtime/outputs/cdf_model_ab/*_ros_logs'))
    rows=[]
    for root in roots:
        files=[p for p in root.rglob('*') if p.is_file() and not p.is_symlink()]
        if files:rows.append((sum(p.stat().st_size for p in files),root,files))
    save(OUT/'disk/inactive_roslogs_top15.json',[dict(directory=str(r),bytes=n) for n,r,_ in sorted(rows,reverse=True)[:15]])
    destination=OUT/'disk/inactive_roslogs';destination.mkdir(exist_ok=True)
    for size,root,paths in rows:
        key=hashlib.sha256(str(root).encode()).hexdigest()[:20];receipt=destination/(key+'.json')
        if receipt.exists():
            if not __import__('json').loads(receipt.read_text()).get('completed'):raise RuntimeError('Incomplete log archive requires review '+str(receipt))
            continue
        files=[dict(file=str(p),member=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p)) for p in paths]
        archive=destination/(key+'.tar.gz');temporary=Path(str(archive)+'.new')
        with tarfile.open(temporary,'x:gz',compresslevel=3) as tar:
            for r in files:tar.add(r['file'],arcname=r['member'],recursive=False)
        with tarfile.open(temporary,'r:gz') as tar:
            if set(tar.getnames())!={r['member'] for r in files}:raise RuntimeError('Log archive inventory mismatch')
            for r in files:
                h=hashlib.sha256();n=0
                with tar.extractfile(r['member']) as stream:
                    for b in iter(lambda:stream.read(1<<20),b''):h.update(b);n+=len(b)
                if n!=r['bytes'] or h.hexdigest()!=r['sha256'] or sha(r['file'])!=r['sha256']:raise RuntimeError('Log archive member bytes differ')
        os.replace(temporary,archive)
        row=dict(root=str(root),files=files,archive=str(archive),archive_sha256=sha(archive),original_bytes=size,archive_bytes=archive.stat().st_size,unique_information_deleted=False,irreversible=False,completed=False)
        save(receipt,row)
        for r in files:
            p=Path(r['file'])
            if sha(p)!=r['sha256']:raise RuntimeError('Log changed before unlink')
            p.unlink()
        row.update(completed=True,wall_ns=time.time_ns());save(receipt,row)
        print('Exact ROS log archive',root,'saved MB',(size-archive.stat().st_size)/1e6,flush=True)

if __name__=='__main__':
    with allocation('lossless inactive private ROS logs'):run()
