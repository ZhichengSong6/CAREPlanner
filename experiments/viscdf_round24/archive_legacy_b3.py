"""Lossless legacy invalid-B3/old-bench tree archives with per-file verification.

Keeps models, stop markers and aggregate reports at their original paths.
No XG/XD, F0 task, D1/D2, TB1/TB2 or current-window evidence is selected.
Legacy round17 calibration payloads are also stored losslessly; original
parameters, tables and aggregate reports remain directly readable.
"""
import hashlib,json,os,tarfile,time
from round24_common import *

def run():
    evidence=R23/'B3_binding/evidence.json'
    if len(json.loads(evidence.read_text())['rows'])!=3:raise RuntimeError('B3 controller binding evidence incomplete')
    roots=[R22/'B3'/c for c in ('fit','validation1','validation2','features','r1')]+[R22/'S3'/c for c in ('actual_v1','actual_v2','actual_frozen_flags')]+[STUDY/'612_round17/calibration'/c for c in ('R','R0')]
    directory_sizes=[]
    for scope in roots:
        if not scope.exists():continue
        for d in [scope,*[p for p in scope.iterdir() if p.is_dir()]]:
            directory_sizes.append(dict(path=str(d),logical_bytes=sum(p.stat().st_size for p in d.rglob('*') if p.is_file() and not p.is_symlink())))
    top=sorted(directory_sizes,key=lambda r:r['logical_bytes'],reverse=True)[:15]
    save(OUT/'disk/legacy_b3_top15.json',dict(directories=top))
    for r in top:print('LEGACY TOP15',round(r['logical_bytes']/1e9,6),r['path'],flush=True)
    dest=OUT/'disk/legacy_b3_archives';dest.mkdir(exist_ok=True)
    for root in roots:
        key=root.parent.name+'_'+root.name;manifest=dest/(key+'.json')
        if manifest.exists() and json.loads(manifest.read_text()).get('completed'):continue
        files=[]
        for p in root.rglob('*'):
            if p.is_file() and not p.is_symlink():files.append(dict(path=str(p),member=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p)))
        if not files:continue
        archive=dest/(key+'.tar.gz');temporary=Path(str(archive)+'.new')
        if archive.exists() or temporary.exists():raise RuntimeError('Prior archive needs explicit review '+str(archive))
        with tarfile.open(temporary,'x:gz',compresslevel=6,dereference=True) as tar:
            for r in files:tar.add(r['path'],arcname=r['member'],recursive=False)
        with tarfile.open(temporary,'r:gz') as tar:
            names={m.name for m in tar.getmembers()}
            if names!={r['member'] for r in files}:raise RuntimeError('Legacy archive member inventory differs')
            for r in files:
                stream=tar.extractfile(r['member']);h=hashlib.sha256();n=0
                for block in iter(lambda:stream.read(1<<20),b''):h.update(block);n+=len(block)
                if n!=r['bytes'] or h.hexdigest()!=r['sha256'] or sha(r['path'])!=r['sha256']:raise RuntimeError('Legacy archive bytes differ')
        os.replace(temporary,archive)
        def retain(r):
            p=Path(r['path']);name=p.name.lower()
            return p.suffix in ('.pt','.pth','.onnx') or 'stop' in name or 'table' in name or 'parameter' in name or name in ('assessment.json','summary.json','design.json','controller_fingerprint.json','controller_fingerprint_live.json')
        retired=[r for r in files if not retain(r)]
        row=dict(root=str(root),archive=str(archive),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,files=files,original_paths_removed=[r['path'] for r in retired],full_file_contents_SHA_verified=True,irreversible=False,unique_information_deleted=False,binding_evidence_sha256=sha(evidence),completed=False)
        save(manifest,row)
        for r in retired:
            p=Path(r['path'])
            if sha(p)!=r['sha256']:raise RuntimeError('Legacy source changed before unlink')
            p.unlink()
        for d in sorted((p for p in root.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
            try:d.rmdir()
            except OSError:pass
        row.update(completed=True,completed_wall_ns=time.time_ns());save(manifest,row)
        print('Legacy archive verified',key,'original logical MB',sum(r['bytes'] for r in files)/1e6,'archive MB',archive.stat().st_size/1e6,flush=True)

if __name__=='__main__':
    with allocation('lossless invalid B3 legacy data consolidation'):run()
