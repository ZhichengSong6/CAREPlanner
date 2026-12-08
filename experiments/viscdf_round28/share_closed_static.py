"""Preserve all failed-capture bytes; share only closed static deployment files.

No raw log, map, result, model weight or frozen actor tree is touched. Paths,
contents, permissions, owner and mtime remain identical, including failures.
"""
import stat,sys
from round26_common import *

ALLOWED={25:{'c635rra010e1','c635rag010e1','c635ra025e1','c635ra015d1','c635arg022e1'},
         26:{'c636rf010e1','c636ra002e2','c636ra002e2retry1','c636etp010e1',
             'c636etp010e1retry1','c636fl025e1','c636fl019e3'}}

def run(number,tag):
    if tag not in ALLOWED.get(number,set()):raise RuntimeError('Explicit closed-capture allowlist required')
    root=STUDY/('viscdf_round%d'%number);folder=root/'windows'/tag
    if (root/'online_stop.json').exists():raise RuntimeError('Safety stop remains untouched')
    if not(folder/'launch_return.json').exists():raise RuntimeError('No completed launcher receipt')
    private=Path(json.loads((folder/'prepared.json').read_text())['folder'])
    if private!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Wrong private runtime authority')
    runtime=private/'baseline/fixed/runtime'
    from host_control import process
    for p in Path('/proc').glob('[0-9]*'):
        row=process(int(p.name))
        if row and row['state']!='Z'and str(runtime)in row['cmdline']:raise RuntimeError('Runtime is active')
    receipt=OUT/'disk/closed_static_sharing'/('round%d_%s.json'%(number,tag))
    if receipt.exists():return json.loads(receipt.read_text())
    evidence={str(p):sha(p)for p in folder.glob('*.json')}
    store=OUT/'static_runtime_content';store.mkdir(exist_ok=True)
    rows=[];released=0
    for name in ('scripts','src','devel'):
        for source in sorted((runtime/name).rglob('*')):
            if source.is_symlink()or not source.is_file():continue
            if source.suffix in ('.pyc','.log','.pt','.pth','.onnx','.npy','.npz','.bin'):continue
            before=source.stat();h=sha(source);mode=stat.S_IMODE(before.st_mode)
            key='%o_%d_%d_%s'%(mode,before.st_uid,before.st_gid,h)
            target=store/key
            if target.exists()and target.stat().st_mtime_ns!=before.st_mtime_ns:
                target=store/(key+'_mtime'+str(before.st_mtime_ns))
            if not target.exists():os.link(source,target)
            current=source.stat();other=target.stat()
            if (current.st_ino,current.st_size,current.st_mtime_ns)!=(before.st_ino,before.st_size,before.st_mtime_ns):
                raise RuntimeError('Source changed during inactive-file review')
            if sha(target)!=h or(stat.S_IMODE(other.st_mode),other.st_uid,other.st_gid,other.st_mtime_ns)!=(mode,before.st_uid,before.st_gid,before.st_mtime_ns):
                raise RuntimeError('Content/metadata sharing mismatch')
            freed=0
            if (current.st_dev,current.st_ino)!=(other.st_dev,other.st_ino):
                tmp=source.with_name(source.name+'.static-share.'+str(os.getpid()))
                os.link(target,tmp);os.replace(tmp,source)
                freed=before.st_blocks*512 if before.st_nlink==1 else 0
            after=source.stat()
            if sha(source)!=h or(stat.S_IMODE(after.st_mode),after.st_uid,after.st_gid,after.st_mtime_ns)!=(mode,before.st_uid,before.st_gid,before.st_mtime_ns):
                raise RuntimeError('Private static content or metadata changed')
            rows.append(dict(file=str(source),canonical=str(target),sha256=h,mode=mode,
                uid=before.st_uid,gid=before.st_gid,mtime_ns=before.st_mtime_ns,
                bytes=before.st_size,released_allocated_bytes=freed))
            released+=freed
    if any(sha(path)!=h for path,h in evidence.items()):raise RuntimeError('Original capture evidence changed')
    result=dict(completed=True,round=number,tag=tag,files=rows,released_allocated_bytes=released,
        original_capture_evidence_sha256=evidence,all_paths_contents_permissions_owner_mtime_preserved=True,
        raw_journals_maps_models_untouched=True,no_payload_deleted=True,
        frozen_actor_tree_untouched=True,no_qualification_or_stop_change=True,
        scope='Only identical regular files in inactive private scripts/src/devel share immutable store inodes. No future writes/execution of these completed capture directories.')
    save(receipt,result)
    print('Closed static bytes preserved',tag,'freed_MB',round(released/1e6,3),flush=True)
    return result

if __name__=='__main__':
    from host_control import paused_GEN
    with paused_GEN('Share byte-identical closed private static files; retain all anomalous raw'):
        with allocation('Full-path byte/metadata-preserving closed static sharing'):
            for number in (25,26,27):
                for tag in sorted(ALLOWED[number]):run(number,tag)
