"""Share identical inactive normal-window static files without losing bytes.

All paths, contents and permissions remain. No raw journal, map, model weight,
frozen production tree or anomalous window is changed. The content store is
immutable; completed windows are never executed again.
"""
import stat,sys
from round26_common import *

def dedup(round_number,tag):
    from paper_bundle import root_for,PROTECTED25
    root=root_for(round_number);folder=root/'windows'/tag
    if not(folder/'paper_retirement.json').exists():raise RuntimeError('Verified normal paper retention required')
    if any((folder/n).exists()for n in('diagnostic_abort.json','recording_anomaly.json','postprocessing_failure.json'))or(root/'ST/marker_moves'/(tag+'.json')).exists():raise RuntimeError('Anomaly remains untouched')
    if round_number==25 and tag in PROTECTED25:raise RuntimeError('Protected old anomaly')
    result=json.loads((folder/'result.json').read_text());q=json.loads((folder/'record_qualification.json').read_text())
    if not result['valid']or not result['safety_pass']or not q['qualified']:raise RuntimeError('Qualified safe normal required')
    private=Path(json.loads((folder/'prepared.json').read_text())['folder'])
    if private!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Private runtime identity differs')
    runtime=private/'baseline/fixed/runtime'
    from host_control import process
    for path in Path('/proc').glob('[0-9]*'):
        p=process(int(path.name))
        if p and p['state']!='Z'and str(runtime)in p['cmdline']:raise RuntimeError('Runtime still active')
    receipt=OUT/'disk/static_runtime_dedup'/('round%d_%s.json'%(round_number,tag))
    if receipt.exists():return json.loads(receipt.read_text())
    store=OUT/'static_runtime_content';store.mkdir(exist_ok=True)
    rows=[];freed=0
    for name in('scripts','src','devel'):
        for source in sorted((runtime/name).rglob('*')):
            if source.is_symlink()or not source.is_file()or source.suffix in('.pyc','.log'):continue
            before=source.stat();h=sha(source);mode=stat.S_IMODE(before.st_mode)
            target=store/('%o_%d_%d_%s'%(mode,before.st_uid,before.st_gid,h))
            if not target.exists():os.link(source,target)
            if sha(target)!=h:raise RuntimeError('Immutable content store mismatch')
            shared=target.stat();current=source.stat()
            if(current.st_ino,current.st_size,current.st_mtime_ns)!=(before.st_ino,before.st_size,before.st_mtime_ns):raise RuntimeError('Inactive file changed')
            released=0
            if(current.st_dev,current.st_ino)!=(shared.st_dev,shared.st_ino):
                if stat.S_IMODE(shared.st_mode)!=mode or(shared.st_uid,shared.st_gid)!=(before.st_uid,before.st_gid):raise RuntimeError('File metadata differs')
                temporary=source.with_name(source.name+'.dedup.'+str(os.getpid()))
                os.link(target,temporary);os.replace(temporary,source)
                released=before.st_blocks*512 if before.st_nlink==1 else 0
            if sha(source)!=h or stat.S_IMODE(source.stat().st_mode)!=mode:raise RuntimeError('Shared file bytes/permissions changed')
            rows.append(dict(file=str(source),canonical=str(target),sha256=h,mode=mode,bytes=before.st_size,released_allocated_bytes=released))
            freed+=released
    value=dict(completed=True,round=round_number,tag=tag,files=rows,released_allocated_bytes=freed,
        original_paths_and_bytes_preserved=True,unique_payloads_deleted=False,raw_journals_touched=False,
        frozen_source_binary_weights_touched=False,scope='Only inactive already-paper-retired normal static scripts/src/devel. Identical bytes and permissions share immutable store inodes; no future execution or writes to completed runtimes.')
    save(receipt,value);print('Inactive static copies shared',tag,'freed_MB',round(freed/1e6,3),flush=True)
    return value

if __name__=='__main__':
    from host_control import paused_GEN
    with paused_GEN('Share verified identical inactive static runtime copies'):
        with allocation('Normal-only byte-preserving static deduplication'):dedup(int(sys.argv[1]),sys.argv[2])
