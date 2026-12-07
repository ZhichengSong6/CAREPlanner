"""Tighter lossless encoding, retaining every closed anomaly floating frame."""
import shutil,struct,sys,zlib
from round26_common import *

ALLOWED={'c635rra010e1','c635rag010e1','c635ra025e1','c635ra015d1'}

def repack(source,target,rows):
    offsets={};new=[]
    if len({int(r['offset'])for r in rows})!=len(rows):raise RuntimeError('Repeated frame offset')
    with source.open('rb')as src,target.open('xb')as dst:
        for row in rows:
            old=src.tell()
            if old!=int(row['offset']):raise RuntimeError('Unindexed or unordered block')
            header=src.read(56)
            if len(header)!=56:raise RuntimeError('Truncated header')
            raw,n,base,base_sha=struct.unpack('<QQq32s',header)
            if not raw or not n or(base!=-1 and base not in offsets):raise RuntimeError('Invalid length or base')
            packed=src.read(n)
            if len(packed)!=n:raise RuntimeError('Truncated block')
            delta=zlib.decompress(packed)
            if len(delta)!=raw:raise RuntimeError('Decoded delta length differs')
            encoded=zlib.compress(delta,9);at=dst.tell();offsets[old]=at
            dst.write(struct.pack('<QQq32s',raw,len(encoded),-1 if base==-1 else offsets[base],base_sha));dst.write(encoded)
            new.append(dict(row,offset=at,previous_encoded_container_offset=old))
        if src.read(1):raise RuntimeError('Unindexed tail; no conversion allowed')
    return new

def run(tag):
    if tag not in ALLOWED:raise RuntimeError('Explicit closed map allowlist required')
    folder=R25/'windows'/tag
    if not(folder/'launch_return.json').exists():raise RuntimeError('Capture not closed')
    history=OUT/'raw_repacking_history'/tag
    if history.exists():raise RuntimeError('Never overwrite original encoding history')
    from round19_snapshots import blob,delta_blob
    names=['float_map.delta.json','float_map.retained.delta.index.jsonl',
           'float_map.retained.clouds.delta.index.jsonl','minimum_raw_manifest.json']
    immutable_evidence={str(p):sha(p)for p in folder.glob('*.json')if p.name not in names}
    history.mkdir(parents=True)
    for name in names:
        p=folder/name
        if p.exists():shutil.copyfile(p,history/name)
    manifest=folder/'minimum_raw_manifest.json'
    if manifest.exists():
        for row in json.loads(manifest.read_text())['files']:
            if sha(row['file'])!=row['sha256']:raise RuntimeError('Original retained manifest mismatch')
    jobs=[]
    for cloud in(False,True):
        source=folder/('float_map.retained.clouds.dblocks'if cloud else'float_map.retained.dblocks')
        index=folder/('float_map.retained.clouds.delta.index.jsonl'if cloud else'float_map.retained.delta.index.jsonl')
        rows=[json.loads(line)for line in index.open()];before=source.stat();old_sha=sha(source)
        target=source.with_name(source.stem+'.repack.dblocks')
        new=repack(source,target,rows);blob.cache_clear();delta_blob.cache_clear()
        for row in new:blob(str(target),int(row['offset']),row['sha256'])
        blob.cache_clear();delta_blob.cache_clear()
        if (source.stat().st_size,source.stat().st_mtime_ns)!=(before.st_size,before.st_mtime_ns)or sha(source)!=old_sha:
            raise RuntimeError('Closed source changed')
        jobs.append(dict(source=source,index=index,target=target,rows=new,old_sha=old_sha,old_bytes=before.st_size,new_sha=sha(target),new_bytes=target.stat().st_size))
    gain=sum(r['old_bytes']-r['new_bytes']for r in jobs)
    if gain<=0:raise RuntimeError('No storage benefit; original files retained')
    reports=[]
    for job in jobs:
        source=job['source'];os.replace(job['target'],source)
        index=job['index'];tmp=index.with_name(index.name+'.repack')
        tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in job['rows']));os.replace(tmp,index)
        reports.append(dict(original=str(source),original_sha256=job['old_sha'],original_bytes=job['old_bytes'],
            encoded=str(source),encoded_sha256=sha(source),encoded_bytes=source.stat().st_size,
            encoded_index=str(index),encoded_index_sha256=sha(index),frames=len(job['rows']),
            every_full_payload_sha256_equal=True,all_container_blocks_indexed=True))
    receipt=dict(tag=tag,files=reports,all_frames_retained=True,unread_frames_removed=0,
        original_indices_retained=True,unique_numerical_raw_deleted=False,bytes_released=gain,
        encoding='Same delta/keyframe layout, zlib9 instead of1; every original full floating payload SHA verified',
        previous_encoding_receipt=str(history/'float_map.delta.json'),
        previous_encoding_receipt_sha256=sha(history/'float_map.delta.json'),
        old_compressed_container_bytes_not_claimed_restorable=True,no_qualification_or_result_change=True)
    save(folder/'float_map.delta.json',receipt)
    if manifest.exists():
        value=json.loads(manifest.read_text())
        for row in value['files']:
            p=Path(row['file'])
            if p.name in names or p.name.endswith('.dblocks'):
                row.update(sha256=sha(p),bytes=p.stat().st_size)
        value.update(logical_bytes=sum(r['bytes']for r in value['files']),lossless_repacking_history=str(history))
        save(manifest,value)
    if any(sha(p)!=h for p,h in immutable_evidence.items()):raise RuntimeError('Original outcome evidence changed')
    save(history/'repacking_review.json',dict(passed=True,tag=tag,bytes_released=gain,
        unchanged_original_evidence=immutable_evidence,every_float_frame_sha_equal=True,
        original_native_indices_and_ZIP_unchanged=True,failed_qualification_not_changed=True,
        current_encoding_receipt_sha256=sha(folder/'float_map.delta.json')))
    print('Closed full-map repack PASS',tag,'released_MB',round(gain/1e6,3),flush=True)

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    from host_control import paused_GEN
    with paused_GEN('All-frame tighter encoding, no model/ray/experiment'):
        with allocation('Preserve closed full floating maps and original outcomes'):
            for tag in sys.argv[1:]:run(tag)
