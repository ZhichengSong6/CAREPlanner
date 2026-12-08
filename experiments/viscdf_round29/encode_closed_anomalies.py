"""All-frame encoding of closed failed captures, without requalification.

Every container block must have exactly one original index entry. Unindexed
or truncated tails reject the entire conversion before any deletion. This
tool retains failed outcomes and original reviews; it never runs a task.
"""
import argparse, shutil, struct, sys
from round26_common import *

ALLOWED={'c636etp010e1','c636etp010e1retry1','c636ra002e2retry1'}

def inventory(source,index):
    rows=[json.loads(line)for line in index.read_text().splitlines()if line]
    by_offset={int(r['offset']):r for r in rows}
    if len(by_offset)!=len(rows):raise RuntimeError('Repeated index offset')
    offsets=[]
    with source.open('rb')as stream:
        while stream.tell()<source.stat().st_size:
            at=stream.tell();header=stream.read(16)
            if len(header)!=16:raise RuntimeError('Unindexed/truncated tail header')
            raw,packed=struct.unpack('<QQ',header)
            if at not in by_offset or raw<=0 or packed<=0:
                raise RuntimeError('Unindexed or invalid container block')
            if packed>source.stat().st_size-stream.tell():
                raise RuntimeError('Truncated tail body')
            stream.seek(packed,1);offsets.append(at)
    if set(offsets)!=set(by_offset):raise RuntimeError('Index does not cover complete container')
    if offsets!=[int(r['offset'])for r in rows]:raise RuntimeError('Index is not native container order')
    return rows

def run(tag):
    if tag not in ALLOWED:raise RuntimeError('Explicit closed anomaly allowlist required')
    folder=OUT/'windows'/tag
    if not(folder/'launch_return.json').exists():raise RuntimeError('Capture has not returned')
    prepared=json.loads((folder/'prepared.json').read_text())
    if not(folder/'host_census_ended.json').exists():raise RuntimeError('Host ownership has not ended')
    if (folder/'float_map.delta.json').exists():raise RuntimeError('Existing encoding requires separate review')
    # Native results, failed LOG, producer evidence, original indices and all
    # other files remain byte-identical. Only the two compressed containers
    # and, when present, the current raw inventory may be replaced.
    containers={folder/'float_map.lz4blocks',folder/'float_map.clouds.lz4blocks'}
    before={str(p.relative_to(folder)):dict(sha256=sha(p),bytes=p.stat().st_size)
            for p in folder.rglob('*')if p.is_file()and p not in containers}
    history=OUT/'raw_encoding_history'/tag
    history.mkdir(parents=True,exist_ok=True)
    if (history/'closed_original_inventory.json').exists():raise RuntimeError('Never overwrite original inventory')
    save(history/'closed_original_inventory.json',dict(tag=tag,files=before))
    original_manifest=folder/'minimum_raw_manifest.json'
    if original_manifest.exists():
        shutil.copyfile(original_manifest,history/original_manifest.name)
        for row in json.loads(original_manifest.read_text())['files']:
            if sha(row['file'])!=row['sha256']:raise RuntimeError('Original raw manifest mismatch')
    from round20_lossless_snapshots import encode
    from round19_snapshots import blob,delta_blob
    jobs=[]
    # Validate complete coverage of BOTH containers before encoding either.
    for cloud in (False,True):
        source=folder/('float_map.clouds.lz4blocks'if cloud else'float_map.lz4blocks')
        if not source.exists():continue
        index=folder/('float_map.clouds.jsonl'if cloud else'float_map.index.jsonl')
        rows=inventory(source,index)
        jobs.append((cloud,source,index,rows,source.stat(),sha(source)))
    if not jobs:raise RuntimeError('No original numerical containers')
    reports=[]
    for cloud,source,index,rows,stat,signature in jobs:
        target=folder/('float_map.retained.clouds.dblocks'if cloud else'float_map.retained.dblocks')
        target_index=folder/('float_map.retained.clouds.delta.index.jsonl'if cloud else'float_map.retained.delta.index.jsonl')
        if target.exists()or target_index.exists():raise RuntimeError('Unreviewed prior partial encoding')
        offsets=encode((blob(str(source),int(r['offset']),r['sha256'])for r in rows),target)
        if len(offsets)!=len(rows):raise RuntimeError('Missing encoded frame')
        delta_blob.cache_clear();blob.cache_clear()
        new=[]
        for row,offset in zip(rows,offsets):
            blob(str(target),offset,row['sha256'])
            new.append(dict(row,offset=offset,previous_container_offset=row['offset']))
        target_index.write_text(''.join(json.dumps(row,separators=(',',':'))+'\n'for row in new))
        reports.append(dict(original=str(source),original_sha256=signature,original_bytes=stat.st_size,
            original_index=str(index),original_index_sha256=sha(index),
            encoded=str(target),encoded_sha256=sha(target),encoded_bytes=target.stat().st_size,
            encoded_index=str(target_index),encoded_index_sha256=sha(target_index),frames=len(rows),
            every_full_payload_sha256_equal=True,all_container_blocks_indexed=True,
            unindexed_or_truncated_tail_bytes=0))
        blob.cache_clear();delta_blob.cache_clear()
    for _,source,_,_,stat,signature in jobs:
        now=source.stat()
        if (now.st_size,now.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns)or sha(source)!=signature:
            raise RuntimeError('Original changed; no deletion')
    for name,record in before.items():
        if sha(folder/name)!=record['sha256']:raise RuntimeError('Non-container evidence changed; no deletion')
    released=sum(r['original_bytes']-r['encoded_bytes']for r in reports)
    if released<=0:raise RuntimeError('No storage benefit; originals retained')
    receipt=dict(tag=tag,files=reports,all_frames_retained=True,unread_frames_removed=0,
        unique_numerical_raw_deleted=False,original_indices_retained=True,
        original_container_bytes_not_claimed_restorable=True,
        encoding='XOR previous full payload, zlib1, keyframe16; every decoded original SHA checked',
        bytes_released=released,original_manifest_history=str(history),
        qualification_unchanged=True,no_task_retry=True)
    save(folder/'float_map.delta.json',receipt)
    for _,source,_,_,_,_ in jobs:source.unlink()
    # Keep old SHA-bound reviews verbatim and make the encoding chain explicit.
    # Update only the current raw inventory, when such an inventory existed.
    if original_manifest.exists():
        value=json.loads(original_manifest.read_text())
        value['files']=[r for r in value['files']if Path(r['file'])not in containers]
        for report in reports:
            for key in ('encoded','encoded_index'):
                p=Path(report[key]);value['files'].append(dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size))
        p=folder/'float_map.delta.json';value['files'].append(dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size))
        value['logical_bytes']=sum(r['bytes']for r in value['files'])
        value['lossless_encoding_history']=str(history/'minimum_raw_manifest.json')
        save(original_manifest,value)
    unchanged={name:record['sha256']for name,record in before.items()if name!='minimum_raw_manifest.json'}
    if any(sha(folder/name)!=h for name,h in unchanged.items()):raise RuntimeError('Immutable evidence changed')
    review=dict(passed=True,tag=tag,bytes_released=released,all_float_frames_retained=True,
        original_container_blocks_covered=True,unchanged_evidence=unchanged,
        original_inventory_sha256=sha(history/'closed_original_inventory.json'),
        encoding_receipt_sha256=sha(folder/'float_map.delta.json'),
        failed_qualification_not_changed=True,no_stop_marker_or_review_modified=True,
        no_raw_ZIP_modified=True,no_task_or_model_execution=True)
    save(history/'closed_encoding_review.json',review)
    print(tag,'all-frame encoding PASS; released_GB',released/1e9,flush=True)

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    parser=argparse.ArgumentParser();parser.add_argument('tags',nargs='+');args=parser.parse_args()
    from host_control import paused_GEN
    with paused_GEN('Closed anomalous captures: verified all-frame encoding only'):
        with allocation('Preserve all failed-recording float frames and reviews'):
            for tag in args.tags:run(tag)
