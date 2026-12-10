"""One immutable static image per retained build, with original paths alive.

No hardlinks. Closed window copies become symlinks only after byte equality;
different per-window bytes stay private. Active builds, raw captures, maps,
models outside the closed static mirror and six diagnostic windows are untouched.
"""
import argparse
import collections
import gzip
import shutil
import stat
from common32 import *
from disk32 import DIAGNOSTICS


def same_static_file(source,target):
    source,target=Path(source),Path(target)
    if source.is_symlink()or target.is_symlink():return False
    a,b=source.stat(),target.stat()
    return (a.st_size,stat.S_IMODE(a.st_mode),a.st_uid,a.st_gid)==(b.st_size,stat.S_IMODE(b.st_mode),b.st_uid,b.st_gid)and sha(source)==sha(target)


def replace_copy(source,target,expected,root):
    source,target,root=Path(source),Path(target),Path(root)
    if not under(source.absolute(),root)or not under(target.resolve(),root):
        raise RuntimeError('Static image alias outside project')
    if source.is_symlink():
        if source.resolve()==target.resolve()and sha(source)==expected:return 0
        raise RuntimeError('Unexpected existing source alias')
    if not same_static_file(source,target)or sha(source)!=expected:
        raise RuntimeError('Static mirror differs; original copy kept '+str(source))
    before=source.stat();temporary=source.with_name(source.name+'.image32.'+str(os.getpid()))
    if temporary.exists()or temporary.is_symlink():raise RuntimeError('Unexpected pending alias')
    temporary.symlink_to(target)
    if sha(temporary)!=expected:
        temporary.unlink();raise RuntimeError('Alias target differs')
    os.replace(temporary,source)
    if not source.is_file()or sha(source)!=expected:
        raise RuntimeError('Post-alias verification failed')
    return before.st_blocks*512 if before.st_nlink==1 else 0


def closed(folder):
    if (folder/'launch_return.json').exists():
        return bool(json.loads((folder/'launch_return.json').read_text()).get('classification',{}).get('ended'))
    p=folder/'smoke_result.json'
    if p.exists():
        d=json.loads(p.read_text());return d.get('qualified')is True and d.get('checks',{}).get('child_completed')is True
    return False


def plan():
    destination=OUT/'DK/image_plan.json.gz'
    if destination.exists():raise RuntimeError('Image plan already frozen')
    known={sha(p):json.loads(p.read_text())for p in(OUT/'c').glob('native_*.json')}
    groups=collections.defaultdict(list);skipped=[]
    for rn in range(22,32):
        root=STUDY/('viscdf_round'+str(rn))
        for p in sorted((root/'windows').glob('*/prepared.json')):
            tag=p.parent.name
            if tag in DIAGNOSTICS:continue
            d=json.loads(p.read_text());build=d.get('native_manifest_sha256')
            if build not in known or not closed(p.parent):continue
            private=Path(d['folder'])
            if private!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Unexpected closed private runtime')
            runtime=private/'baseline/fixed/runtime'
            if runtime.is_dir():groups[build].append(dict(tag=tag,runtime=str(runtime),prepared=str(p),prepared_sha256=sha(p)))
    images=[];operations=[];private_variants=0;count=0
    for build,windows in sorted(groups.items()):
        base=Path(windows[0]['runtime']);index={};store=IMAGES/build
        for name in ('src','devel','scripts'):
            for p in sorted((base/name).rglob('*')):
                if p.is_symlink()or not p.is_file()or '__pycache__'in p.parts or p.suffix in ('.pyc','.log'):continue
                rel=p.relative_to(base).as_posix();s=p.stat()
                index[rel]=dict(source=str(p),sha256=sha(p),bytes=s.st_size,mode=stat.S_IMODE(s.st_mode),uid=s.st_uid,gid=s.st_gid,mtime_ns=s.st_mtime_ns)
        images.append(dict(build=build,store=str(store),files=index,windows=windows))
        for window in windows:
            runtime=Path(window['runtime'])
            for rel,item in index.items():
                p=runtime/rel
                if p.is_symlink()or not p.is_file():continue
                s=p.stat()
                if (s.st_size,stat.S_IMODE(s.st_mode),s.st_uid,s.st_gid)!=(item['bytes'],item['mode'],item['uid'],item['gid'])or sha(p)!=item['sha256']:
                    private_variants+=1;continue
                operations.append(dict(file=str(p),target=str(store/rel),sha256=item['sha256'],
                     build=build,tag=window['tag'],dev=s.st_dev,ino=s.st_ino,bytes=s.st_size,
                     allocated=s.st_blocks*512,nlink=s.st_nlink,mtime_ns=s.st_mtime_ns))
                count+=1
                if count%50000==0:print('IMAGE_PLAN_FILES',count,flush=True)
    aliases=collections.Counter((r['dev'],r['ino'])for r in operations);charged=set();freed=0
    for r in operations:
        k=(r['dev'],r['ino'])
        if k not in charged and aliases[k]==r['nlink']:freed+=r['allocated'];charged.add(k)
    added=sum(r['bytes']for image in images for r in image['files'].values())
    value=dict(wall_ns=time.time_ns(),images=images,operations=operations,
        private_variant_files_kept=private_variants,estimated_freed_before_new_store_bytes=freed,
        new_store_logical_bytes=added,expected_net_released_upper_bytes=freed-added,
        closed_windows=sum(len(x['windows'])for x in images),no_hardlinks=True,
        original_paths_and_SHA_preserved=True,diagnostic_windows_excluded=sorted(DIAGNOSTICS),
        all_active_builds_untouched=True,no_change_applied_yet=True)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb')as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=1)as f:
        f.write(json.dumps(value,separators=(',',':')).encode())
    save(OUT/'DK/image_plan_SHA.json',dict(file=str(destination),sha256=sha(destination),
         builds=len(images),closed_windows=value['closed_windows'],files=len(operations),
         expected_net_released_upper_bytes=value['expected_net_released_upper_bytes']))
    print('IMAGE_PLAN',len(images),'builds',value['closed_windows'],'windows',len(operations),'files','net_upper_GB',(freed-added)/1e9,flush=True)


def apply():
    from host_control import gz_processes
    if gz_processes():raise RuntimeError('Simulation active; do not share any mirror')
    p=OUT/'DK/image_plan.json.gz';assert sha(p)==json.loads((OUT/'DK/image_plan_SHA.json').read_text())['sha256']
    if (OUT/'DK/images_started.json').exists():raise RuntimeError('Do not repeat image application automatically')
    value=json.loads(gzip.decompress(p.read_bytes()))
    for image in value['images']:
        for window in image['windows']:
            q=Path(window['prepared'])
            if sha(q)!=window['prepared_sha256']or not closed(q.parent):raise RuntimeError('Closed-window evidence changed')
        store=Path(image['store'])
        for rel,row in image['files'].items():
            source=Path(row['source']);target=store/rel
            if sha(source)!=row['sha256']:raise RuntimeError('Image source changed')
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(source,target)
            if not same_static_file(source,target):raise RuntimeError('Canonical image copy differs')
        save(store/'image_manifest.json',dict(build=image['build'],files=image['files'],immutable=True))
    # A complete canonical store exists before replacing even the first copy.
    save(OUT/'DK/images_started.json',dict(wall_ns=time.time_ns(),plan_sha256=sha(p)))
    freed=0
    with (OUT/'DK/image_operations.jsonl').open('x') as ledger:
        for start in range(0,len(value['operations']),128):
            batch=value['operations'][start:start+128]
            for row in batch:
                source=Path(row['file']);s=source.lstat()
                if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(row['dev'],row['ino'],row['bytes'],row['mtime_ns']):
                    raise RuntimeError('Closed static copy changed before alias '+str(source))
                ledger.write(json.dumps(dict(**row,intent_wall_ns=time.time_ns()))+'\n')
            ledger.flush();os.fsync(ledger.fileno())
            for row in batch:
                freed+=replace_copy(row['file'],row['target'],row['sha256'],ROOT)
                ledger.write(json.dumps(dict(file=row['file'],committed_wall_ns=time.time_ns()))+'\n')
            ledger.flush();os.fsync(ledger.fileno())
    for row in value['operations']:
        if sha(row['file'])!=row['sha256']:raise RuntimeError('Final static alias differs')
    save(OUT/'DK/images_completed.json',dict(wall_ns=time.time_ns(),files=len(value['operations']),
         closed_windows=value['closed_windows'],builds=len(value['images']),
         gross_old_copy_allocated_released_bytes=freed,
         new_store_logical_bytes=value['new_store_logical_bytes'],
         original_file_SHA_preserved=True,hardlinks_created=0,
         after58_numerical_replay_required=True))
    print('CLOSED_IMAGES_SHARED',len(value['operations']),freed/1e9,'gross_GB',flush=True)


def share_new(tag):
    """Reuse one build image for a NEW, ended Round32 private mirror only."""
    from host_control import gz_processes
    if gz_processes():raise RuntimeError('Simulation active; no static sharing')
    if not tag.startswith('c642'):raise RuntimeError('New-round mirrors only')
    folder=OUT/'windows'/tag
    if not closed(folder):raise RuntimeError('New mirror is not closed')
    done=OUT/'DK/new_window_images'/(tag+'.json')
    if done.exists():return json.loads(done.read_text())
    prepared=json.loads((folder/'prepared.json').read_text())
    private=Path(prepared['folder'])
    if private!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Unexpected private root')
    runtime=private/'baseline/fixed/runtime';store=IMAGES/prepared['native_manifest_sha256']
    manifest=store/'image_manifest.json'
    if not manifest.exists():
        index={}
        for name in ('src','devel','scripts'):
            for p in sorted((runtime/name).rglob('*')):
                if p.is_symlink() or not p.is_file() or '__pycache__' in p.parts or p.suffix in ('.pyc','.log'):continue
                rel=p.relative_to(runtime).as_posix();s=p.stat();target=store/rel
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
                if not same_static_file(p,target):raise RuntimeError('New canonical bytes differ')
                index[rel]=dict(sha256=sha(p),bytes=s.st_size,mode=stat.S_IMODE(s.st_mode),uid=s.st_uid,gid=s.st_gid)
        save(manifest,dict(build=prepared['native_manifest_sha256'],files=index,immutable=True))
    data=json.loads(manifest.read_text())
    if data['build']!=prepared['native_manifest_sha256']:raise RuntimeError('Image/build mismatch')
    original={str(p):sha(p) for p in folder.glob('*.json')}
    rows=[];variants=0;released=0
    for rel,item in data['files'].items():
        source=runtime/rel;target=store/rel
        if not source.is_file() or source.is_symlink():continue
        if sha(target)!=item['sha256']:raise RuntimeError('Immutable image changed')
        if not same_static_file(source,target):variants+=1;continue
        rows.append(dict(file=str(source),target=str(target),sha256=item['sha256']))
    plan=OUT/'DK/new_window_images'/(tag+'.plan.json')
    save(plan,dict(tag=tag,prepared_sha256=sha(folder/'prepared.json'),rows=rows,
         canonical_manifest_sha256=sha(manifest),original_evidence=original))
    for row in rows:released+=replace_copy(row['file'],row['target'],row['sha256'],ROOT)
    if any(sha(p)!=h for p,h in original.items()):raise RuntimeError('Closed evidence changed')
    result=dict(tag=tag,qualified=True,plan_sha256=sha(plan),matched_files=len(rows),
         private_variants_retained=variants,gross_old_allocated_released_bytes=released,
         native_build_sha256=prepared['native_manifest_sha256'],hardlinks_created=0,
         original_paths_and_SHA_preserved=True,raw_capture_files_touched=False)
    save(done,result);print('NEW_WINDOW_IMAGE_SHARED',tag,len(rows),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','apply','new']);p.add_argument('tag',nargs='?');a=p.parse_args()
    share_new(a.tag) if a.action=='new' else (plan if a.action=='plan'else apply)()
