"""Lossless, reversible, read-only hardlink consolidation inside runtime only.

Mutable logs/state and inodes with aliases outside the selected runtime tree
are excluded. Execution bits/ownership classes never get merged together.
No raw stream or evidence contents are dropped.
"""
import argparse,collections,stat,shutil
from common31 import *
BASE=ROOT/'.runtime_tmp'
EXT={'.pt','.pth','.stl','.STL','.dae','.obj','.zip','.npz','.a','.so'}
MIRROR_TEXT={'.py','.cpp','.h','.hpp','.yaml','.yml','.launch','.urdf','.world','.xml','.sh','.cmake','.msg','.srv'}
def closed_mirror_text(p,closed):
    try:r=p.relative_to(BASE)
    except ValueError:return False
    return(len(r.parts)>5 and r.parts[0]in closed and r.parts[1:4]==('baseline','fixed','runtime')and r.parts[4]in('src','scripts')and p.suffix in MIRROR_TEXT and '__pycache__'not in p.parts)
def candidate(p,s):
    if p.suffix in EXT or '.so.'in p.name:return True
    if s.st_mode&0o111:
        try:
            with p.open('rb')as f:return f.read(4)==b'\x7fELF'
        except OSError:return False
    return False
def dry(root=BASE,destination=None,fixture=False,closed_texts=False):
    root=Path(root).resolve();assert under(root,BASE)
    dest=Path(destination)if destination else OUT/'DK/hardlinks';dest.mkdir(parents=True,exist_ok=True)
    inodes=collections.defaultdict(list);metadata={};scanned=0
    for directory,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d!='.git'and not Path(directory,d).is_symlink()and(fixture or not under(Path(directory,d),TMP))]
        for name in files:
            p=Path(directory)/name
            try:s=p.lstat()
            except FileNotFoundError:continue
            if not stat.S_ISREG(s.st_mode):continue
            key=(s.st_dev,s.st_ino);inodes[key].append(p);metadata[key]=s;scanned+=1
    closed=set()
    if closed_texts:
        assert not fixture and root==BASE
        for p in(OUT/'smoke_retention').glob('c641*/completed.json'):
            if json.loads(p.read_text())['qualified']:closed.add(p.parent.name)
        for p in(OUT/'compression29').glob('c641*.json'):
            r=json.loads(p.read_text());result=OUT/'windows'/p.stem/'result.json'
            if r.get('status')=='completed'and result.exists():
                v=json.loads(result.read_text())
                if v.get('valid')and v.get('safety_pass'):closed.add(p.stem)
    size_groups=collections.defaultdict(list);excluded_external=0;eligible_closed_text_paths=0
    for key,paths in inodes.items():
        s=metadata[key]
        if s.st_nlink!=len(paths):excluded_external+=1;continue
        mirror=bool(closed_texts and all(closed_mirror_text(p,closed)for p in paths))
        if s.st_uid!=os.getuid()or(not fixture and not((s.st_size>=65536 and candidate(paths[0],s))or(s.st_size>=4096 and mirror))):continue
        if mirror:eligible_closed_text_paths+=len(paths)
        size_groups[(s.st_dev,s.st_size,stat.S_IMODE(s.st_mode)&~0o222,s.st_uid,s.st_gid)].append(key)
    groups=[]
    for group,keys in size_groups.items():
        if len(keys)<2:continue
        hashes=collections.defaultdict(list)
        for key in keys:hashes[sha(inodes[key][0])].append(key)
        for h,duplicates in hashes.items():
            if len(duplicates)<2:continue
            entries=[]
            for key in duplicates:
                s=metadata[key]
                for p in inodes[key]:entries.append(dict(path=str(p),dev=s.st_dev,inode=s.st_ino,size=s.st_size,mode=stat.S_IMODE(s.st_mode),uid=s.st_uid,gid=s.st_gid,atime_ns=s.st_atime_ns,mtime_ns=s.st_mtime_ns,nlink=s.st_nlink))
            canonical=entries[0]['path'];freed=sum(metadata[k].st_blocks*512 for k in duplicates[1:])
            groups.append(dict(sha256=h,size=group[1],readonly_mode=group[2],canonical=canonical,entries=entries,unique_inodes_before=len(duplicates),estimated_released_bytes=freed))
    value=dict(wall_ns=time.time_ns(),root=str(root),fixture=fixture,source_sha256=sha(__file__),scanned_regular_paths=scanned,excluded_external_alias_inodes=excluded_external,closed_texts=closed_texts,eligible_closed_text_paths=eligible_closed_text_paths,closed_deployment_tags=sorted(closed),groups=groups,estimated_released_bytes=sum(g['estimated_released_bytes']for g in groups),scope='Only exact content duplicates; immutable artifacts>=64KB plus optionally>=4KB source/config mirrors only inside already closed retained Round31 deployments. Active/unused deployments, mutable state/logs and current Round31 work excluded; every inode fully contained in runtime; all paths and original bytes retained, read-only, reversible.')
    save(dest/'plan.json',value);save(dest/'plan_SHA.json',dict(sha256=sha(dest/'plan.json')))
    print('HARDLINK_DRY',len(groups),value['estimated_released_bytes']/1e9,flush=True);return value
def apply(dest=None):
    dest=Path(dest)if dest else OUT/'DK/hardlinks';plan=json.loads((dest/'plan.json').read_text());assert sha(dest/'plan.json')==json.loads((dest/'plan_SHA.json').read_text())['sha256']
    if(dest/'applied.json').exists():raise RuntimeError('Dedup already applied; no replay')
    save(dest/'restoration_manifest.json',dict(plan_sha256=sha(dest/'plan.json'),groups=plan['groups'],restoration='Recreate each original inode group independently, restoring bytes, mode,mtime and original link topology; original inode numbers need not be reused.'))
    for number,g in enumerate(plan['groups']):
        seen=set()
        for r in g['entries']:
            p=Path(r['path']);assert under(p,Path(plan['root']))and not p.is_symlink();s=p.stat();assert(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(r['dev'],r['inode'],r['size'],r['mtime_ns'])
            if s.st_ino not in seen:assert sha(p)==g['sha256'];seen.add(s.st_ino)
        canonical=Path(g['canonical'])
        for r in g['entries']:
            p=Path(r['path'])
            if p.stat().st_ino==canonical.stat().st_ino:continue
            tmp=p.with_name(p.name+'.r31_hardlink_'+str(os.getpid()));os.link(canonical,tmp);os.replace(tmp,p)
        os.chmod(canonical,g['readonly_mode'])
        for r in g['entries']:
            p=Path(r['path']);assert p.stat().st_ino==canonical.stat().st_ino and sha(p)==g['sha256']and not(p.stat().st_mode&0o222)
        append(dest/'operations.jsonl',dict(group=number,wall_ns=time.time_ns(),sha256=g['sha256'],paths=[r['path']for r in g['entries']],new_inode=canonical.stat().st_ino))
    receipt=dict(wall_ns=time.time_ns(),qualified=True,groups=len(plan['groups']),estimated_released_bytes=plan['estimated_released_bytes'],restoration_manifest_sha256=sha(dest/'restoration_manifest.json'),all_paths_retained=True,all_bytes_verified=True,no_raw_contents_deleted=True)
    save(dest/'applied.json',receipt);print('HARDLINK_APPLIED',receipt['estimated_released_bytes']/1e9,flush=True);return receipt
def restore(dest=None):
    dest=Path(dest)if dest else OUT/'DK/hardlinks';m=json.loads((dest/'restoration_manifest.json').read_text())
    for g in m['groups']:
        original=collections.defaultdict(list)
        for r in g['entries']:original[(r['dev'],r['inode'])].append(r)
        # Keep an open source handle: canonical itself may be atomically replaced.
        with Path(g['canonical']).open('rb')as source:
            for rows in original.values():
                r=rows[0];first=Path(r['path']);tmp=first.with_name(first.name+'.r31_restore_'+str(os.getpid()));source.seek(0)
                with tmp.open('xb')as f:shutil.copyfileobj(source,f,4<<20)
                assert sha(tmp)==g['sha256'];os.chmod(tmp,r['mode']);os.utime(tmp,ns=(r['atime_ns'],r['mtime_ns']));os.replace(tmp,first)
                for r in rows[1:]:
                    p=Path(r['path']);q=p.with_name(p.name+'.r31_restore_'+str(os.getpid()));os.link(first,q);os.replace(q,p)
        for r in g['entries']:
            p=Path(r['path']);assert sha(p)==g['sha256']and stat.S_IMODE(p.stat().st_mode)==r['mode']and p.stat().st_mtime_ns==r['mtime_ns']
    save(dest/'restored.json',dict(qualified=True,wall_ns=time.time_ns(),bytes_modes_mtimes_and_link_topology_restored=True));print('HARDLINK_RESTORED',flush=True)
def test():
    base=TMP/('dedup_fixture_'+str(time.time_ns()));root=base/'runtime';root.mkdir(parents=True);dest=base/'evidence';data=b'IMMUTABLE_FIXTURE'*8192
    for n in('a.pt','b.pt','c.pt'):(root/n).write_bytes(data)
    os.link(root/'a.pt',root/'alias.pt');(root/'different.pt').write_bytes(b'different')
    original={str(p):(p.read_bytes(),stat.S_IMODE(p.stat().st_mode),p.stat().st_ino)for p in root.iterdir()};dry(root,dest,True);apply(dest)
    assert len({p.stat().st_ino for p in(root/'a.pt',root/'b.pt',root/'c.pt',root/'alias.pt')})==1
    restore(dest)
    for p,(data,mode,_)in original.items():assert Path(p).read_bytes()==data and stat.S_IMODE(Path(p).stat().st_mode)==mode
    assert(root/'a.pt').stat().st_ino==(root/'alias.pt').stat().st_ino
    assert len({(root/n).stat().st_ino for n in('a.pt','b.pt','c.pt')})==3
    save(OUT/'AUX/dedup_fixture.json',dict(qualified=True,wall_ns=time.time_ns(),source_sha256=sha(__file__),evidence=str(dest),apply_and_restore_tested=True));print('DEDUP_FIXTURE_PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['dry','apply','restore','test']);a=p.parse_args();{'dry':dry,'apply':apply,'restore':restore,'test':test}[a.action]()
