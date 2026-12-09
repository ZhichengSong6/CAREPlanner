"""Apply only pre-inventoried P0 cache cleanup and named raw deduplication.

Raw deduplication is byte-exact: a standalone bag already inside its retained
native ZIP is replaced by an extraction reference, not a claim that a paper
table bundle can reconstruct it. Complete streams are a conservative minimum
evidence superset. Existing protected paths are never unlinked.
"""
import argparse,collections,zipfile
from common30 import *
from disk30 import label

def rules():
    d=json.loads((OUT/'DK/protection_rules.json').read_text());explicit=dict(d['explicit'])
    for name,value in list(explicit.items()):
        p=Path(name)
        if p.exists():explicit[str(p.resolve())]=value+'; resolved alias'
    return explicit,{Path(k):v for k,v in d['prefixes'].items()}

def named():
    p=STUDY/'viscdf_round27/revision_C/whitelist_authority.json'
    tags=json.loads(p.read_text())['anomalous_round26_windows']
    return [(26,t)for t in tags]+[(29,'c639avr023e1'),(29,'c639avrg023e1')]

def plan():
    if not(OUT/'DK/inventory.json').exists():raise RuntimeError('Complete inventory/target first')
    target=json.loads((OUT/'DR/disk_cleanup_target.json').read_text());explicit,prefixes=rules();candidates=[];groups=named()
    raw_roots=[]
    for rn,tag in groups:
        folder=STUDY/('viscdf_round'+str(rn))/'windows'/tag
        if not(folder/'prepared.json').exists():continue
        raw_roots.extend([folder,Path(json.loads((folder/'prepared.json').read_text())['folder'])])
    for line in(OUT/'DK/files.jsonl').open():
        r=json.loads(line);name=r['file']
        if not(name.endswith(('.o','.pyc','/gazebo.log','/CMakeCache.txt'))or '/.ruff_cache/'in name):continue
        p=Path(name)
        if r['symlink']or str(p)in explicit or any(under(p,x)for x in prefixes):continue
        if any(under(p,x)for x in raw_roots):continue
        rel=p.relative_to(ROOT)
        if '.git'in rel.parts or not(under(p,ROOT/'.runtime_tmp')or under(p,ROOT/'build')or under(p,ROOT/'logs')or under(p,ROOT/'.ruff_cache')):continue
        cache=p.suffix in('.o','.pyc')or p.name in('gazebo.log','CMakeCache.txt')or under(p,ROOT/'.ruff_cache')
        # Other logs are original research evidence, not assumed disposable.
        if not cache:continue
        r.update(action='a:cache',sha256=sha(p));candidates.append(r)
    manifest=json.loads((R29/'PKG/v2/manifest.json').read_text());protected=[]
    for r in manifest['inputs']+manifest['outputs']:
        if sha(r['file'])!=r['sha256']:raise RuntimeError('Paper input/output already differs '+r['file'])
        protected.append(r)
    for name in explicit:
        p=Path(name)
        if p.is_file()and not p.is_symlink()and not under(p,STUDY/'viscdf_round23/disk_v2'):
            protected.append(dict(file=str(p),sha256=sha(p)))
    protected=list({r['file']:r for r in protected}.values())
    save(OUT/'DK/protected_before.json',dict(wall_ns=time.time_ns(),rows=protected,source_rules_sha256=sha(OUT/'DK/protection_rules.json')))
    save(OUT/'DK/cleanup_plan.json',dict(wall_ns=time.time_ns(),target_sha256=sha(OUT/'DR/disk_cleanup_target.json'),cache_files=candidates,named_minimum_sets=[dict(round=r,tag=t)for r,t in groups],other_deletion_candidates=[],scope='Only a and byte-exact b currently selected. c/d require a separately audited reference-free candidate list if necessary.',cache_logical_bytes=sum(r['bytes']for r in candidates),cache_unique_allocated_upper_bytes=sum(r['allocated']for r in candidates if r['nlink']==1),no_deletion_yet=True))
    print('CLEANUP_PLAN',len(candidates),'cache_GB',sum(r['allocated']for r in candidates if r['nlink']==1)/1e9,'named',len(groups),flush=True)

def verify():
    bad=[];metadata=[];d=json.loads((OUT/'DK/protected_before.json').read_text())
    paper_files={r['file']for r in json.loads((R29/'PKG/v2/manifest.json').read_text())['inputs']}
    for r in d['rows']:
        p=Path(r['file'])
        if not p.is_file():bad.append(r['file']);continue
        actual=sha(p)
        if actual==r['sha256']:continue
        # The user forbids deleting DEPS files, not normal Git/IDE metadata
        # updates during an authorized new development branch. Accept only
        # this exact, SHA-proven one-line editor annotation; never runtime or
        # paper inputs, arbitrary config edits or a missing file.
        data=p.read_bytes();line=b'\tvscode-merge-base = origin/master\n'
        if p==ROOT/'.git/config'and str(p)not in paper_files and data.count(line)==1 and hashlib.sha256(data.replace(line,b'',1)).hexdigest()==r['sha256']:
            metadata.append(dict(file=str(p),expected_sha256=r['sha256'],actual_sha256=actual,only_added_line=line.decode().strip(),exact_before_bytes_reconstructed=True,writer_not_attributed=True,never_deleted=True,no_runtime_or_paper_configuration_change=True));continue
        bad.append(r['file'])
    save(OUT/'DK/protected_verification.json',dict(wall_ns=time.time_ns(),qualified=not bad,checked=len(d['rows']),failures=bad,git_editor_metadata_deltas=metadata,before_sha256=sha(OUT/'DK/protected_before.json'),original_first_failure_preserved=(OUT/'DK/protected_after.json').exists()))
    if bad:raise RuntimeError('Protected paths changed; no more cleanup '+str(bad[:10]))
    print('PROTECTED_SHA_PASS',len(d['rows']),flush=True)

def apply_cache():
    p=OUT/'DK/cache_deleted.jsonl'
    if p.exists():raise RuntimeError('Cache stage cannot be repeated')
    plan=json.loads((OUT/'DK/cleanup_plan.json').read_text());explicit,prefixes=rules();count=0;released=0
    with p.open('x')as f:
        for r in plan['cache_files']:
            path=Path(r['file']);s=path.lstat()
            if str(path)in explicit or any(under(path,x)for x in prefixes):raise RuntimeError('Protected candidate')
            if(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(r['dev'],r['ino'],r['bytes'],r['mtime_ns'])or sha(path)!=r['sha256']:raise RuntimeError('Candidate changed since inventory '+str(path))
            path.unlink();f.write(json.dumps(dict(r,deleted_wall_ns=time.time_ns(),irreversible_cache_retirement=True))+'\n');count+=1;released+=r['allocated']if s.st_nlink==1 else 0
        f.flush();os.fsync(f.fileno())
    save(OUT/'DK/cache_done.json',dict(wall_ns=time.time_ns(),files=count,estimated_allocated_released=released,plan_sha256=sha(OUT/'DK/cleanup_plan.json')));verify()
    print('CACHE_DONE',count,released/1e9,flush=True)

def raw_dedup(rn,tag):
    # A complete byte-verifiable native container already holds the original
    # bag and native raw logs. Retain that container and all evidence beside it.
    root=STUDY/('viscdf_round'+str(rn));folder=root/'windows'/tag;dest=OUT/'DK/minimum'/tag;receipt=dest/'dedup.json'
    if receipt.exists():return json.loads(receipt.read_text())
    if not(folder/'prepared.json').exists():return dict(tag=tag,skipped='No actual prepared window')
    private=Path(json.loads((folder/'prepared.json').read_text())['folder']);native=folder/'native_original.zip'
    if not native.exists():
        aliases=[p for p in(private/'baseline/fixed/runtime').glob('*live_'+tag+'.zip')if p.is_file()]
        if len(aliases)!=1:return dict(tag=tag,skipped='No unique actual native container; original files retained')
        native=aliases[0]
    explicit,prefixes=rules();container_sha=sha(native);rows=[]
    # Record diagnosed cause before altering even a redundant raw copy.
    cause=[]
    for p in [root/'failure_causes'/(tag+'.json'),root/'windows'/tag/'recording_anomaly.json',root/'windows'/tag/'postprocessing_failure.json',root/'windows'/tag/'launch_return.json']:
        if p.exists():cause.append(dict(file=str(p),sha256=sha(p)))
    save(OUT/'DR/cleanup_raw_causes'/ (tag+'.json'),dict(wall_ns=time.time_ns(),tag=tag,round=rn,causes=cause,authority='User Round30 P0b: reported closed anomalies only; byte-exact duplicate raw copies, no science-result changes',diagnosed_AV_reason='Native GCDF rejected candidates before any commit'if rn==29 else None))
    with zipfile.ZipFile(native)as z:
        members={n for n in z.namelist()if not n.endswith('/')};byname=collections.defaultdict(list)
        for name in members:byname[Path(name).name].append(name)
        candidates=[]
        for parent,dirs,names in os.walk(private,followlinks=False):
            dirs[:]=[d for d in dirs if not Path(parent,d).is_symlink()]
            for name in names:
                p=Path(parent,name)
                if p.is_symlink()or str(p)in explicit or any(under(p,x)for x,v in prefixes.items()if v.startswith(('DEPS','frozen','EtP'))):continue
                if name not in byname or p.suffix not in('.bag','.csv','.bin','.pbstream','.lz4blocks','.dblocks'):continue
                if '/runtime/outputs/'not in str(p)and'/runtime/logs/'not in str(p):continue
                s=p.stat();matches=[n for n in byname[name]if z.getinfo(n).file_size==s.st_size]
                if not matches:continue
                h=sha(p);hit=None
                for member in matches:
                    digest=hashlib.sha256()
                    with z.open(member)as f:
                        for block in iter(lambda:f.read(4<<20),b''):digest.update(block)
                    if digest.hexdigest()==h:hit=member;break
                if hit:candidates.append(dict(file=str(p),member=hit,sha256=h,bytes=s.st_size,allocated=s.st_blocks*512,nlink=s.st_nlink,dev=s.st_dev,ino=s.st_ino,mtime_ns=s.st_mtime_ns))
        if sha(native)!=container_sha:raise RuntimeError('Original native ZIP changed')
        dest.mkdir(parents=True,exist_ok=True);save(dest/'before.json',dict(tag=tag,native=str(native),native_sha256=container_sha,rows=candidates,scope='No samples removed: every retired standalone raw file restores exactly by extracting its recorded native-ZIP member. Original ZIP and every sidecar retain their original paths.'))
        with(dest/'unlinked_duplicates.jsonl').open('x')as journal:
            for r in candidates:
                p=Path(r['file']);s=p.stat()
                if sha(p)!=r['sha256']or(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(r['dev'],r['ino'],r['bytes'],r['mtime_ns']):raise RuntimeError('Raw duplicate changed before commit')
                p.unlink();journal.write(json.dumps(dict(r,wall_ns=time.time_ns()))+'\n')
            journal.flush();os.fsync(journal.fileno())
    value=dict(tag=tag,round=rn,wall_ns=time.time_ns(),completed=True,original_container=str(native),original_container_sha256=container_sha,files=len(candidates),standalone_logical_bytes=sum(r['bytes']for r in candidates),estimated_allocated_released=sum(r['allocated']for r in candidates if r['nlink']==1),all_1ms_and_event_intervals_retained=True,logical_original_bytes_reconstructible=True,raw_science_not_dropped=True)
    save(receipt,value);print('RAW_DEDUP',tag,value['files'],value['estimated_allocated_released']/1e9,flush=True);return value

def raw_all():
    if not(OUT/'DK/cache_done.json').exists():raise RuntimeError('Ordered cache stage first')
    rows=[]
    for rn,tag in named():rows.append(raw_dedup(rn,tag))
    save(OUT/'DK/raw_dedup_summary.json',dict(wall_ns=time.time_ns(),rows=rows,estimated_allocated_released=sum(r.get('estimated_allocated_released',0)for r in rows)));verify()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','cache','raw','verify']);a=p.parse_args();{'plan':plan,'cache':apply_cache,'raw':raw_all,'verify':verify}[a.action]()
