"""User Round27 revision C: inventory first, then exact logged retirement.

Never follows a directory symlink or edits anything outside the project.
Static retained paths are checked byte-for-byte. The resident disk monitor's
append-only journals are checked by their original prefix, since monitoring
must remain alive; rotating live status is declared separately, never frozen.
"""
import argparse,collections,hashlib,json,os,re,stat,time,zipfile
from pathlib import Path
from round26_common import ROOT,OUT,STUDY,R22,R23,R24,R25,F0_SOURCE,FROZEN_AVX,DISK,save,sha
from revision_a import verify_frozen

NEW=STUDY/'viscdf_round27'
DR=NEW/'revision_C'
MANAGED=[ROOT/'outputs',ROOT/'.runtime_tmp',ROOT/'logs',ROOT/'bags',ROOT/'src/care_visibility_cdf/checkpoints']
TEXT={'.json','.csv','.txt','.md','.sha256'}
CODE={'.py','.sh','.cpp','.cc','.c','.h','.hpp','.cmake','.xml','.yaml','.yml','.launch','.urdf','.world','.sdf','.cfg'}

def under(p,base):return p==base or base in p.parents
def walk(base):
    for parent,dirs,names in os.walk(str(base),followlinks=False):
        dirs[:]=[d for d in dirs if not Path(parent,d).is_symlink()]
        for name in names:yield Path(parent,name)

def export_cores():
    counts=[]
    for rn in range(22,27):
        root=STUDY/('viscdf_round'+str(rn));rows=[]
        for folder in sorted((root/'windows').glob('*')):
            if not folder.is_dir()or not(folder/'prepared.json').exists():continue
            tag=folder.name;rp=folder/'result.json';cp=folder/'launch_classification.json'
            rows.append(dict(tag=tag,result=json.loads(rp.read_text())if rp.exists()else None,
                launch=json.loads(cp.read_text())if cp.exists()else None))
            existing=OUT/'paper_windows'/('round'+str(rn))/(tag+'.zip')
            if existing.exists():continue
            target=DR/'historical_cores'/('round'+str(rn))/(tag+'.zip')
            if target.exists():continue
            members={}
            for p in folder.glob('*.json'):
                if p.stat().st_size<8_000_000:members['window/'+p.name]=p
            for name in('physical_distances.npz','physics.bin','initial_native_state.npy','arm_events.jsonl'):
                p=folder/name
                if p.exists():members['window/'+name]=p
            for dirname in('command_audit','viscdf_audit','sensor_write_audit'):
                for p in(folder/dirname).glob('*'):
                    if p.is_file()and not p.is_symlink():members['window/'+dirname+'/'+p.name]=p
            for p in(root/'VisCDF_online'/tag).glob('*.json'):members['optics/'+p.name]=p
            for p in(root/'windows/timing'/tag).glob('*'):
                if p.is_file():members['timing/'+p.name]=p
            target.parent.mkdir(parents=True,exist_ok=True)
            # A core may refer to separately protected paper inputs; never
            # include the multi-GB old native ZIP just to duplicate its hash.
            def write(items):
                with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
                    index=[]
                    for name,p in sorted(items.items()):
                        z.write(p,name);index.append(dict(name=name,source=str(p),sha256=sha(p),bytes=p.stat().st_size))
                    z.writestr('manifest.json',json.dumps(dict(round=rn,tag=tag,members=index,
                        scope='Historical core plus original1055/current paper inputs; not a replacement claim for unavailable historical fields or full raw replay.'),indent=2))
            write(members)
            if target.stat().st_size>50_000_000:
                attachment=target.with_name(tag+'.audit.zip')
                extra={k:v for k,v in members.items()if '/viscdf_audit/'in k or '/sensor_write_audit/'in k}
                with zipfile.ZipFile(attachment,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
                    for k,p in sorted(extra.items()):z.write(p,k)
                write({k:v for k,v in members.items()if k not in extra})
            if target.stat().st_size>50_000_000:raise RuntimeError('Historical core exceeds50MB: '+tag)
            with zipfile.ZipFile(target)as z:
                d=json.loads(z.read('manifest.json'))
                if any(hashlib.sha256(z.read(r['name'])).hexdigest()!=r['sha256']for r in d['members']):raise RuntimeError('Core member verification failed')
            counts.append(dict(round=rn,tag=tag,core=str(target),bytes=target.stat().st_size,sha256=sha(target)))
        save(DR/'window_summaries'/('round%d.json'%rn),dict(round=rn,windows=rows))
    save(DR/'historical_core_inventory.json',dict(new_cores=counts))
    print('Historical cores and per-round summaries exported',len(counts),flush=True)

def retain_rules():
    old=json.loads((NEW/'disk/deletion_plan.json').read_text())['protected_inputs'][:1055]
    current=json.loads((OUT/'PKG/v0/manifest.json').read_text())
    old_paths={r['file']for r in old};current_paths={r['file']for r in current['inputs']}
    if not old_paths<=current_paths:raise RuntimeError('Original1055 paper inputs are not a subset of current replay')
    explicit={r['file']:'c:paper input'for r in current['inputs']+old}
    f=verify_frozen()
    for r in f['generator_sources']+[v for scene in f['scene_assets']for v in scene['files']]:explicit[r['file']]='d:GEN source/scene/path witness'
    prefixes={NEW:'i:this round',ROOT/'src/care_visibility_cdf/data':'h:V1 training data <=10GB',
        ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k':'b:V1',
        F0_SOURCE.parent:'a:live frozen baseline dependencies',FROZEN_AVX.parent:'a:four frozen builds',
        OUT/'PKG/v0':'c:paper tables',OUT/'paper_windows':'e:existing core packets',
        OUT/'private_diagnostics':'e:separate audit attachments',OUT/'HOST':'e:round26 host evidence',
        OUT/'STAT':'e:registered statistics',OUT/'windows/timing':'e:RTF clocks',DISK:'a/e:resident disk supervision'}
    selected=json.loads((OUT/'ETP/active_build.json').read_text());manifest=Path(selected['manifest']);e=json.loads(manifest.read_text())
    prefixes[Path(e['source_tree']).parent]='a:current EtP build'
    explicit[str(manifest)]='a:current EtP manifest'
    for r in e['binaries'].values():explicit[r['file']]='a:EtP binary'
    explicit[e['EtP_geometry_library']['file']]='b:O3 geometry'
    for rel in('.runtime_tmp/libc618_contact_journal.so','.runtime_tmp/viscdf_round22/libround22_physics.so',
        '.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so',
        '.runtime_tmp/viscdf_round23/libstock_output_gate.so','.runtime_tmp/viscdf_round25/libstock_output_gate.so',
        '.runtime_tmp/viscdf_round26/libstock_output_gate.so'):
        explicit[str(ROOT/rel)]='a:active observer/controller dependency'
    anomalies=[]
    for folder in(OUT/'windows').glob('*'):
        if not folder.is_dir()or not(folder/'prepared.json').exists():continue
        bad=any((folder/n).exists()for n in('recording_anomaly.json','protected_raw_retention.json','partial_review.json','diagnostic_abort.json','postprocessing_failure.json','prearm_independent_review.json'))
        ret=folder/'launch_return.json'
        if ret.exists()and json.loads(ret.read_text()).get('error'):bad=True
        rp=folder/'result.json';qp=folder/'record_qualification.json'
        if rp.exists()and not json.loads(rp.read_text()).get('valid',False):bad=True
        if qp.exists()and not json.loads(qp.read_text()).get('qualified',False):bad=True
        if folder.name in('c636ra002e2retry1','c636fl025e1','c636rg019e1','c636etp010e1','c636etp010e1retry1'):bad=True
        if bad:
            private=Path(json.loads((folder/'prepared.json').read_text())['folder'])
            for p in(folder,private,OUT/'contacts'/folder.name):prefixes[p]='f:round26 full anomalous raw'
            anomalies.append(folder.name)
    save(DR/'whitelist_authority.json',dict(original_paper_inputs=1055,current_paper_inputs=len(current_paths),additional_paper_inputs=sorted(current_paths-old_paths),
        explicit=explicit,prefixes={str(k):v for k,v in prefixes.items()},anomalous_round26_windows=anomalies,
        V1_training_directory_bytes=sum(p.stat().st_size for p in walk(ROOT/'src/care_visibility_cdf/data')if not p.is_symlink()),
        training_action='Retain entire7.83GB directory; no regeneration/deletion.',outside_project_forbidden=True,git_objects_forbidden=True))
    return explicit,prefixes

def classification(p,explicit,prefixes):
    if '.git'in p.relative_to(ROOT).parts:return 'a:git repository/history'
    if str(p)in explicit:return explicit[str(p)]
    for root,label in prefixes.items():
        if under(p,root):return label
    if not any(under(p,b)for b in MANAGED):return 'a:repository code/current dependencies'
    # Retain source/configuration and small report/metric/SHA text. Exclude
    # abandoned TB numerical checkpoint records from this text-only rule.
    if p.suffix in CODE:return 'a/b:source and configuration'
    checkpoint_data=any(x in str(p)for x in('/TB_D2/filled/trials/','/GEN_versions/v1_native50/pairings/15_'))
    if p.suffix in TEXT and p.lstat().st_size<=2_000_000 and not checkpoint_data:return 'g:report/metrics/identity text'
    if p.suffix in TEXT and any(k in p.name.lower()for k in('manifest','sha256','summary','metrics','report','stop','fingerprint')):return 'g:report/metrics/SHA text'
    if any(k in p.name for k in('host_census','supervisor','task_clock','clock_pairs'))and under(p,OUT):return 'e:round26 supervision/RTF'
    return 'DELETE'

def order(p):
    s=str(p)
    if any(v in s for v in('/logs/','_ros_logs/','/__pycache__/','/cache/'))or p.suffix in('.log','.pyc'):return 1
    if re.search(r'/viscdf_round(22|23|24|25)/windows/',s)or re.search(r'/.runtime_tmp/c63[2345]',s):return 2
    if any(v in s for v in('/checkpoints/','/datasets/','/data/')):return 3
    if re.search(r'/(TB\d*|TB_D2|B3|S3_native|CF_M|CF_S)/',s):return 4
    if'/GEN_versions/'in s or'/GEN/15/'in s:return 5
    return 6

def dynamic_kind(p):
    if under(p,DISK):
        if p.name in('every_2s.jsonl','whole_scans.jsonl','quick_scans.jsonl'):return 'append_only_monitor'
        if p.name in('live.json','whole_latest.json','quick_latest.json'):return 'rotating_monitor_status'
    return None

def hash_file(p,size=None):
    h=hashlib.sha256()
    with p.open('rb')as f:
        remaining=size
        while remaining is None or remaining>0:
            b=f.read(4<<20 if remaining is None else min(4<<20,remaining))
            if not b:break
            h.update(b)
            if remaining is not None:remaining-=len(b)
    if remaining not in(None,0):raise RuntimeError('Truncated retained prefix')
    return h.hexdigest()

def plan():
    if(DR/'file_plan.jsonl').exists():raise RuntimeError('Inventory is immutable; do not silently replace it')
    export_cores();explicit,prefixes=retain_rules();cache={};inodes={};tops={};counts=collections.Counter();total=0;remove=0
    target=DR/'file_plan.jsonl';top_out=DR/'top_directories.json';began=time.monotonic()
    with target.open('x')as out:
        for p in walk(ROOT):
            if under(p,DR):continue # New evidence is always retained and grows during inventory.
            label=classification(p,explicit,prefixes);s=p.lstat();key=(s.st_dev,s.st_ino)
            if not(stat.S_ISREG(s.st_mode)or stat.S_ISLNK(s.st_mode)):continue
            dyn=dynamic_kind(p);cachekey=key+(s.st_size,s.st_mtime_ns)
            if p.is_symlink():digest=hashlib.sha256(os.readlink(p).encode()).hexdigest();link=True
            elif dyn=='rotating_monitor_status':digest=None;link=False
            else:
                if cachekey not in cache:cache[cachekey]=hash_file(p,s.st_size)
                digest=cache[cachekey];link=False
            row=dict(file=str(p),label=label,delete_order=order(p)if label=='DELETE'else None,sha256=digest,bytes=s.st_size,allocated_bytes=s.st_blocks*512,dev=s.st_dev,ino=s.st_ino,nlink=s.st_nlink,symlink=link,dynamic=dyn)
            out.write(json.dumps(row)+'\n');counts[label]+=1
            k=str(p.relative_to(ROOT).parts[0]);top=tops.setdefault(k,dict(path=str(ROOT/k),allocated_file_bytes=0,keep_files=0,delete_files=0,labels=collections.Counter()))
            top['delete_files'if label=='DELETE'else'keep_files']+=1;top['labels'][label]+=1
            state=inodes.setdefault(key,dict(allocated=s.st_blocks*512,paths=0,delete=0,nlink=s.st_nlink,top=k))
            state['paths']+=1;state['delete']+=int(label=='DELETE')
        out.flush();os.fsync(out.fileno())
    for v in inodes.values():
        total+=v['allocated'];tops[v['top']]['allocated_file_bytes']+=v['allocated']
        if v['delete']==v['nlink']:remove+=v['allocated']
    save(top_out,dict(rows=list(tops.values()),note='Single global inode census: file allocated blocks assigned once; directory blocks and concurrent monitoring growth are reported through project scanner separately. Mixed directories retain only white-listed files.'))
    save(DR/'inventory.json',dict(wall_ns=time.time_ns(),duration_s=time.monotonic()-began,file_plan_sha256=sha(target),top_directories_sha256=sha(top_out),files_by_label=dict(counts),unique_file_allocated_bytes=total,expected_released_allocated_bytes=remove,expected_remaining_file_allocated_bytes=total-remove,deleted=False))
    print('INVENTORY COMPLETE',dict(files=sum(counts.values()),delete_files=counts['DELETE'],release_GB=remove/1e9,remaining_file_GB=(total-remove)/1e9),flush=True)

def apply():
    if(DR/'deletion_complete.json').exists():raise RuntimeError('Never repeat completed white-list retirement')
    inv=json.loads((DR/'inventory.json').read_text())
    if sha(DR/'file_plan.jsonl')!=inv['file_plan_sha256']:raise RuntimeError('Deletion plan changed')
    save(DR/'deletion_begin.json',dict(wall_ns=time.time_ns(),file_plan_sha256=inv['file_plan_sha256'],authority='Explicit user Round27 revision C; irreversible.'))
    deleted=collections.Counter();sizes=collections.Counter()
    with(DR/'deleted.jsonl').open('x')as log:
        for stage in range(1,7):
            for line in(DR/'file_plan.jsonl').open():
                row=json.loads(line)
                if row['delete_order']!=stage:continue
                p=Path(row['file'])
                if not under(p,ROOT)or'.git'in p.relative_to(ROOT).parts:raise RuntimeError('Deletion escaped user scope')
                s=p.lstat()
                if(s.st_dev,s.st_ino,s.st_size)!=(row['dev'],row['ino'],row['bytes']):raise RuntimeError('File changed before retirement '+str(p))
                actual=hashlib.sha256(os.readlink(p).encode()).hexdigest()if row['symlink']else hash_file(p)
                if actual!=row['sha256']:raise RuntimeError('File bytes changed before retirement '+str(p))
                p.unlink();log.write(json.dumps(dict(row,deleted_wall_ns=time.time_ns()))+'\n');deleted[stage]+=1;sizes[stage]+=row['bytes']
            log.flush();os.fsync(log.fileno());print('Deleted stage',stage,deleted[stage],'files',flush=True)
    save(DR/'deletion_complete.json',dict(wall_ns=time.time_ns(),files_by_stage=dict(deleted),logical_bytes_by_stage=dict(sizes),file_plan_sha256=inv['file_plan_sha256'],irreversible=True))

def verify():
    failures=[];counts=collections.Counter()
    for line in(DR/'file_plan.jsonl').open():
        row=json.loads(line)
        if row['label']=='DELETE':continue
        p=Path(row['file']);counts[row['dynamic']or'static']+=1
        if not p.exists()and not p.is_symlink():failures.append(dict(file=str(p),reason='missing'));continue
        if row['dynamic']=='rotating_monitor_status':continue
        got=hashlib.sha256(os.readlink(p).encode()).hexdigest()if row['symlink']else hash_file(p,row['bytes']if row['dynamic']else None)
        if got!=row['sha256']:failures.append(dict(file=str(p),reason='SHA changed'))
    save(DR/'white_SHA_verification.json',dict(wall_ns=time.time_ns(),passed=not failures,counts=dict(counts),failures=failures,monitor_exception='Three append-only journals retain identical original prefixes; three rotating live monitor status files are retained and expected to update. Disk monitoring is never paused or suppressed.'))
    print('WHITE SHA VERIFY',not failures,dict(counts),failures[:5],flush=True)
    if failures:raise RuntimeError('Retained white-list bytes changed; stop cleanup')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','apply','verify']);args=p.parse_args();{'plan':plan,'apply':apply,'verify':verify}[args.action]()
