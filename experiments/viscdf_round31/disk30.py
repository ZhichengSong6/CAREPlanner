"""Inventory/protection first. No cleanup is performed by the inventory action."""
import argparse,collections,os,re,stat
from common30 import *

def protections():
    explicit={};prefixes={ROOT/'.git':'git history',ROOT/'.worktrees':'source worktrees',
      ROOT/'experiments':'research source',ROOT/'src':'V1/training/source, conservatively retained',
      OUT:'Round30 new evidence',R29:'all Round29 retained evidence',
      STUDY/'viscdf_round23/disk_v2':'resident disk monitor'}
    for file in (R28/'DEPS/whitelist_extension.json',R29/'DEPS/whitelist_append29.json'):
        d=json.loads(file.read_text());paths=d.get('protected_paths',[])+[r['file']for r in d.get('files',[])]
        for name in paths:
            p=Path(name)
            if not under(p,ROOT):continue
            if p.is_dir():prefixes[p]='DEPS directory'
            else:explicit[str(p)]='DEPS actual file'
            if p.exists()and not p.is_symlink():explicit[str(p.resolve())]='DEPS resolved file'
    manifest=json.loads((R29/'PKG/v2/manifest.json').read_text())
    for r in manifest['inputs']+manifest['outputs']:explicit[r['file']]='v2 paper input/output'
    for p in (R29/'c').glob('native_*scope2.json'):
        d=json.loads(p.read_text());prefixes[Path(d['source_tree']).parent]='frozen F0L-family source/build'
        explicit[str(p)]='frozen build manifest'
        for r in d['binaries'].values():explicit[r['file']]='frozen binary'
    etp=json.loads((R28/'c/native_EtP_v13.json').read_text());prefixes[Path(etp['source_tree']).parent]='EtP v13'
    for r in etp['binaries'].values():explicit[r['file']]='EtP v13 binary'
    gen=json.loads((R29/'GEN/final_manifest.json').read_text())
    for scene in gen['scenes']:
        for k,v in scene.items():
            if isinstance(v,str)and(k.endswith('_file')or k.endswith('_directory'))and v.startswith(str(ROOT)):
                p=Path(v)
                if p.is_dir():prefixes[p]='GEN construction/proof'
                elif p.exists():explicit[str(p)]='GEN scene/proof'
    # Core/audit packets, irrespective of round or current manifest use.
    for parent,dirs,names in os.walk(STUDY):
        dirs[:]=[n for n in dirs if not Path(parent,n).is_symlink()]
        for name in names:
            p=Path(parent,name)
            if any(x in p.parts for x in('paper_windows','decision_audit','private_diagnostics')):
                explicit[str(p)]='core/audit attachment'
    for p in [R28/'DEPS',R29/'DEPS',R29/'GEN',STUDY/'viscdf_round25/GEN_versions']:
        prefixes[p]='DEPS/GEN certificates and generation evidence'
    save(OUT/'DK/protection_rules.json',dict(explicit=explicit,prefixes={str(p):s for p,s in prefixes.items()},paper_inputs=len(manifest['inputs'])))
    return explicit,prefixes

def label(p,explicit,prefixes):
    if str(p)in explicit:return explicit[str(p)]
    for base,value in prefixes.items():
        if under(p,base):return value
    # Preserve reports, indexes, source/configuration, identity and stop evidence.
    if p.suffix.lower()in('.py','.sh','.cpp','.cc','.h','.hpp','.xml','.yaml','.yml','.launch','.urdf','.world','.sdf','.json','.jsonl','.csv','.md','.txt','.sha256'):
        return 'source/report/metrics; retained'
    return 'not on protected list; not automatically authorized for deletion'

def inventory():
    explicit,prefixes=protections();rules=OUT/'DK/protection_rules.json'
    fileout=OUT/'DK/files.jsonl'
    if fileout.exists():raise RuntimeError('Inventory already frozen')
    inodes={};top=collections.defaultdict(lambda:dict(allocated=0,logical=0,files=0,labels=collections.Counter()));large=[];count=0
    with fileout.open('x')as f:
        for parent,dirs,names in os.walk(ROOT,followlinks=False):
            dirs[:]=[n for n in dirs if not Path(parent,n).is_symlink()]
            if under(Path(parent),OUT/'DK'):dirs[:]=[];continue
            for name in names:
                p=Path(parent,name)
                try:s=p.lstat()
                except FileNotFoundError:continue
                if not(stat.S_ISREG(s.st_mode)or stat.S_ISLNK(s.st_mode)):continue
                category=label(p,explicit,prefixes);row=dict(file=str(p),bytes=s.st_size,allocated=s.st_blocks*512,dev=s.st_dev,ino=s.st_ino,nlink=s.st_nlink,mtime_ns=s.st_mtime_ns,symlink=p.is_symlink(),protected=category)
                f.write(json.dumps(row)+'\n');count+=1
                key=(s.st_dev,s.st_ino);k=p.relative_to(ROOT).parts[0];v=top[k];v['files']+=1;v['logical']+=s.st_size;v['labels'][category]+=1
                if key not in inodes:v['allocated']+=s.st_blocks*512;inodes[key]=category
                if count%50000==0:print('INVENTORY',count,flush=True)
        f.flush();os.fsync(f.fileno())
    rows=[dict(directory=str(ROOT/k),**v)for k,v in top.items()]
    du=[]
    for line in(OUT/'DK/du_depth4.tsv').read_text().splitlines():
        n,p=line.split('\t',1)
        if p!=str(ROOT):du.append(dict(path=p,allocated=int(n)))
    summary=dict(wall_ns=time.time_ns(),files=count,allocated_unique_files=sum(v['allocated']for v in top.values()),top_directories=sorted(rows,key=lambda r:r['allocated'],reverse=True),largest30_directories=sorted(du,key=lambda r:r['allocated'],reverse=True)[:30],rules_sha256=sha(rules),file_inventory_sha256=sha(fileout),deleted=False,hardlinks_counted_once=True)
    save(OUT/'DK/inventory.json',summary)
    # Empirical package rate, plus explicit bounded planning allowances.
    packets=[json.loads(p.read_text())for p in(R29/'compression29').glob('*.json')]
    mean=sum(r['core_bytes']+r['audit_bytes']for r in packets)/len(packets)
    new=70*mean+6*250e6+19*mean+2e9+2e9+.5e9+4e9
    next_test=145*mean+4e9
    budget=dict(wall_ns=time.time_ns(),mean_packet_bytes=mean,mean_source_windows=len(packets),this_round_estimated_growth_bytes=new,this_round_formula='70 formal+19 non-diagnostic rehearsals at actual mean;6 diagnostic packets250MB;2GB new builds;2GB devB generation;0.5GB offline;4GB failure evidence',next_test_estimated_bytes=next_test,next_test_formula='5 groups*29 windows*empirical mean+4GB failed-raw reserve',launch_reserve_bytes=14e9,target_bytes=100e9-14e9-new-next_test,before_any_cleanup=True,authority_sha256=sha(OUT/'DR/authority.json'))
    save(OUT/'DR/disk_cleanup_target.json',budget)
    print('INVENTORY_DONE',count,'TARGET_GB',budget['target_bytes']/1e9,flush=True)

if __name__=='__main__':inventory()
