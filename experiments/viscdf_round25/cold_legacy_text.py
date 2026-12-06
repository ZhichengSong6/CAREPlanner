"""Byte-exact cold storage for inactive legacy text, with bounded restoration.

No ZIP, array, weight, source, stop marker or current-round input is selected.
Every archived member and its unchanged original are hashed before unlinking.
This is reversible storage encoding, never retirement of numerical content.
"""
import argparse,stat,zipfile
from round25_common import *

ROUNDS=(4,5,7,10,16,17,18)
EXCLUDE=('model','weight','checkpoint','label','pose','prior','pool','mask','parameter',
         'envelope','brake','table','controller','fingerprint','stop')

def plan():
    rows=[];totals=[]
    for number in ROUNDS:
        root=STUDY/('612_round'+str(number));amount=0;count=0
        for p in sorted(root.rglob('*')):
            if p.is_symlink()or not p.is_file()or root not in p.resolve().parents:continue
            relative=p.relative_to(root);s=p.stat()
            if s.st_nlink!=1 or any(v in p.name.lower()for v in EXCLUDE):continue
            if any(v in relative.parts for v in('src','scripts','source','build','devel','.git')):continue
            if p.suffix in('.log','.jsonl','.csv')and s.st_size>=65536:pass
            elif p.suffix=='.json'and s.st_size>=1_000_000:pass
            else:continue
            rows.append(dict(path=str(p.relative_to(ROOT)),bytes=s.st_size,allocated_bytes=s.st_blocks*512,
                             mtime_ns=s.st_mtime_ns,inode=s.st_ino,mode=stat.S_IMODE(s.st_mode)))
            amount+=s.st_blocks*512;count+=1
        totals.append(dict(directory=str(root),files=count,allocated_bytes=amount))
    return dict(rows=rows,directories=sorted(totals,key=lambda r:-r['allocated_bytes'])[:15],
                source_bytes=sum(r['bytes']for r in rows),source_allocated_bytes=sum(r['allocated_bytes']for r in rows),
                excluded_rounds='Round19 XG/XD, Round20/21 pose libraries and all Round22–25 data remain outside selection.',
                all_arrays_weights_ZIPs_preserved=True,all_selected_content_recoverable=True)

def archive():
    value=plan();base=OUT/'disk/legacy_text_cold'/str(time.time_ns());base.mkdir(parents=True)
    save(base/'plan.json',value)
    live=json.loads((DISK/'live.json').read_text())
    if live['project_upper_bytes']+value['source_bytes']+100_000_000>92_000_000_000:
        raise RuntimeError('Insufficient worst-case archive staging reserve')
    if not value['rows']:print('No eligible legacy text copies');return
    path=base/'full_original_text.zip';temporary=path.with_suffix('.writing');rows=value['rows']
    with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for r in rows:
            p=ROOT/r['path'];r['sha256']=sha(p);z.write(p,r['path'])
    with zipfile.ZipFile(temporary)as z:
        if set(z.namelist())!={r['path']for r in rows}:raise RuntimeError('Cold archive inventory differs')
        for r in rows:
            h=hashlib.sha256();size=0
            with z.open(r['path'])as f:
                for b in iter(lambda:f.read(4<<20),b''):h.update(b);size+=len(b)
            p=ROOT/r['path'];s=p.stat()
            if size!=r['bytes']or h.hexdigest()!=r['sha256']or sha(p)!=r['sha256']or(s.st_ino,s.st_mtime_ns,s.st_size,s.st_nlink)!=(r['inode'],r['mtime_ns'],r['bytes'],1):
                raise RuntimeError('Cold member or original changed; nothing removed')
    if temporary.stat().st_blocks*512>=value['source_allocated_bytes']:
        temporary.unlink();save(base/'no_savings.json',dict(originals_untouched=True));return
    os.replace(temporary,path)
    with path.open('r+b')as f:os.fsync(f.fileno())
    receipt=base/'receipt.json';value.update(archive=str(path),archive_sha256=sha(path),completed=False,
        source_sha256=sha(__file__),unique_information_deleted=False,irreversible=False,
        restore='cold_legacy_text.py restore RECEIPT --prefix PROJECT_RELATIVE_PATH')
    save(receipt,value)
    for r in rows:
        p=ROOT/r['path']
        if sha(p)!=r['sha256']:raise RuntimeError('Original changed after verification; archive retained')
        p.unlink()
    value.update(completed=True,completed_wall_ns=time.time_ns(),archive_allocated_bytes=path.stat().st_blocks*512,
                 bytes_released=value['source_allocated_bytes']-path.stat().st_blocks*512)
    save(receipt,value);print('Legacy text stored byte-exact:',len(rows),'files; released GB',value['bytes_released']/1e9,receipt,flush=True)

def restore(receipt,prefix):
    value=json.loads(Path(receipt).read_text());archive=Path(value['archive'])
    if sha(archive)!=value['archive_sha256']:raise RuntimeError('Cold archive identity differs')
    rows=[r for r in value['rows']if r['path'].startswith(prefix)]
    if not rows:raise RuntimeError('Prefix selects no recorded members')
    needed=sum(r['bytes']for r in rows if not(ROOT/r['path']).exists())
    live=json.loads((DISK/'live.json').read_text())
    if live['project_upper_bytes']+needed>92_000_000_000:raise RuntimeError('Insufficient restoration reserve')
    with zipfile.ZipFile(archive)as z:
        for r in rows:
            dest=ROOT/r['path']
            if dest.is_symlink()or not any(STUDY/('612_round'+str(n))in dest.resolve().parents for n in ROUNDS):raise RuntimeError('Unsafe restoration destination')
            if dest.exists():
                if sha(dest)!=r['sha256']:raise RuntimeError('Existing file has different content; never overwrite')
                continue
            dest.parent.mkdir(parents=True,exist_ok=True);temporary=dest.with_name(dest.name+'.cold_restore_'+str(os.getpid()))
            h=hashlib.sha256()
            with z.open(r['path'])as a,temporary.open('xb')as b:
                for block in iter(lambda:a.read(4<<20),b''):h.update(block);b.write(block)
                b.flush();os.fsync(b.fileno())
            if h.hexdigest()!=r['sha256']:raise RuntimeError('Restored content differs; original path not created')
            os.chmod(temporary,r['mode']);os.utime(temporary,ns=(r['mtime_ns'],r['mtime_ns']))
            os.link(temporary,dest);temporary.unlink()
    print('Exact legacy prefix restored',prefix,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('plan');sub.add_parser('archive');p=sub.add_parser('restore');p.add_argument('receipt');p.add_argument('--prefix',required=True)
    args=parser.parse_args()
    if args.action=='plan':
        value=plan();save(OUT/'disk/legacy_text_cold_plan.json',value);print(value['directories']);print('Selected logical GB',value['source_bytes']/1e9)
    else:
        with allocation('Byte-exact cold legacy text '+args.action):
            archive()if args.action=='archive'else restore(args.receipt,args.prefix)
