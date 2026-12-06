"""Byte-exact cold encoding of finished CF/PG detail, with original-path restore.

Only derived *_samples.json and three finished PG trial lists are selected.
Original causal arrays, models, parameters, datasets, query logs, stop evidence
and current production records are excluded. Current TB-D2 uses causal inputs,
not these completed diagnostic output series.
"""
import argparse,zipfile
from round25_common import *

def allowed(p):
    roots=[R23/'CF',R24/'CF',R24/'CF_M_final_pre_pending21',R24/'CF_AV_corrected_M',
           OUT/'retention/old_AV']
    return(p.name.endswith('_samples.json')and any(root in p.parents for root in roots))or p in(
        R23/'PGb_TB1/trials.json',R23/'PGb_TB1_all_links/trials.json',R24/'PGb_TB2_all_links/trials.json')

def archive():
    roots=[R23/'CF',R24/'CF',R24/'CF_M_final_pre_pending21',R24/'CF_AV_corrected_M',OUT/'retention/old_AV']
    paths=set()
    for root in roots:
        for base,dirs,names in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if not(Path(base)/d).is_symlink()]
            paths.update(Path(base)/n for n in names if n.endswith('_samples.json'))
    paths.update((R23/'PGb_TB1/trials.json',R23/'PGb_TB1_all_links/trials.json',R24/'PGb_TB2_all_links/trials.json'))
    rows=[]
    for p in sorted(paths):
        if not p.exists()or p.is_symlink()or p.stat().st_nlink!=1 or p.stat().st_size<1_000_000:continue
        assert allowed(p)
        s=p.stat();rows.append(dict(path=str(p),member=str(p.relative_to(ROOT)),bytes=s.st_size,
            allocated_bytes=s.st_blocks*512,mtime_ns=s.st_mtime_ns,mode=s.st_mode&0o777,sha256=sha(p)))
    base=OUT/'disk/finished_cf_detail'/str(time.time_ns());base.mkdir(parents=True)
    source_size=sum(r['bytes']for r in rows)
    value=dict(rows=rows,completed=False,source_sha256=sha(__file__),unique_information_deleted=False,
        causal_inputs_models_datasets_stop_and_D3_D4_untouched=True,
        restore='archive_finished_cf_detail.py restore RECEIPT --prefix ORIGINAL_ABSOLUTE_PATH')
    save(base/'plan.json',value)
    if not rows:print('No finished detail selected');return
    if json.loads((DISK/'live.json').read_text())['project_upper_bytes']+source_size+100_000_000>92_000_000_000:raise RuntimeError('Insufficient worst-case staging reserve')
    path=base/'full_original_detail.zip'
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for r in rows:z.write(r['path'],r['member'])
    with zipfile.ZipFile(path)as z:
        if set(z.namelist())!={r['member']for r in rows}:raise RuntimeError('Archive inventory differs')
        for r in rows:
            body=z.read(r['member']);p=Path(r['path']);s=p.stat()
            if len(body)!=r['bytes']or hashlib.sha256(body).hexdigest()!=r['sha256']or sha(p)!=r['sha256']or s.st_nlink!=1 or s.st_mtime_ns!=r['mtime_ns']:raise RuntimeError('Archive/source changed; originals retained')
    if path.stat().st_blocks*512>=sum(r['allocated_bytes']for r in rows):raise RuntimeError('No storage saving; originals retained')
    with path.open('r+b')as f:os.fsync(f.fileno())
    value.update(archive=str(path),archive_sha256=sha(path));save(base/'receipt.json',value)
    for r in rows:
        if sha(r['path'])!=r['sha256']:raise RuntimeError('Source changed before encoding removal')
        Path(r['path']).unlink()
    value.update(completed=True,bytes_released=sum(r['allocated_bytes']for r in rows)-path.stat().st_blocks*512)
    save(base/'receipt.json',value);print('Finished detail exact archive',len(rows),'saved GB',value['bytes_released']/1e9,base/'receipt.json',flush=True)

def restore(receipt,prefix):
    value=json.loads(Path(receipt).read_text());archive=Path(value['archive'])
    if sha(archive)!=value['archive_sha256']:raise RuntimeError('Archive hash differs')
    rows=[r for r in value['rows']if r['path'].startswith(prefix)]
    if not rows:raise RuntimeError('No matching original path')
    needed=sum(r['bytes']for r in rows if not Path(r['path']).exists())
    if json.loads((DISK/'live.json').read_text())['project_upper_bytes']+needed>92_000_000_000:raise RuntimeError('Insufficient restore reserve')
    with zipfile.ZipFile(archive)as z:
        for r in rows:
            p=Path(r['path'])
            if not allowed(p)or p.is_symlink():raise RuntimeError('Unregistered restore path')
            if p.exists():
                if sha(p)!=r['sha256']:raise RuntimeError('Never overwrite different content')
                continue
            body=z.read(r['member'])
            if hashlib.sha256(body).hexdigest()!=r['sha256']:raise RuntimeError('Decoded content differs')
            temporary=p.with_name(p.name+'.restore_'+str(os.getpid()))
            with temporary.open('xb')as f:f.write(body);f.flush();os.fsync(f.fileno())
            os.chmod(temporary,r['mode']);os.utime(temporary,ns=(r['mtime_ns'],r['mtime_ns']))
            os.link(temporary,p);temporary.unlink()
    print('Original detail path restored',prefix,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True);sub.add_parser('archive')
    p=sub.add_parser('restore');p.add_argument('receipt');p.add_argument('--prefix',required=True);args=parser.parse_args()
    with allocation('Finished diagnostic detail exact cold encoding'):
        archive()if args.action=='archive'else restore(args.receipt,args.prefix)
