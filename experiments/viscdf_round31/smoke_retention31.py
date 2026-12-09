"""Losslessly pack only completed, no-arm Round31 selfcheck transient evidence.

Code, deployments, metadata, every paper input and every recorded dependency stay
at their original paths. New raw streams remain byte-verifiable in each archive.
"""
import argparse,zipfile
from common31 import *

def protected():
    keep=set()
    for n in range(22,32):
        base=STUDY/('viscdf_round'+str(n))
        for path in (base/'PKG').glob('*/manifest.json'):
            try:v=json.loads(path.read_text())
            except (ValueError,OSError):continue
            for r in v.get('inputs',[]):
                p=Path(r['file']);keep.add((p if p.is_absolute()else WORKTREE/p).absolute())
    # Protect every actual file path in both deployment dependency collections.
    for n in(28,29,31):
        base=STUDY/('viscdf_round'+str(n))/'DEPS'
        for path in base.rglob('*.json'):
            try:v=json.loads(path.read_text())
            except (ValueError,OSError):continue
            def visit(x):
                if isinstance(x,dict):
                    for k,y in x.items():
                        if k in('file','path')and isinstance(y,str)and y.startswith('/'):keep.add(Path(y).absolute())
                        else:visit(y)
                elif isinstance(x,list):
                    for y in x:visit(y)
            visit(v)
    return keep

def run(apply=False):
    keep=protected();plans=[];total=0
    for receipt in sorted((OUT/'windows').glob('c641*/smoke_result.json')):
        r=json.loads(receipt.read_text());tag=receipt.parent.name
        if not r['qualified']or r['benchmark_arm_count']or r['planner_motion_commands']:continue
        done=OUT/'smoke_retention'/tag/'completed.json'
        if done.exists():continue
        private=ROOT/'.runtime_tmp'/tag;review=receipt.parent/'prearm_independent_review.json'
        assert json.loads(review.read_text())['safety_conditions_absent_in_observed_interval']
        files=[]
        roots=[receipt.parent,private/'baseline/fixed/runtime/outputs',private/'baseline/fixed/runtime/logs']
        for root in roots:
            for p in sorted(root.rglob('*')):
                if not p.is_file()or p.is_symlink()or p.absolute()in keep:continue
                if p.suffix not in('.bin','.lz4blocks','.jsonl','.csv','.log','.bag'):continue
                assert under(p,OUT/'windows'/tag)or under(p,private)
                name=('window/'+str(p.relative_to(receipt.parent)))if under(p,receipt.parent)else'private/'+str(p.relative_to(private))
                files.append(dict(file=str(p),member=name,bytes=p.stat().st_size,sha256=sha(p)))
        if not files:continue
        plans.append(dict(tag=tag,files=files,logical_bytes=sum(x['bytes']for x in files),review_sha256=sha(review)));total+=plans[-1]['logical_bytes']
    stamp=str(time.time_ns());plan=OUT/'smoke_retention'/('plan_'+stamp+'.json');save(plan,dict(wall_ns=time.time_ns(),apply=apply,rows=plans,logical_bytes=total,protected_path_count=len(keep),only_current_round_completed_no_arm_raw=True))
    print('SMOKE_RETENTION_PLAN',len(plans),total/1e9,'GB',sha(plan),flush=True)
    if not apply:return
    for row in plans:
        dest=OUT/'smoke_retention'/row['tag'];dest.mkdir(parents=True,exist_ok=True);packet=dest/'core.zip';assert not packet.exists()
        with zipfile.ZipFile(packet,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
            for x in row['files']:z.write(x['file'],x['member'])
            for name in('smoke_result.json','prearm_independent_review.json','prepared.json','smoke_ready.json','smoke_S6.json','controller_fingerprint.json'):
                z.write(OUT/'windows'/row['tag']/name,'metadata/'+name)
        assert packet.stat().st_size<=50000000,'No raw retirement when smoke core exceeds cap'
        with zipfile.ZipFile(packet)as z:
            for x in row['files']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
        save(dest/'verified.json',dict(plan=str(plan),plan_sha256=sha(plan),core=str(packet),core_sha256=sha(packet),core_bytes=packet.stat().st_size,all_raw_bytes_verified=True,files=row['files'],wall_ns=time.time_ns()))
        for x in row['files']:
            p=Path(x['file']);assert p.absolute()not in keep and sha(p)==x['sha256'];p.unlink()
            append(dest/'retired.jsonl',dict(file=str(p),sha256=x['sha256'],bytes=x['bytes'],member=x['member'],core_sha256=sha(packet)))
        save(dest/'completed.json',dict(wall_ns=time.time_ns(),qualified=True,core_sha256=sha(packet),raw_logical_bytes=row['logical_bytes'],core_bytes=packet.stat().st_size,files=len(row['files']),all_metadata_deployment_and_paper_input_paths_retained=True))
        print('SMOKE_EVIDENCE_PACKED',row['tag'],row['logical_bytes']/1e6,packet.stat().st_size/1e6,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args();run(a.apply)
