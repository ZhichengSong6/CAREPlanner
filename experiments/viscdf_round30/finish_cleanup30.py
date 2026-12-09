"""Finish P0 c/d only after reference audit; no broad recursive deletion."""
import argparse,re
from common30 import *
from cleanup30 import rules,verify
TEXT={'.py','.sh','.launch','.xml','.yaml','.yml','.json','.cmake'}
def reference_corpus():
    roots=[WORKTREE/'experiments/viscdf_round30']
    for p in(OUT/'c').glob('native_*scope2.json'):roots.append(Path(json.loads(p.read_text())['source_tree']))
    roots.append(Path(json.loads((OUT/'c/native_EtP_v13.json').read_text())['source_tree']))
    text=[];files=[];seen=set()
    for root in roots:
        for parent,dirs,names in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if d not in('__pycache__','.git','checkpoints','data')and not Path(parent,d).is_symlink()]
            for name in names:
                p=Path(parent,name)
                if p.suffix not in TEXT or p.is_symlink()or p.stat().st_size>3_000_000:continue
                if str(p)in seen:continue
                seen.add(str(p));text.append(p.read_text(errors='replace'));files.append(dict(file=str(p),sha256=sha(p)))
    save(OUT/'DK/current_reference_corpus.json',dict(files=files,scope='Current five build source/launch/configuration and Round30 helper text. Any basename or candidate parent reference conservatively blocks c-stage deletion.'))
    return '\n'.join(text)
def plan():
    assert(OUT/'DK/raw_dedup_summary.json').exists();explicit,prefixes=rules();text=reference_corpus();rows=[]
    for line in(OUT/'DK/files.jsonl').open():
        r=json.loads(line);name=r['file']
        # Cheap textual eligibility first; full path/protection checks later.
        oldraw=bool(re.search(r'/viscdf_round(?:2[2-5])/windows/',name)or re.search(r'/.runtime_tmp/c6(?:2[2-9]|3[0-5])[^/]+/baseline/fixed/runtime/(?:outputs|logs)/',name))
        stage='d:old raw outside paper'if oldraw and name.endswith(('.zip','.bag','.bin','.pbstream','.dblocks','.lz4blocks','.npz'))else None
        oldbuild='/.runtime_tmp/'in name and('/native/'in name or'/build/'in name)and not oldraw
        if stage is None and oldbuild and('/c62' in name or'/c63' in name)and(Path(name).suffix=='.so'or Path(name).suffix==''):stage='c:unused old build'
        if stage is None:continue
        p=Path(name)
        if r['symlink']or not p.is_file()or str(p)in explicit or str(p.resolve())in explicit or any(under(p,x)for x in prefixes):continue
        if '.git'in p.parts:raise RuntimeError('Git outside cleanup')
        s=p.stat()
        if s.st_nlink!=1:continue
        if stage.startswith('c:'):
            if p.name in text or str(p)in text or str(p.parent)in text or str(p.parent.relative_to(ROOT))in text:continue
            with p.open('rb')as f:
                if f.read(4)!=b'\x7fELF':continue
        r.update(stage=stage,sha256=sha(p),bytes=s.st_size,allocated=s.st_blocks*512,dev=s.st_dev,ino=s.st_ino,mtime_ns=s.st_mtime_ns);rows.append(r)
    save(OUT/'DK/remaining_cleanup_plan.json',dict(wall_ns=time.time_ns(),rows=rows,logical_bytes=sum(r['bytes']for r in rows),allocated=sum(r['allocated']for r in rows),target_sha256=sha(OUT/'DR/disk_cleanup_target.json'),reference_corpus_sha256=sha(OUT/'DK/current_reference_corpus.json'),before_deletion=True,irreversible_raw_retirement=True,excluded='All protected paths, resolved aliases, all multi-link files, any current textual build reference.'))
    print('P0_CD_PLAN',len(rows),sum(r['allocated']for r in rows)/1e9,flush=True)
    for r in sorted(rows,key=lambda r:r['allocated'],reverse=True)[:15]:print(r['stage'],r['allocated'],r['file'],flush=True)
def apply():
    target=OUT/'DK/remaining_cleanup_deleted.jsonl'
    if target.exists():raise RuntimeError('Do not repeat P0 retirement')
    plan=json.loads((OUT/'DK/remaining_cleanup_plan.json').read_text());explicit,prefixes=rules();limit=json.loads((OUT/'DR/disk_cleanup_target.json').read_text())['target_bytes'];released=0;count=0
    baseline=json.loads((STUDY/'viscdf_round23/disk_v2/live.json').read_text())['project_upper_bytes']
    with target.open('x')as f:
        for stage in('c:unused old build','d:old raw outside paper'):
            for r in plan['rows']:
                if baseline-released<=limit:break
                if r['stage']!=stage:continue
                p=Path(r['file']);s=p.stat()
                if str(p)in explicit or str(p.resolve())in explicit or any(under(p,x)for x in prefixes):raise RuntimeError('Protected c/d path')
                if(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_nlink)!=(r['dev'],r['ino'],r['bytes'],r['mtime_ns'],1)or sha(p)!=r['sha256']:raise RuntimeError('Candidate changed')
                p.unlink();f.write(json.dumps(dict(r,deleted_wall_ns=time.time_ns(),irreversible=True))+'\n');released+=r['allocated'];count+=1
            f.flush();os.fsync(f.fileno())
    save(OUT/'DK/remaining_cleanup_done.json',dict(wall_ns=time.time_ns(),files=count,estimated_allocated_released=released,plan_sha256=sha(OUT/'DK/remaining_cleanup_plan.json'),no_scope_expansion=True));verify();print('P0_CD_DONE',count,released/1e9,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','apply']);a=p.parse_args();{'plan':plan,'apply':apply}[a.action]()
