"""Freeze and apply audited retirement of qualified Round29–32 windows."""
import collections
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import zipfile

from common34 import MONITOR, OUT, R32, R33, ROOT, STUDY, V6, read, save, sha
from disk32 import deps_paths

PAPERS = [
    STUDY/'viscdf_round31/PKG/v4/manifest.json',
    R32/'PKG/v5/manifest.json',
    V6,
]
DEPS = [STUDY/'viscdf_round28/DEPS/whitelist_extension.json',
        STUDY/'viscdf_round29/DEPS/whitelist_append29.json']
RAW = {'.bag','.db','.bin','.pbstream','.lz4blocks','.sblocks','.npy','.npz','.zip'}
MONITOR_SNAPSHOT = OUT/'DK/initial_monitor.json'


def protected():
    paths = set()
    for f in DEPS:
        paths.update(Path(p) for p in deps_paths(read(f)))
    for f in PAPERS:
        m = read(f)
        inputs = m['inputs']
        paths.update(Path(p) for p in inputs if isinstance(inputs,dict))
        if isinstance(inputs,list):
            paths.update(Path(r['file']) for r in inputs)
        paths.update(Path(row['file']) for row in m.get('outputs',m.get('tables',[])))
    for rn in (29,31,32):
        base=STUDY/f'viscdf_round{rn}'
        for f in (base/'c').glob('native_*.json'):
            d=read(f)
            if not isinstance(d.get('binaries'),dict):
                continue
            paths.update(Path(v['file']) for v in d['binaries'].values())
            for key in ('changed_sources','additional_files'):
                if isinstance(d.get(key),dict) and d.get('source_tree'):
                    paths.update(Path(d['source_tree'])/name for name in d[key])
    from retire32 import attempted_reads
    absolute,_=attempted_reads(R32/'DK/paper_rechecks/before/actual_reads.strace')
    paths.update(map(Path,absolute))
    resolved = paths | {p.resolve() for p in paths}
    return resolved | {a for p in resolved for a in p.parents if ROOT in a.parents}


def exception_tags(windows):
    exceptions = collections.defaultdict(list)
    for tag,entry in windows.items():
        result=entry.get('result') or {}
        minimum=result.get('d_min_m')
        if minimum is not None and minimum<.010:
            exceptions[tag].append('UNKNOWN < 10 mm')
        if result.get('moving_contact_frames') or result.get('original_continuations'):
            exceptions[tag].append('接触或续行证据')
    ref=read(R32/'P1/reference_facts.json')['rows']
    for x in ref:
        if x['scene'] in {6,19,26,39}:
            exceptions[x['tag']].append('困难场景最近一次 F0L')
    physical=read(R33/'SAFE/physical_clearance_libfcl.json')
    for r in physical['five_lowest_windows'][:3]:
        exceptions[r['tag']].append('真实物体距离最小三窗')
    return exceptions


def records():
    rows = {}
    for rn in range(29,33):
        base = STUDY/f'viscdf_round{rn}'
        for folder in sorted((base/'windows').glob('c*')):
            if not folder.is_dir():
                continue
            entry=dict(round=rn, base=base, window=folder, tag=folder.name)
            for field in ('result','prepared','smoke_result','prearm_independent_review'):
                f=folder/(field+'.json')
                if f.exists():
                    entry[field]=read(f)
            rows[folder.name]=entry
    return rows


def qualified(entry):
    base, tag = entry['base'],entry['tag']
    receipt=base/'compression29'/f'{tag}.json'
    if receipt.exists():
        r=read(receipt)
        if r.get('status')!='completed' or r.get('failed_rehearsal'):
            return None
        files={}
        for name in ('core','audit','trace_bundle'):
            if not r.get(name):
                continue
            path=Path(r[name])
            if sha(path)!=r[name+'_sha256']:
                raise RuntimeError('Verified window artifact changed: '+str(path))
            files[str(path)]=r[name+'_sha256']
        core=Path(r['core'])
        proof=core.with_suffix('.replay.json')
        if not proof.is_file():
            return None
        numerical=read(proof)
        if not numerical.get('passed') or numerical.get('package_sha256')!=r['core_sha256']:
            raise RuntimeError('Paper replay does not qualify saved core: '+tag)
        return dict(kind='window', core=str(core), files=files, current_replay_sha256=sha(proof),
                    original_replay_sha256=r['paper_replay_sha256'])
    smoke=base/'smoke_retention'/tag
    review=entry.get('prearm_independent_review',{})
    result=entry.get('smoke_result',{})
    if (not (smoke/'completed.json').is_file() or not result.get('qualified') or
            result.get('benchmark_arm_count')!=0 or result.get('planner_motion_commands')!=0 or
            not review.get('safety_conditions_absent_in_observed_interval')):
        return None
    r=read(smoke/'completed.json')
    core=smoke/'core.zip'
    if not r.get('qualified') or sha(core)!=r['core_sha256']:
        raise RuntimeError('Historical selfcheck archive changed: '+tag)
    return dict(kind='qualified_prearm_check',core=str(core),files={str(core):r['core_sha256']})


def relative_candidates(entry, proof, keep_static):
    tag, window, base = entry['tag'], entry['window'], entry['base']
    for p in window.rglob('*'):
        if p.suffix in RAW and p.is_file() and not p.is_symlink():
            yield p,'window_raw'
    for p in (base/'contacts'/tag).rglob('*'):
        if p.suffix in RAW and p.is_file() and not p.is_symlink():
            yield p,'contact_raw'
    private=ROOT/'.runtime_tmp'/tag
    if Path(entry.get('prepared',{}).get('folder',''))!=private or private.is_symlink():
        return
    for folder,dirs,names in os.walk(private,followlinks=False):
        for name in dirs+names:
            p=Path(folder)/name
            if keep_static and any(k in p.parts for k in ('devel','src','scripts','install')):
                continue
            if p.is_symlink() or p.is_file():
                yield p,'private_runtime'


def describe(p):
    s=p.lstat()
    target=os.readlink(p) if p.is_symlink() else None
    return dict(file=str(p), dev=s.st_dev, ino=s.st_ino, mtime_ns=s.st_mtime_ns, bytes=s.st_size,
                allocated=s.st_blocks*512,nlink=s.st_nlink,symlink=target,sha256=(
                hashlib.sha256(os.fsencode(target)).hexdigest() if target is not None else sha(p)))


def plan():
    out=OUT/'DK/deletion_plan.json'
    if out.exists():
        raise RuntimeError('Existing deletion plan is immutable')
    if not MONITOR_SNAPSHOT.exists():
        save(MONITOR_SNAPSHOT,read(MONITOR))
    windows=records()
    keep=protected()
    exceptions=exception_tags(windows)
    files={}
    checks={}
    deferred=[]
    denied=collections.Counter()
    preserve_runtime=set()
    for f in (R32/'SMOKE/qualified').glob('*.json'):
        r=read(f)
        if r.get('tag'):
            preserve_runtime.add(r['tag'])
    for tag,entry in windows.items():
        if tag in exceptions:
            continue
        good=qualified(entry)
        if not good:
            deferred.append(dict(tag=tag,round=entry['round'],reason='unqualified or missing retained core/audit'))
            continue
        checks[tag]=good
        for path,category in relative_candidates(entry,good,tag in preserve_runtime):
            # Keep a local symlink to protected source only if the link itself is
            # part of a signed whitelist or historical read. Targets are never removed through links.
            if path in keep or (not path.is_symlink() and path.resolve() in keep):
                denied[category]+=path.lstat().st_blocks*512
                continue
            if ROOT not in path.parent.resolve().parents:
                raise RuntimeError('Candidate Path outer bound differs')
            files[str(path)]=dict(describe(path),round=entry['round'],tag=tag,category=category,
                                  qualification=good['kind'])
    allocated=collections.Counter()
    inode=collections.defaultdict(list)
    for row in files.values():
        inode[(row['dev'],row['ino'])].append(row)
    for group in inode.values():
        if len(group)==group[0]['nlink']:
            r=group[0]
            allocated[(r['round'],r['category'],r['qualification'])]+=r['allocated']
    summary=[dict(round=k[0],category=k[1],kind=k[2],bytes=v) for k,v in sorted(allocated.items())]
    raw = subprocess.check_output(['du','-x','-B1','--max-depth=1',str(ROOT)],text=True)
    dirs={}
    for line in raw.splitlines():
        size,where=line.split('\t',1)
        dirs[where]=int(size)
    save(out,dict(wall_ns=time.time_ns(),files=list(files.values()),exception_windows=exceptions,
          qualified_checks=checks,deferred_windows=deferred,protected_overlaps_bytes=denied,
          unique_eligible_bytes=sum(allocated.values()),eligible_by_category=summary,
          top_directory_bytes=dirs,records=len(windows),
          source_policies={str(f):sha(f) for f in PAPERS+DEPS},
          inherited_round33_reason='Round33 excluded geometry_observations and broad archive names before looking for replacements. Raw retirement eligibility required output-only paths; smoke streams were excluded because they had no valid-result row.'))
    print('RETIREMENT_PLAN',len(files),sum(allocated.values()),sha(out),flush=True)


def identity(p,row):
    s=p.lstat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(
        row['dev'],row['ino'],row['bytes'],row['mtime_ns'])


def apply(expected):
    out=OUT/'DK/deletion_plan.json'
    proof=OUT/'DK/recheck/before/completed.json'
    if sha(out)!=expected or not read(proof)['qualified']:
        raise RuntimeError('Retirement prerequisite differs')
    current=read(out)
    keep=protected()
    for f,digest in current['source_policies'].items():
        if sha(Path(f))!=digest:
            raise RuntimeError('Frozen policy changed: '+f)
    for x in current['files']:
        p=Path(x['file'])
        if (p in keep or (not p.is_symlink() and p.resolve() in keep) or
                ROOT not in p.parent.resolve().parents or not identity(p,x) or describe(p)['sha256']!=x['sha256']):
            raise RuntimeError('Preflight candidate changed: '+str(p))
    journal=OUT/'DK/deleted.jsonl'
    if journal.exists():
        raise RuntimeError('Retirement journal exists')
    with journal.open('x') as stream:
        for index,x in enumerate(current['files']):
            p=Path(x['file'])
            if not identity(p,x):
                raise RuntimeError('Runtime candidate changed during retirement: '+str(p))
            p.unlink()
            stream.write(json.dumps(dict(file=str(p),sha256=x['sha256'],allocated=x['allocated']))+'\n')
            if index%200==199:
                stream.flush()
                os.fsync(stream.fileno())
        stream.flush()
        os.fsync(stream.fileno())
    save(OUT/'DK/applied.json',dict(files=len(current['files']),estimated_released_allocated_bytes=current['unique_eligible_bytes'],
            plan_sha256=expected,wall_ns=time.time_ns(),monitor_sample=read(MONITOR)))
    print('RETIREMENT_APPLIED',len(current['files']),current['unique_eligible_bytes'],flush=True)


if __name__=='__main__':
    apply(sys.argv[2]) if len(sys.argv)>1 and sys.argv[1]=='apply' else plan()
