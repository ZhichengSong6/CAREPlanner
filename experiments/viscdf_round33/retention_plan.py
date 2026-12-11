"""Enumerate explicit Round33 retirement candidates and protect all historical inputs."""
import collections
import os
import stat
import time
from pathlib import Path
from common33 import R32, OUT, ROOT, STUDY, read, save, sha
from common32 import append
from disk32 import deps_paths
from retire32 import attempted_reads

R31 = STUDY/'viscdf_round31'
DEPS = (STUDY/'viscdf_round28/DEPS/whitelist_extension.json',
        STUDY/'viscdf_round29/DEPS/whitelist_append29.json')
PAPERS = (R31/'PKG/v4/manifest.json', R32/'PKG/v5/manifest.json')
RETIRED = (
    '.runtime_tmp/viscdf_round31/F1',
    '.runtime_tmp/viscdf_round31/F1pyfix',
    '.runtime_tmp/viscdf_round31/F1prime',
    '.runtime_tmp/viscdf_round32/F2_1',
    '.runtime_tmp/viscdf_round32/F2_1r1',
    '.runtime_tmp/viscdf_round32/F2_3',
    '.runtime_tmp/viscdf_round32/F2_4',
)
DIAGNOSTIC = {6,19,26,39}
RAW = {'.bag','.db','.bin','.pbstream','.lz4blocks','.sblocks','.npy','.npz','.zip'}
EXCLUDE_WORDS = ('manifest','receipt','certificate','summary','evidence','snapshot','core','audit',
                 'geometry_observations','ray','policy','record','witness','exception','input','sidecar','model')
MONITOR = STUDY/'viscdf_round23/disk_v2/live.json'


def protected_files():
    paths = {Path(s) for d in DEPS for s in deps_paths(read(d))}
    for manifest in PAPERS:
        data = read(manifest)
        paths.update(Path(r['file']) for r in data['inputs']+data['outputs'])
    absolute, basenames = attempted_reads(R32/'DK/paper_rechecks/before/actual_reads.strace')
    paths.update(map(Path,absolute))
    return paths | {p.resolve() for p in paths}, basenames


def valid_round32_windows():
    value=read(R32/'PKG/v5/round32_incremental.json')
    for cohort, rows in value['groups'].items():
        for row in rows:
            is_escape = cohort=='F2_1r1_DEV'
            safe = row['contacts']==0 and row['continuations']==0 and row['d_min_mm']>=10
            # Keep all localization samples from difficult scenes and retain
            # explicitly designated dev17, with four F2-1 defects additionally held.
            special = row['dev_scene'] in DIAGNOSTIC|{17} or (
                is_escape and row['dev_scene'] in (16,20,25,36))
            if safe and not special:
                yield row['tag']


def inventory():
    paths, basenames = protected_files()
    candidates = {}
    held=collections.Counter()

    def add(path, group):
        if path.is_symlink() or not path.is_file():
            return
        target=path.resolve()
        if ROOT not in target.parents or path in paths or target in paths or path.name in basenames:
            held[group]+=path.stat().st_blocks*512
            return
        if path.name.startswith(('.','CMakeLists','package.xml')) and group=='retired_runtime':
            # Keep original build recipes under existing names.
            return
        if any(k in path.name.lower() for k in ('manifest','configuration','recipe')):
            return
        s=path.stat()
        candidates[str(path)] = dict(category=group,bytes=s.st_size,allocated=s.st_blocks*512,
            dev=s.st_dev,ino=s.st_ino,nlink=s.st_nlink,mtime_ns=s.st_mtime_ns,sha256=sha(path))

    for relative in RETIRED:
        for path in sorted((ROOT/relative).rglob('*')):
            add(path,'retired_runtime')
    for tag in valid_round32_windows():
        r=R32/'compression29'/f'{tag}.json'
        if not r.exists():
            continue
        packet=read(r)
        core=Path(packet['core'])
        if packet['status']!='completed' or sha(core)!=packet['core_sha256']:
            raise RuntimeError('Round32 core qualification changed '+tag)
        roots=[R32/'windows'/tag,R32/'contacts'/tag,ROOT/'.runtime_tmp'/tag]
        for path in (p for root in roots for p in root.rglob('*')):
            if path.suffix not in RAW or any(word in path.name.lower() for word in EXCLUDE_WORDS):
                continue
            if 'runtime_tmp' in path.parts and 'outputs' not in path.parts:
                continue
            add(path,'qualified_normal_round32_raw')
    aliases=collections.defaultdict(list)
    groups=collections.Counter()
    for row in candidates.values():
        aliases[row['dev'],row['ino']].append(row)
    for rows in aliases.values():
        if len(rows)==rows[0]['nlink']:
            groups[rows[0]['category']]+=rows[0]['allocated']
    dest=OUT/'DK/delete_plan.json'
    save(dest,dict(wall_ns=time.time_ns(),files=candidates,expected_unique_release=groups,
                   protected_matches_allocated=held,excluded=['CUBE still used in P2/P3',
                       'Original v4 outputs are inputs to the numeric rebuild of v5',
                       'Ray evidence retained during MR-3', 'Ambiguous files or unresolved anomalies'],
                   known_inputs={str(x):sha(x) for x in (*PAPERS,*DEPS)},
                   retirement_no_directories_or_symlinks=True))
    print('R33_RETIREMENT_PLAN',len(candidates),dict(groups),sha(dest),flush=True)


def apply(expected_plan_sha):
    plan=OUT/'DK/delete_plan.json'
    proof=OUT/'DK/recheck/before/completed.json'
    if sha(plan)!=expected_plan_sha or read(proof)['equal']!=66:
        raise RuntimeError('Retirement plan or pre-delete replay is unverified')
    entries=read(plan)
    for f,expected in entries['known_inputs'].items():
        if sha(Path(f))!=expected:
            raise RuntimeError('Protected policy or manifest changed '+f)
    paths,basenames=protected_files()
    log=OUT/'DK/deleted.jsonl'
    if log.exists():
        raise RuntimeError('A retirement pass has already been recorded')
    for name,r in entries['files'].items():
        path=Path(name)
        st=path.lstat()
        if (not stat.S_ISREG(st.st_mode) or path in paths or path.resolve() in paths or
            path.name in basenames or ROOT not in path.resolve().parents or
            (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)!=(r['dev'],r['ino'],r['bytes'],r['mtime_ns']) or
            sha(path)!=r['sha256']):
            raise RuntimeError('File no longer eligible '+name)
    before=read(MONITOR)
    deleted=0
    for name,r in entries['files'].items():
        path=Path(name)
        st=path.lstat()
        if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)!=(r['dev'],r['ino'],r['bytes'],r['mtime_ns']):
            raise RuntimeError('File changed during apply '+name)
        append(log,dict(file=name,phase='intent',**r))
        path.unlink()
        append(log,dict(file=name,phase='deleted',sha256=r['sha256']))
        deleted+=1
    save(OUT/'DK/retirement_applied.json',dict(files=deleted,
          verified_unique_physical_bytes=sum(entries['expected_unique_release'].values()),
          monitor_before=before,plan_sha256=expected_plan_sha,completed_ns=time.time_ns()))
    print('R33_RETIREMENT_APPLIED',deleted,flush=True)


if __name__=='__main__':
    import sys
    apply(sys.argv[2]) if len(sys.argv)>1 and sys.argv[1]=='apply' else inventory()
