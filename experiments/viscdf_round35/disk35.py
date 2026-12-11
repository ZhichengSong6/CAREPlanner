"""Inventory, evidence preservation and SHA-bound raw retirement for Round35."""
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from common35 import MONITOR, OUT, R34, ROOT, STUDY, TMP, V7, read, save, sha
from retire_windows34 import DEPS, describe, identity, protected as historical_protection
from reuse35 import adapted

DK=OUT/'DK'
RAW={'.bag','.bin','.db','.lz4blocks','.sblocks','.npy','.npz','.pbstream','.zip'}
RUNTIME=ROOT/'.runtime_tmp'
KM_TAG='c642r34rhk019e1'


def below(p, root):
    return p==root or root in p.parents


def reconstruct_v7(label):
    destination=DK/'v7_recheck'/label/'tables'
    recipe=adapted('package_v7', [("out=OUT/'PKG/v7'",'out=RECHECK_OUTPUT')], RECHECK_OUTPUT=destination)
    recipe.run()
    baseline=read(V7)
    generated=read(destination/'manifest.json')
    expected={x['name']:x for x in baseline['outputs']}
    actual={x['name']:x for x in generated['outputs']}
    results={name:sha(expected[name]['file'])==sha(actual[name]['file'])==expected[name]['sha256']
             for name in expected.keys() & actual.keys()}
    if len(expected)!=90 or set(expected)!=set(actual) or not all(results.values()):
        raise RuntimeError('One or more original v7 outputs changed')
    receipt=dict(qualified=True,tables=len(results),source_sha256=sha(V7),tables_equal=results,
                 recomputation_directory=str(destination),wall_ns=time.time_ns(),test_geometry_read=False)
    save(destination.parent/'complete.json',receipt)
    print('R35 v7 SHA match',label,len(results),flush=True)


def active_paths():
    paths={}
    for name in ('F0L_scope2','AV-R_scope2','AV-G_scope2','AV-RG_scope2','EtP_v13','EtP_v14','F0L_KM'):
        file=R34/'c'/f'native_{name}.json'
        if not file.exists():
            file=STUDY/'viscdf_round32/c'/file.name
        config=read(file)
        paths[Path(config['source_tree']).parent]=name
        paths.update((Path(v['file']),name) for v in config['binaries'].values())
        if config.get('EtP_native_cache'):
            paths[Path(config['EtP_native_cache'])]=name+' cache'
    return paths


def protections():
    protected=historical_protection()
    protected.update(Path(v['file']) for v in read(V7)['outputs'])
    protected.update((V7, R34/'DR/KM_rehearsal_status.json'))
    active=active_paths()
    protected.update(active)
    return protected | {p.resolve() for p in protected},active


def inventory(protected,active):
    before=read(MONITOR)
    if not (DK/'initial_monitor.json').exists():
        save(DK/'initial_monitor.json',before)
    rows=[]
    for top, depth in ((ROOT/'outputs',3),(RUNTIME,2)):
        raw=subprocess.check_output(['du','-x','-B1',f'--max-depth={depth}',str(top)],text=True)
        for line in raw.splitlines():
            size, name=line.split('\t',1)
            folder=Path(name)
            if folder==top or int(size)<100_000_000:
                continue
            included=[p for p in protected if below(p,folder)]
            builds=sorted(set(tag for p,tag in active.items() if below(p,folder) or below(folder,p)))
            reasons=[file.name for file in DEPS if file in included]
            if included:
                reasons.append('protected dependencies / paper inputs / core evidence present')
            reasons.extend(builds)
            if below(folder,ROOT/'outputs'):
                reasons.append('preserve experiment outputs except specifically qualified raw files')
            rows.append(dict(path=str(folder),bytes=int(size),protected_paths=len(included),
                             reasons=reasons or ['check window/exception evidence before retirement']))
    save(DK/'inventory.json',dict(reading=before,allocated=True,rows=rows))


def raw_files(folder):
    if not folder.is_dir() or folder.is_symlink():
        return []
    return [p for p in folder.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in RAW]


def archive_prearm(item,protected):
    tag=item['tag']
    old=STUDY/f'viscdf_round{item["round"]}'
    folder=old/'windows'/tag
    receipt=folder/'prearm_independent_review.json'
    classification=folder/'launch_classification.json'
    raw=folder/'physics.bin'
    core=OUT/'reconstructed_prearm'/tag/'core.zip'
    if core.is_file():
        data=read(core.with_suffix('.verified.json'))
        if sha(core)!=data['sha256']:
            raise RuntimeError('Rebuilt prearm core hash changed')
        return data
    if not all(x.is_file() for x in (receipt,classification,raw)):
        return None
    c=read(classification)
    if (c['arm_count'] or c['planner_motion_commands_after_arm'] or
            not read(receipt).get('safety_conditions_absent_in_observed_interval')):
        return None
    files=raw_files(folder)+raw_files(old/'contacts'/tag)
    files=[p for p in files if p not in protected and p.resolve() not in protected]
    if not files:
        return None
    metadata=[p for p in (receipt,classification,folder/'smoke_result.json',folder/'controller_fingerprint.json',
                          folder/'smoke_S6.json',folder/'prepared.json') if p.is_file()]
    members={str(p.relative_to(old)):p for p in (*files,*metadata)}
    core.parent.mkdir(parents=True,exist_ok=True)
    staging=core.with_suffix('.tmp')
    with zipfile.ZipFile(staging,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for member,path in members.items():
            archive.write(path,member)
    if staging.stat().st_size>50_000_000:
        staging.unlink()
        return None
    with zipfile.ZipFile(staging) as archive:
        digests={member:sha(path) for member,path in members.items()}
        if any(hashlib.sha256(archive.read(member)).hexdigest()!=digest for member,digest in digests.items()):
            raise RuntimeError('Rebuilt prearm archive differs')
    staging.replace(core)
    data=dict(core=str(core),sha256=sha(core),members=digests,replaced=[str(p) for p in files],
              zero_arm_verified=True,review_sha256=sha(receipt))
    save(core.with_suffix('.verified.json'),data)
    return data


def preserve_km():
    original=R34/'windows'/(KM_TAG+'retry2')
    copy=OUT/'evidence/round34_KM_third'
    copy.mkdir(parents=True,exist_ok=True)
    record=read(original/'prepared.json')
    paths=[original/name for name in ('KM_expected.json','KM_live_init.json','km_initial_lattice.bin',
            'float_map.tracking.jsonl','NOLEAK.json','physics.bin','supervisor_heartbeat.jsonl')]
    paths.extend(p for p in (original/'file_opens').glob('trace_*.*') if p.is_file())
    paths.extend((Path(record['changes']['CARE_SENSOR_GATE_TRACE']),R34/'SAFETY'/f'{original.name}.json'))
    archive_path=copy/'evidence.zip'
    if not archive_path.exists():
        members={str(p.relative_to(ROOT)):sha(p) for p in paths}
        with zipfile.ZipFile(archive_path,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
            for p in paths:
                archive.write(p,str(p.relative_to(ROOT)))
        with zipfile.ZipFile(archive_path) as archive:
            if any(hashlib.sha256(archive.read(n)).hexdigest()!=h for n,h in members.items()):
                raise RuntimeError('Saved KM evidence differs from the original')
        save(copy/'verified.json',dict(files=members,sha256=sha(archive_path),
                scope='exact map publications, file reads and raw safety evidence'))
    if sha(archive_path)!=read(copy/'verified.json')['sha256']:
        raise RuntimeError('Saved KM evidence changed')


def plan():
    if (DK/'plan.json').exists():
        raise RuntimeError('Existing deletion plan is immutable')
    protected,active=protections()
    inventory(protected,active)
    reconstruct_v7('before')
    preserve_km()
    candidates={}
    kept=collections.Counter()

    def add(files,category):
        for p in files:
            if any(below(p,root) for root in active) or p in protected or (not p.is_symlink() and p.resolve() in protected):
                kept[category]+=1
                continue
            if not below(p.parent.resolve(),ROOT) or below(p,OUT):
                raise RuntimeError('Raw retirement escaped the authorized data scope')
            candidates.setdefault(p,category)

    old_tags={26:('c636etp010e1','c636etp010e1retry1','c636rg019e1'),
              27:('c637etp010e1','c637etp010e1retry1','c637etp010e1retry2')}
    for number,tags in old_tags.items():
        old=STUDY/f'viscdf_round{number}'
        for tag in tags:
            add(raw_files(old/'windows'/tag)+raw_files(old/'contacts'/tag)+raw_files(RUNTIME/tag),'resolved historical rehearsals')
    old=STUDY/'viscdf_round28'
    for folder in (old/'windows').glob('*'):
        if 'sm' in folder.name and (folder/'prepared.json').exists():
            add(raw_files(folder)+raw_files(old/'contacts'/folder.name)+raw_files(RUNTIME/folder.name),'Round28 selfcheck evidence')

    for suffix in ('','retry1','retry2'):
        tag=KM_TAG+suffix
        add(raw_files(R34/'windows'/tag)+raw_files(R34/'contacts'/tag)+raw_files(RUNTIME/tag),'Round34 known map rehearsals')

    deferred=[]
    for item in read(R34/'DK/deletion_plan.json')['deferred_windows']:
        receipt=archive_prearm(item,protected)
        if receipt:
            add([Path(p) for p in receipt['replaced']],'reconstructed zero-arm evidence')
        deferred.append(dict(item, rebuilt=bool(receipt), proof=receipt['core'] if receipt else None,
                              reason='Verified with raw-member hashes' if receipt else 'No independently qualified complete raw/core evidence'))
    save(DK/'deferred.json',dict(rows=deferred))
    # These directories are explicit disposable receipts, never general build trees.
    # Miscellaneous builds and unresolved test/window roots need positive provenance.
    for folder in RUNTIME.glob('c642r34rhc019e1*'):
        if folder.name not in ('c642r34rhc019e1','c642r34rhc019e1retry1') and 'prepare_failed' not in folder.name:
            continue
        if (R34/'windows'/folder.name/'launch_classification.json').exists():
            continue
        add(raw_files(folder),'unused Round34 preparation copies')

    rows=[dict(describe(p),category=category) for p,category in sorted(candidates.items())]
    counts=collections.Counter((x['dev'],x['ino']) for x in rows)
    release=collections.Counter()
    seen=set()
    for x in rows:
        key=x['dev'],x['ino']
        if key not in seen and counts[key]==x['nlink']:
            release[x['category']]+=x['allocated']
            seen.add(key)
    save(DK/'plan.json',dict(rows=rows,allocated_release_bytes=dict(release), protected_candidates=dict(kept),
            wall_ns=time.time_ns(),paper_manifest_sha256=sha(V7)))
    print('R35 deletion plan',len(rows),dict(release),sha(DK/'plan.json'),flush=True)


def apply(digest):
    file=DK/'plan.json'
    if sha(file)!=digest or (DK/'applied.json').exists():
        raise RuntimeError('Round35 deletion plan differs or has already run')
    if not read(DK/'v7_recheck/before/complete.json')['qualified']:
        raise RuntimeError('Original paper inputs not verified')
    preserve_km()
    data=read(file)
    protected,active=protections()
    if sha(V7)!=data['paper_manifest_sha256']:
        raise RuntimeError('Paper manifest changed')
    for row in data['rows']:
        p=Path(row['file'])
        if (p in protected or p.resolve() in protected or p.is_symlink() or
                any(below(p,k) for k in active) or not below(p.parent.resolve(),ROOT) or
                not identity(p,row) or sha(p)!=row['sha256']):
            raise RuntimeError('Raw deletion candidate changed '+str(p))
    with (DK/'unlinked.jsonl').open('x',buffering=1) as journal:
        for row in data['rows']:
            Path(row['file']).unlink()
            journal.write(json.dumps(row)+'\n')
    save(DK/'applied.json',dict(plan_sha256=digest,files=len(data['rows']),
            allocated_release_bytes=data['allocated_release_bytes'],wall_ns=time.time_ns()))
    reconstruct_v7('after')


if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan()
    elif sys.argv[1]=='apply':
        apply(sys.argv[2])
    else:
        reconstruct_v7(sys.argv[2])
