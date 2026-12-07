"""Archive stopped diagnostics and verify retained raw sources; no TB fitting."""
import shutil
from round26_common import *

def stopped_group(pgid):
    live=[]
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            text=p.read_text();fields=text[text.rfind(')')+2:].split()
            if int(fields[2])==pgid and fields[0]!='Z':live.append(int(p.parent.name))
        except (OSError,ValueError,IndexError):pass
    return not live

def run():
    receipt=json.loads((OUT/'TBX/stopped_checkpoints.json').read_text())
    if not all(stopped_group(p) for p in (3594175,3594358)):
        raise RuntimeError('TB or dependent queue remains active')
    source=R25/'TB_D2/filled/trials'
    if len(list(source.glob('*.json')))!=receipt['completed_trials']:
        raise RuntimeError('Checkpoint count changed after stop')
    for row in receipt['checkpoint_rows']:
        if sha(source/row['file'])!=row['sha256']:raise RuntimeError('Stopped checkpoint changed')
    tables={str(p.relative_to(R25/'TB3/methods')):sha(p)for p in(R25/'TB3/methods').glob('*/parameters.json')}
    if len(tables)!=3:raise RuntimeError('Three immutable TB3 candidates required')
    previous=OUT/'TBX/final.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        if old['completed_trials']!=receipt['completed_trials']:raise RuntimeError('Stopped checkpoint count changed')
        if not old.get('original_candidate_table_SHA256'):
            save(OUT/'TBX/original_final_before_table_hash_supplement.json',old)
            old['original_candidate_table_SHA256']=tables;save(previous,old)
        elif old['original_candidate_table_SHA256']!=tables:raise RuntimeError('Candidate tables changed')
        print('TBX already complete; preserved original cleanup accounting; candidate tables verified',flush=True)
        return
    parts=[]
    for name in ('boundary_0197','V4_0452'):
        src=source/(name+'.json');dst=OUT/'TBX/counterexamples'/src.name
        dst.parent.mkdir(exist_ok=True)
        if not dst.exists():shutil.copyfile(src,dst)
        if sha(dst)!=sha(src):raise RuntimeError('Counterexample archive changed')
        parts.append(dict(id=name,sha256=sha(dst),metrics=json.loads(dst.read_text())['trial_max_error_m']))
    # Select the same2424 trial identities without loading physics or models.
    files=[]
    for cohort in ('fit','validation1','validation2'):
        files+=sorted((R23/'TB1'/cohort/'trials').glob('*.json'))
    for rel in ('TB2/V3/trials','TB2/pre_M_correction/P3/S2/boundary/trials','TB2/V4/trials'):
        files+=sorted((R24/rel).glob('*.json'))
    if len(files)!=2424:raise RuntimeError('Raw-trial identity count differs')
    sessions=set();direct=set()
    for p in files:
        row=json.loads(p.read_text())
        if 'raw'in row:
            sessions.add(str(Path(row['session']))+'/');direct.add(Path(row['raw']))
        else:direct.add(Path(row['trial'])/'cleanup_stop.npz')
    registry=json.loads((R24/'disk/trial_stream_archives.json').read_text())['rows']
    archived=[(name,r)for name,r in registry.items()if any(name.startswith(s)for s in sessions)]
    actual={};logical_original=0
    for name,row in archived:
        p=Path(row['destination'])
        if sha(p)!=row['compressed_sha256']:raise RuntimeError('Protected TB stream archive changed')
        actual[str(p)]=dict(file=str(p),sha256=row['compressed_sha256'],bytes=p.stat().st_size,
            allocated_bytes=p.stat().st_blocks*512,source_bytes=row['source_bytes'])
        logical_original+=row['source_bytes']
    for p in direct:
        if not p.exists():raise RuntimeError('Missing retained trial state/physical packet '+str(p))
        actual[str(p)]=dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512)
    inode=set();allocated=0
    for row in actual.values():
        st=Path(row['file']).stat();key=(st.st_dev,st.st_ino)
        if key not in inode:allocated+=st.st_blocks*512;inode.add(key)
    # Only worker restore copies are disposable, never the retained archives.
    bysha={r['source_sha256']:r for r in registry.values()};removed=[]
    for p in (ROOT/'.runtime_tmp/viscdf_round25/TB_D2_workers').glob('*/physical_restore/*'):
        if p.is_symlink()or not p.is_file()or p.suffix not in('.bin','.new')or p.stem not in bysha:
            raise RuntimeError('Unexpected disposable restore path '+str(p))
        original=bysha[p.stem];archive=Path(original['destination'])
        if sha(archive)!=original['compressed_sha256']:raise RuntimeError('Restore source changed')
        digest=sha(p)
        if p.suffix=='.bin'and(digest!=p.stem or p.stat().st_size!=original['source_bytes']):
            raise RuntimeError('Complete restore differs')
        removed.append(dict(file=str(p),sha256=digest,allocated_bytes=p.stat().st_blocks*512,
            retained_archive=str(archive),retained_archive_sha256=original['compressed_sha256']))
    before=OUT/'TBX/cleanup_intent.json'
    save(before,dict(rows=removed,only_regenerable_restore_duplicates=True))
    for row in removed:Path(row['file']).unlink()
    save(OUT/'TBX/final.json',dict(completed_trials=receipt['completed_trials'],
        checkpoints_manifest_sha256=sha(OUT/'TBX/stopped_checkpoints.json'),
        counterexamples=parts,original_candidate_table_SHA256=tables,
        raw_trial_count=2424,raw_files=list(actual.values()),raw_retained_allocated_bytes=allocated,
        archived_uncompressed_source_bytes_sum=logical_original,
        archive_entries=len(archived),sessions=len(sessions),raw_sources_deleted=False,
        removed_restore_duplicates=removed,released_allocated_bytes=sum(r['allocated_bytes']for r in removed),
        TB_D2_stopped=True,CF_M_and_timing_cancelled=True,new_physical_trials=0,
        brake_layer_excluded_from_first_paper=True,qualified=False))
    print('TBX done: checkpoints',receipt['completed_trials'],'raw retained GB',allocated/1e9,
          'temporary duplicates released GB',sum(r['allocated_bytes']for r in removed)/1e9,flush=True)

if __name__=='__main__':run()
