"""Build and independently replay a nine-window retention set before retirement.

No original ZIP or old raw file is deleted by this preparation/replay script.
"""
import hashlib,importlib.util,json,os,shutil,sys,zipfile
import numpy as np
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import NEW

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prepare(tag):
    old=R23/'windows'/tag;packet=OUT/'retention_staging'/tag;replay=OUT/'retention_replay/windows'/tag;replay.mkdir(parents=True,exist_ok=True)
    original=json.loads((old/'result.json').read_text());identity=json.loads((R23/'CF'/tag/'bag_inputs.json').read_text())
    archive=old/'native_original.zip';gridfile=packet/'native_grids.npz';textfile=packet/'native_text.zip'
    if not gridfile.exists():
        temporary=TMP/(tag+'.grid.bag')
        with zipfile.ZipFile(archive) as z:
            name=next(n for n in z.namelist() if n.endswith('geometry_observations.bag'))
            with z.open(name) as a,temporary.open('xb') as b:shutil.copyfileobj(a,b,4<<20)
        if sha(temporary)!=identity['bag_member_sha256']:raise RuntimeError('Grid restore SHA mismatch')
        scorer=module('_grid_decoder',WORKTREE/'experiments/viscdf_round23/window_score.py')
        rows=scorer.native_grids(temporary)
        with np.load(R23/'CF'/tag/'bag_inputs.npz') as cached:
            order=np.argsort(cached['grid_stamp_ns'],kind='stable')
            if not np.array_equal(np.stack([r[2] for r in rows]),cached['grids'][order]):raise RuntimeError('Native grids differ from prior CF inputs')
            if not np.array_equal([r[0] for r in rows],cached['grid_stamp_ns'][order]):raise RuntimeError('Native map stamps differ')
        np.savez_compressed(gridfile,stamps=np.array([r[0] for r in rows],np.int64),receipts=np.array([r[1] for r in rows],np.int64),
            states=np.stack([r[2] for r in rows]),versions=np.array([r[3] for r in rows],np.uint64))
        if sha(temporary)!=identity['bag_member_sha256']:raise RuntimeError('Grid restore changed')
        temporary.unlink()
    if not textfile.exists():
        members=[]
        with zipfile.ZipFile(archive) as z,zipfile.ZipFile(textfile,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
            for name in z.namelist():
                if name.endswith('.bag'):continue
                data=z.read(name);out.writestr(name,data);members.append(dict(member=name,sha256=hashlib.sha256(data).hexdigest()))
        with zipfile.ZipFile(textfile) as checked:
            if any(hashlib.sha256(checked.read(r['member'])).hexdigest()!=r['sha256'] for r in members):raise RuntimeError('Retained text member mismatch')
        save(packet/'native_text_index.json',members)
    # These members remain in the retained set at their existing paths. The
    # original bag/ZIP are the ONLY intended later retirements; no symlink
    # points at either of them.
    names=['prepared.json','bootstrap.json','physics.bin','supervisor_heartbeat.jsonl','arm_events.jsonl']
    inputs=[old/name for name in names]+list(old.glob('float_map.*'))+[old/'initial_native_state.npy']
    inputs += [old/name for name in ('command_audit','map_use_audit','viscdf_audit','model_payload_audit')]
    for source in inputs:
        if not source.exists():continue
        dest=replay/source.name
        if not dest.exists():dest.symlink_to(source,target_is_directory=source.is_dir())
    timing=OUT/'retention_replay/windows/timing';timing.parent.mkdir(parents=True,exist_ok=True)
    if not timing.exists():timing.symlink_to(R23/'windows/timing',target_is_directory=True)
    return original,identity,replay,packet

def canonical(value):
    # Paths change when a retained set is relocated. Numeric values, checks,
    # source digests, sequences, types and identities are compared verbatim.
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items() if k not in ('file','native_summary_path','raw_run_directory')}
    if isinstance(value,list):return [canonical(v) for v in value]
    return value

def replay_one(tag):
    dest=OUT/'retention_staging'/tag/'window_replay.json'
    if dest.exists() and json.loads(dest.read_text()).get('passed'):return
    expected,identity,folder,packet=prepare(tag)
    scorer=module('_retained_native_score',WORKTREE/'experiments/viscdf_round23/window_score.py');scorer.OUT=OUT/'retention_replay'
    with np.load(packet/'native_grids.npz') as z:grids=[(int(t),int(r),s.copy(),int(v)) for t,r,s,v in zip(z['stamps'],z['receipts'],z['states'],z['versions'])]
    scorer.native_grids=lambda _:grids
    native_sha=scorer.sha
    scorer.sha=lambda path:identity['bag_member_sha256'] if Path(path).name=='geometry_observations.bag' else native_sha(path)
    # No historical evidence is written: prove() is directed at the new replay folder.
    got=scorer.score(tag)
    comparisons={key:bool(canonical(got[key])==canonical(expected[key])) for key in got if got[key] is not None}
    audit=module('_retained_D4_score',WORKTREE/'experiments/viscdf_round23/online_viscdf_audit.py')
    from a1_oracle import Oracle
    world=json.loads((R23/'windows'/tag/'world_observer.json').read_text())['source_world']
    audit.D4(folder,Oracle(),world,packet/'D4_replay',True)
    d4=json.loads((packet/'D4_replay/D4.json').read_text());original=json.loads((R23/'VisCDF_online'/tag/'D4.json').read_text())
    d4_equal=canonical(d4)==canonical(original)
    comparisons['observation_count']=bool(d4['selections']==expected['observation_count'])
    comparisons['observation_arrivals']=bool(d4['arrivals']==expected['observation_arrivals'])
    # Source role-scoped, read-only CF packets and map evidence are retained.
    cfM=json.loads((OUT/'CF_M'/tag/'result.json').read_text());cfS=json.loads((OUT/'CF_S'/tag/'result.json').read_text())
    passed=bool(all(comparisons.values()) and d4_equal and cfM['all_requested_samples_evaluated'] and cfS['complete'])
    result=dict(tag=tag,passed=passed,columns=comparisons,D4_replayed_identical=d4_equal,
        CF_M_complete=cfM['all_requested_samples_evaluated'],CF_S_complete=cfS['complete'],
        original_bag_sha256=identity['bag_member_sha256'],native_grids_sha256=sha(packet/'native_grids.npz'),
        note='The original bag digest is source provenance, not a claim the reduced packet can reconstruct its omitted topics. Original archives remain until a separate explicit retirement pass.')
    save(dest,result);print('Retention metric replay',tag,passed,[k for k,v in comparisons.items() if not v],flush=True)
    if not passed:raise RuntimeError('Retention replay mismatch '+tag)

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    tags=sys.argv[1:] or NEW
    if len(tags)!=1:
        import subprocess
        for tag in tags:subprocess.run([sys.executable,__file__,tag],check=True)
    else:
        with allocation('Round24 retained window metric replay'):replay_one(tags[0])
