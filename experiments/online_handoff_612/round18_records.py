"""Retain compressed audit inputs without deleting original task evidence."""
import argparse,hashlib,json,re,tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID,states_from_grid
from slow_motion_solves import trajectories
from round18_protocol import stage
from round17_protocol import sha,REQUIRED
from run_round8_regression import load,save

SHADOW='/care_planner/confidence_map/tracking_strict_shadow'

def run(root,tag):
    out=stage(root);dest=out/'retained'/tag;dest.mkdir(parents=True,exist_ok=True)
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
    receipt=dest/'manifest.json'
    if receipt.exists():
        old=load(receipt);minimal=dest/'minimal_raw.zip'
        if old.get('source_archive_sha256')==sha(archive) and minimal.exists() and old.get('minimal_raw_zip_sha256')==sha(minimal):return old
    clock_files=list(out.glob('*/timing/'+tag+'/task_clock.json'))
    if len(clock_files)!=1:raise ValueError('Ambiguous registered window clock')
    clock=load(clock_files[0]);lo=clock['arm_clock_ns'];hi=lo+round(clock['target_sim_duration_s']*1e9)
    grids={GRID:[],SHADOW:[]};events=[]
    with ZipFile(archive) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            for topic,msg,when in bag.read_messages(topics=[GRID,SHADOW,'/rosout_agg']):
                if topic in grids:
                    if msg.header.stamp.to_nsec()<=hi:grids[topic].append((msg.header.stamp.to_nsec(),int(msg.header.seq),states_from_grid(msg)))
                else:events.append(dict(header_ns=msg.header.stamp.to_nsec(),bag_ns=when.to_nsec(),source=msg.name,level=msg.level,text=msg.msg))
        signed=trajectories(z,'committed_trajectory')
        signatures=sorted(signed)
        checkpoints=[];delta_rows=[];arrays={}
        for topic,history in grids.items():
            if not history:raise ValueError('Missing required main/strict raw map')
            history=sorted(history,key=lambda r:(r[0],r[1]));times=np.array([r[0] for r in history]);kind='main' if topic==GRID else 'strict'
            targets=[('checkpoint_'+str(t),lo+round(t*1e9)) for t in (.5,1.,5.,clock['target_sim_duration_s'])]
            targets.extend(('signed_'+str(t),t) for t in signatures)
            previous=None
            for name,t in targets:
                i=int(np.searchsorted(times,t,'right')-1)
                if i<0:raise ValueError('Map missing before required event')
                stamp,seq,state=history[i];digest=hashlib.sha256(state.tobytes()).hexdigest()
                record=dict(kind=kind,name=name,target_ns=t,map_stamp_ns=stamp,map_seq=seq,sha256=digest,free=int((state==1).sum()),occupied=int((state==2).sum()))
                if name.startswith('checkpoint'):arrays[kind+'_'+name]=state;checkpoints.append(record)
                else:
                    changed=np.arange(len(state)) if previous is None else np.flatnonzero(previous!=state)
                    arrays[kind+'_'+name+'_indices']=changed.astype(np.int32);arrays[kind+'_'+name+'_values']=state[changed]
                    delta_rows.append(record);previous=state.copy()
        np.savez_compressed(dest/'maps.npz',**arrays)
        save(dest/'maps.json',dict(checkpoints=checkpoints,signed_maps=delta_rows,
             identity_scope='Exact native published states preceding the signature source stamp, not an invented final-service transaction hash; complete map history retained in raw bag for later exact transaction joins'))
        with (dest/'native_events.jsonl').open('w') as f:
            for e in events:f.write(json.dumps(e,separators=(',',':'))+'\n')
        minimal=dest/'minimal_raw.zip'
        with ZipFile(minimal,'w',ZIP_DEFLATED,compresslevel=6) as target:
            # All textual raw streams plus native map/state/audit bag preserve
            # identities required for new derivations. No source is removed.
            # The native archive is itself the retained compressed raw member.
            # Do not duplicate its large bag/CSV members inside this supplement.
            from round17_raw_set import link_native
            native_raw=link_native(archive,dest)
            evidence=[]
            for path in sorted((root/'.runtime_tmp'/tag/'receipts').glob('map*.jsonl')):
                target.write(path,'native_map_query_receipts/'+path.name)
                evidence.append(dict(name=path.name,sha256=sha(path),bytes=path.stat().st_size))
            for path in sorted((rt/'outputs/c5_5_vbc_gcdf_regime').glob('*/qp_*.json')):
                target.write(path,'native_qp/'+path.name)
                evidence.append(dict(name=path.name,sha256=sha(path),bytes=path.stat().st_size))
            target.writestr('additional_native_inputs.json',json.dumps(evidence))
            for name in ('maps.npz','maps.json','native_events.jsonl'):target.write(dest/name,name)
            target.writestr('task_clock.json',json.dumps(clock))
        with ZipFile(minimal) as check:
            if check.testzip() is not None:raise ValueError('Minimal raw compression integrity failure')
    manifest=dict(tag=tag,source_archive_sha256=sha(archive),minimal_raw_zip_sha256=sha(minimal),minimal_raw_zip_bytes=minimal.stat().st_size,
        minimal_raw={k:k!='signed_snapshot_hashes_and_deltas' for k in REQUIRED},minimal_raw_verified=True,report_delivered=False,
        required_derivations=['TA','hold_semantics','ledger','physical_main_strict','liveness','delays','signed_audit_map_transaction_join'],
        derived={k:False for k in ('TA','hold_semantics','ledger','physical_main_strict','liveness','delays','signed_audit_map_transaction_join')},
        raw_package_mode='native_plus_supplement',native_raw_zip_name='native_original.zip',native_raw_zip_bytes=archive.stat().st_size,
        native_raw_zip_sha256=sha(archive),minimal_raw_total_bytes=archive.stat().st_size+minimal.stat().st_size,raw_set_self_contained=True,
        retained_native_uses_hardlink=True,logical_raw_data_deleted=False,raw_deleted=False,retention='Keep originals and this compressed input through inline report; no relocation or cold archive',
        snapshot_transaction_join_complete=False,retained_published_tracking_map_hashes_and_deltas=True,
        incomplete_required_inputs=['Full exact signing-audit snapshot is not available for every signature; full query receipts and conservative tracking histories are retained.'])
    save(dest/'manifest.json',manifest);print(tag,minimal.stat().st_size,'bytes',len(events),'events',len(signatures),'owners')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
