"""Score shared, retained Filter receipts without changing the deployed F0L."""
from collections import Counter, defaultdict
import gzip
import json
import sys
import time
import zipfile

import numpy as np

from common36 import OUT, R34, ROOT, read, save, sha
from h2_36 import oracle_model
from map_resolution import prepare_lattice
from native_filter_lineage import points


def rows(archive, prefix):
    for member in sorted(archive.namelist()):
        if member.startswith('window/viscdf_audit/'+prefix):
            yield from (json.loads(line) for line in archive.read(member).splitlines())


def observed_pools(packet):
    out=[]
    with zipfile.ZipFile(packet) as archive:
        chosen=json.loads(archive.read('optics/D4.json'))['rows']
        by_actor=defaultdict(list)
        for r in rows(archive,'filters_'):
            by_actor[r['pid']].append(r)
        boundary={}
        for row in chosen:
            selected=row['selected']
            pid=selected['pid']
            start=boundary.get(pid,0)
            end=selected['monotonic_ns']
            boundary[pid]=end
            target=points(selected['points'])
            recorded=selected.get('analytical_filters')
            if target is None or not isinstance(recorded,dict) or not selected.get('filter_binding',{}).get('valid'):
                out.append(dict(selected=selected, pool=None, reason='no_unique_carried_receipt'))
                continue
            matches=[r for r in by_actor[pid] if start<r['monotonic_ns']<=end and
                     points(r['points'])==target and
                     all(r.get(k) is True for k in ('fov_pass','los_pass','final_pass'))]
            if recorded not in matches:
                out.append(dict(selected=selected, pool=None, reason='carried_receipt_outside_exact_interval'))
                continue
            pool=[]
            seen=set()
            for r in matches:
                identity=(r['sensor_id'], tuple(r['q']))
                if identity not in seen:
                    seen.add(identity)
                    pool.append(r)
            out.append(dict(selected=selected, pool=pool))
    return out


def window_maps(tag, groups):
    from map_codec29 import decode
    from snapshot_decoder import native_state
    audit=R34/'decision_audit'/tag
    index=read(audit/'consumed_float_maps.index.json')['rows']
    accepted={r['sha256'] for r in index}
    with gzip.open(audit/'published_decision_payloads.json.gz','rt') as stream:
        refs=json.load(stream)['map_receipt_join']
    if not refs['passed']:
        raise RuntimeError('Unqualified original map snapshot journal')
    choices={}
    for time_ns in groups:
        hits=[r for r in refs['rows'] if r.get('publication_sim_ns') is not None and
              r['snapshot_sha256'] in accepted and time_ns-250_000_000<=r['publication_sim_ns'] and
              max(r['publication_sim_ns'],r['use_sim_ns'])<=time_ns]
        if hits:
            choices[time_ns]=max(hits,key=lambda r:r['publication_sim_ns'])
    wanted=defaultdict(list)
    for time_ns,r in choices.items():
        wanted[r['snapshot_sha256']].append((time_ns,r['publication_sim_ns']))
    result={}
    if not wanted:
        return result
    for data,row in decode(audit/'consumed_float_maps.sblocks',index):
        identity=row['sha256']
        for time_ns,pub in wanted.pop(identity,[]):
            result[time_ns]=(native_state(data,pub),identity,(time_ns-pub)*1e-9)
        if not wanted:
            break
    return result


def evaluate():
    import torch
    from types import SimpleNamespace
    torch.set_num_threads(1)
    native=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_visibility_cdf/scripts'
    sys.path.insert(0,str(native))
    from r1_visibility_model import load_r1_checkpoint
    model_path=ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    weight_sha=sha(model_path)
    if weight_sha!='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002':
        raise RuntimeError('Frozen V1 weights changed')
    model,_=load_r1_checkpoint(model_path,'cpu')
    model=model.full_model
    oracle,batch=oracle_model()
    _,_,grid,mask=prepare_lattice(1)
    trials=read(R34/'PKG/v7/corridor_results.json')
    results=[]
    exclusions=Counter()
    for trial in trials:
        tag=trial['tag']
        packet=R34/'paper_windows/round34'/f'{tag}.zip'
        groups=observed_pools(packet)
        maps=window_maps(tag,{g['selected']['ros_ns'] for g in groups if g['pool']})
        for g in groups:
            entry=g['selected']
            event=entry['selection_event']
            pool=g['pool']
            if not pool:
                exclusions[g['reason']]+=1
                continue
            stamp=entry['ros_ns']
            if stamp not in maps:
                exclusions['no_recent_causal_online_snapshot']+=1
                continue
            labels,identity,age=maps[stamp]
            occupied=grid[(labels==2)&~mask]
            gain=SimpleNamespace(oracle=oracle,boxes=np.column_stack((occupied-.025,occupied+.025)))
            target=np.asarray(entry['points'])
            poses=np.asarray([r['q'] for r in pool])
            sensors=[int(r['sensor_id']) for r in pool]
            x=np.concatenate((np.broadcast_to(target,(len(pool),len(target),3)),
                              np.broadcast_to(poses[:,None,:],(len(pool),len(target),7))),axis=2)
            begin=time.perf_counter_ns()
            with torch.inference_mode():
                net=model(torch.as_tensor(x,dtype=torch.float32).reshape(-1,10)).numpy().reshape(len(pool),len(target),-1)
            model_ns=time.perf_counter_ns()-begin
            if net.shape[-1]!=9:
                raise RuntimeError('Unexpected V1 head layout')
            measured=net[np.arange(len(pool)),:,np.asarray(sensors)+1]
            begin=time.perf_counter_ns()
            ray=batch(gain,poses,target)
            ray_ns=time.perf_counter_ns()-begin
            score0=measured.min(axis=1)
            score1=ray[np.arange(len(pool)),:,sensors].all(axis=1).astype(int)
            first0=int(score0.argmax())
            first1=int(score1.argmax())
            results.append(dict(tag=tag,family=trial['source_scene'],event=event,candidates=[
                    dict(sensor=r['sensor_id'],q=r['q'],native_sequence=r['sequence'],
                         viscdf=float(score0[i]),o3=int(score1[i])) for i,r in enumerate(pool)],
                    snapshot_sha256=identity,snapshot_age_s=age,first_viscdf=first0,first_o3=first1,
                    agrees=first0==first1,scoring_viscdf_ns=model_ns,scoring_o3_ns=ray_ns))
        print('SCORE',tag,len(groups),len(results),flush=True)
    analysis=[]
    for name in ('all',6,19,26,39):
        subset=[r for r in results if (name=='all' or name==r['family']) and len(r['candidates'])>1]
        analysis.append(dict(family=name,multicandidate=len(subset),agreed=sum(r['agrees'] for r in subset),
                             singletons=sum(len(r['candidates'])==1 for r in results if name=='all' or name==r['family'])))
    save(OUT/'SCORE/retained_receipt_pilot.json',dict(rows=results,analysis=analysis,exclusions=dict(exclusions),
          scope='Retrospective optical score of exact matching, accepted native Filter receipts. This is a retained subset, not a full candidate-generator replay. Both scores use minimum across targets; ties use recorded receipt order. Neither timing is a complete planner decision.',
          map='Latest matching retained causal decision snapshot within 250 ms; not a claim of a bound per-selection map version.',
          semantics='Native O3 v14 optics and robot mesh occlusion, current OCCUPIED voxel cubes occlude, UNKNOWN does not provide a confirmed obstacle for optical evaluation and remains a barrier for motion. No world file supplied.',
          optics=dict(hfov_rad=oracle.hfov,vfov_rad=oracle.vfov,depth_m=[.02,.75]),V1_sha256=weight_sha))


if __name__=='__main__':
    evaluate()
