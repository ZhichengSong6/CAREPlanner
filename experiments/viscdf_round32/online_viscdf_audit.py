"""Offline D3/D4 reader. Optical truth never enters an online search."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import numpy as np
from runtime_common import ROOT,OUT,save,sha
from a1_oracle import Oracle


def scene_labels(oracle,q,p,world):
    from xml.etree import ElementTree as ET
    labels=oracle.labels(q,p);frames,_=oracle.frames(q);blocked=labels['scene_blocked'].copy()
    for model in ET.parse(world).findall('.//world/model'):
        box=model.find('link/collision/geometry/box/size')
        if box is None:raise RuntimeError('Unsupported offline scene geometry')
        pose=np.fromstring(model.findtext('pose','0 0 0 0 0 0'),sep=' ')
        if np.any(abs(pose[3:])>1e-12):raise RuntimeError('Rotated box needs an explicit offline oracle')
        size=np.fromstring(box.text,sep=' ');low=pose[:3]-size/2;high=pose[:3]+size/2
        origin=frames[:,:,:3,3];direction=np.asarray(p)[:,None]-origin;parallel=abs(direction)<1e-15
        outside=np.any(parallel&((origin<low)|(origin>high)),axis=2)
        first=np.divide(low-origin,direction,out=np.zeros_like(direction),where=~parallel)
        second=np.divide(high-origin,direction,out=np.zeros_like(direction),where=~parallel)
        entry=np.where(parallel,-np.inf,np.minimum(first,second)).max(axis=2)
        exit=np.where(parallel,np.inf,np.maximum(first,second)).min(axis=2)
        near=np.divide(.02,labels['z'],out=np.full_like(labels['z'],np.inf),where=labels['z']>0)
        blocked|=~outside&(entry<=exit)&(exit>=near)&(entry<1-1e-9)
    labels['scene_blocked']=blocked;labels['O3']=labels['O2']&~blocked
    return labels


def summarize(counts):
    rows=[]
    for (head,oracle),v in sorted(counts.items()):
        n,tp,fp,fn=map(int,v);rows.append(dict(head=head,oracle=oracle,n=n,tp=tp,fp=fp,fn=fn,
            agreement=None if not n else (n-fp-fn)/n,precision=None if not tp+fp else tp/(tp+fp),recall=None if not tp+fn else tp/(tp+fn)))
    return rows


def first_arrival(times,q,target,start,end,tolerance=.05,joint_mask=None):
    mask=np.ones(7,bool) if joint_mask is None else np.asarray(joint_mask).astype(bool)
    if mask.shape!=(7,) or not mask.any():raise RuntimeError('Invalid recorded observation joint mask')
    select=np.flatnonzero((times>=start)&(times<end)&(np.max(abs(q[:,mask]-np.asarray(target)[mask]),axis=1)<=tolerance))
    return None if not len(select) else int(select[0])


def free_write(confidence,occupancy,last_seen,arrival_ns):
    # A bootstrap-FREE cell with no fresh sensor write is not an O4 hit.
    return (confidence>.5)&(occupancy<=.5)&(last_seen*1e9>=arrival_ns-.5)&(last_seen*1e9<=arrival_ns+1_800_000_000+.5)


def D3(folder,oracle,world,destination,eligible):
    counts=defaultdict(lambda:np.zeros(4,np.int64));calls=pairs=0;latencies=[];paths=[];sources=defaultdict(int)
    for file in sorted((folder/'viscdf_audit').glob('queries_*.jsonl')):
        paths.append(dict(file=str(file),sha256=sha(file)))
        for line in file.open():
            row=json.loads(line)
            clock=json.loads((OUT/'windows/timing'/folder.name/'task_clock.json').read_text());lo=clock['arm_clock_ns'];hi=lo+60_000_000_000
            if row.get('ros_ns') is None or not lo<=row['ros_ns']<=hi:continue
            if row.get('role')=='selected_pose_measurement':continue
            sources[row.get('source','viscdf')]+=1
            if row.get('source','viscdf')!='viscdf':continue
            x=np.asarray(row['inputs_p_then_q']);heads=row['head_ids'];values=np.asarray(row['outputs']).reshape(len(x),len(heads))
            labels=scene_labels(oracle,x[:,3:],x[:,:3],world);calls+=1;pairs+=len(x);latencies.append(row['model_ns']/1e6)
            for k,head in enumerate(heads):
                prediction=values[:,k]>=0
                for name in ('O1','O2','O3'):
                    truth=labels[name].any(axis=1) if head==0 else labels[name][:,head-1]
                    counts[(head,name)]+=np.array([len(x),np.sum(prediction&truth),np.sum(prediction&~truth),np.sum(~prediction&truth)])
    rows=summarize(counts)
    save(destination/'D3.json',dict(formal_dataset_eligible=eligible,calls=calls,pairs=pairs,rows=rows,raw=paths,source_counts=dict(sources),
         non_neural_channels_scope='Native predicate diagnostics retained in raw logs; excluded from VisCDF accuracy and query counts.',
         model_ms_p50=None if not latencies else float(np.percentile(latencies,50)),model_ms_p99=None if not latencies else float(np.percentile(latencies,99)),
         scope='Actual logged query coordinates and actual evaluated head IDs; no nominal query reconstruction'))
    return calls,pairs


def D4(folder,oracle,world,destination,eligible):
    selected=[]
    for file in (folder/'viscdf_audit').glob('selected_*.jsonl'):
        selected.extend(json.loads(line) for line in file.open())
    clock=json.loads((OUT/'windows/timing'/folder.name/'task_clock.json').read_text());lo=clock['arm_clock_ns'];hi=lo+60_000_000_000
    selected=[r for r in selected if r.get('ros_ns') is not None and lo<=r['ros_ns']<=hi]
    selected.sort(key=lambda r:r['ros_ns']);rows=[]
    union_queries={}
    native_filters={}
    for file in(folder/'viscdf_audit').glob('filters_*.jsonl'):
        for line in file.open():
            query=json.loads(line);native_filters[(query['pid'],query['sequence'])]=query
    if any(r.get('selected_sensor')==-1 and r.get('analytical_filters')is None for r in selected):
        for file in(folder/'viscdf_audit').glob('queries_*.jsonl'):
            for line in file.open():
                query=json.loads(line);union_queries[(query['pid'],query['sequence'])]=query
    if selected:
        from round19_snapshots import backing,blob
        with np.load(folder/'physical_distances.npz') as z:times=z['t_ns'].copy();poses=z['q'].copy()
        versions=[json.loads(l) for l in (folder/'float_map.versions.jsonl').read_text().splitlines()]
        container,indexfile=backing(folder/'float_map');index={r['sha256']:r for r in map(json.loads,Path(indexfile).read_text().splitlines())}
        for number,row in enumerate(selected):
            end=selected[number+1]['ros_ns'] if number+1<len(selected) else int(times[-1])+1
            at=first_arrival(times,poses,row['q'],row['ros_ns'],end,joint_mask=row.get('q_vis_joint_mask'))
            record=dict(selected=row,arrived=at is not None,arrival_sim_ns=None if at is None else int(times[at]),
                        arrival_criterion='Recorded native visibility joint mask within0.05rad before its next selection; schema1 without mask uses all7. Optical truth uses full actual measured q.')
            if row.get('selected_sensor')==-1 and row.get('analytical_filters')is None:
                from native_union_scope31 import describe
                record['analytical_filter_scope']=describe(row,union_queries)or dict(status='unresolved_missing_receipt')
            elif not row.get('filter_binding',{}).get('valid'):
                from native_filter_subset import actual_history
                from native_filter_cover import recover_uncarried
                record['analytical_filter_scope']=actual_history(row,native_filters)or recover_uncarried(row,native_filters)or dict(status='unresolved_missing_receipt')
            if at is not None:
                p=np.array(row['points']);actual_q=poses[at];lab=scene_labels(oracle,np.repeat(actual_q[None],len(p),axis=0),p,world)
                ids3=np.rint((p-np.array([-.95,-.95,0.]))/.05).astype(int)
                valid=np.all((ids3>=0)&(ids3<np.array([38,38,23])),axis=1);ids=np.ravel_multi_index(tuple(ids3[valid].T),(38,38,23))
                written=np.zeros(len(p),bool);arrival=int(times[at]);eligible_frames=[v for v in versions if arrival<=int(v['ros_ns'])<=arrival+1_900_000_000]
                for frame in eligible_frames:
                    source=index[frame['sha256']];raw=blob(container,source['offset'],source['sha256'])
                    if len(raw)!=57+33212*135:raise RuntimeError('Unknown O4 full-map schema')
                    fields=[np.ndarray((33212,),kind,buffer=raw,offset=57+offset,strides=(135,))[ids]
                            for kind,offset in [('<f4',12),('<f4',28),('<f8',32)]]
                    written[valid]|=free_write(*fields,arrival)
                complete=bool(versions and max(int(v['ros_ns']) for v in versions)>=arrival+1_800_000_000)
                values=np.asarray(row['heads']);sensor=row.get('selected_sensor',-1);head=sensor+1 if sensor>=0 else 0
                predicted=values[:,head]>=0
                observed=[bool(v) if v or complete else None for v in written]
                record.update(actual_q=actual_q.tolist(),O2=lab['O2'].tolist(),O3=lab['O3'].tolist(),O4=observed,O4_observation_complete=complete,
                    predicted_visible=predicted.tolist(),point_hits=[bool(a and b) if b or complete else None for a,b in zip(predicted,written)],
                    pose_hit=bool(np.all(predicted&written)) if complete or np.all(written) else None,
                    O4_definition='Native sensor confidence>.5, occupancy<=.5, genuine sensor last_seen within arrival+[0,1.8]s; bootstrap alone cannot count.')
            rows.append(record)
    save(destination/'D4.json',dict(formal_dataset_eligible=eligible,selections=len(selected),arrivals=sum(r['arrived'] for r in rows),
        all_arrivals_have_O2_O3_O4=all(not r['arrived'] or (all(k in r for k in ('O2','O3','O4')) and r['O4_observation_complete']) for r in rows),rows=rows,
        qualification='Actual selected events only. An observed empty selection set is reported as zero; it is not evidence of successful observation poses. Unarrived and right-censored optical outcomes remain explicitly unavailable.'))
    return len(selected)


def run(tag):
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());observer=json.loads((folder/'world_observer.json').read_text())
    registry=Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']);row=json.loads(registry.read_text())['rows'][prepared['index']]
    rehearsal=bool(row.get('rehearsal'));eligible=not rehearsal and (folder/'result.json').exists()
    destination=OUT/'VisCDF_online'/tag;destination.mkdir(parents=True,exist_ok=True)
    oracle=Oracle();calls,pairs=D3(folder,oracle,observer['source_world'],destination,eligible);selections=D4(folder,oracle,observer['source_world'],destination,eligible)
    from sensor_write_results import add
    with np.load(folder/'physical_distances.npz') as physical:final_ns=int(physical['t_ns'].max())
    add(folder,destination/'D4.json',final_ns)
    save(destination/'summary.json',dict(tag=tag,rehearsal=rehearsal,formal_dataset_eligible=eligible,calls=calls,pairs=pairs,selections=selections,
        search=row['report_stack']+': original trigger/budget/filter flow; explicit AV switches only. Optical O2/O3 truth below is offline only'))
    print(tag,'actual task queries',calls,pairs,'selected',selections,flush=True)


if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    p=argparse.ArgumentParser();p.add_argument('tag');a=p.parse_args();run(a.tag)
