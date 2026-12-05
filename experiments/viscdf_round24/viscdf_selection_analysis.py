"""Round23 selections: causal termination and actual native-map FREE writes.

Legacy writes have interval clocks [acquisition, post-mutation snapshot record].
A retained-ray attribution is accepted only after full33212-cell reconciliation.
New round24 windows instead use the native per-cell actual-write journal.
"""
import ctypes as ct,json,math,subprocess,sys
from collections import Counter
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import NEW

N=33212

def point_ids(points):
    q=np.rint((np.asarray(points)-[-.95,-.95,0])/.05).astype(int);return np.ravel_multi_index(tuple(q.T),(38,38,23))

def causes():
    rows=[]
    for tag in NEW:
        data=json.loads((R23/'VisCDF_online'/tag/'D4.json').read_text());result=json.loads((R23/'windows'/tag/'result.json').read_text())
        goal=result['clock']['arm_clock_ns']+round(result['arrival_sim_s']*1e9)
        for i,r in enumerate(data['rows']):
            s=r['selected'];nextrow=data['rows'][i+1] if i+1<len(data['rows']) else None
            if r['arrived']:cause='strict_observation_arrival';evidence=dict(arrival_ns=r['arrival_sim_ns'])
            elif goal<=s['ros_ns']:cause='task_goal_first';evidence=dict(goal_ns=goal,selected_ns=s['ros_ns'],detail='This selection was emitted after the first task success; separately disclose post-goal scope.')
            elif nextrow is not None and nextrow['selected']['ros_ns']<goal:
                cause='replaced_by_new_selection';evidence=dict(next_selected_ns=nextrow['selected']['ros_ns'],next_token=nextrow['selected']['observation_token'],old_token=s['observation_token'],criterion=r['arrival_criterion'])
            else:cause='task_goal_first';evidence=dict(goal_ns=goal,next_selection_ns=None if nextrow is None else nextrow['selected']['ros_ns'],criterion=r['arrival_criterion'])
            rows.append(dict(tag=tag,ordinal=i+1,token=s['observation_token'],selected_ns=s['ros_ns'],arrived=r['arrived'],cause=cause,evidence=evidence))
    if len(rows)!=50 or sum(not r['arrived'] for r in rows)!=49:raise RuntimeError('Wrong fixed previous-round selection dataset')
    save(OUT/'VA/selection_causes.json',dict(rows=rows,counts=dict(Counter(r['cause'] for r in rows)),other=0,scope='Termination of the selected pose pursuit, not a claim that replacement was necessary or that approach was feasible. An actual new selected token ended the old strict-arrival interval; first task success has priority when earlier.'))

class Maps:
    def __init__(self,folder):
        from round19_snapshots import backing
        self.container,index=backing(folder/'float_map');self.index={r['sha256']:r for r in map(json.loads,Path(index).read_text().splitlines())};self.versions=[json.loads(l) for l in (folder/'float_map.versions.jsonl').read_text().splitlines()]
        self.versions.sort(key=lambda r:int(r['revision']));self.cache={}
    def blob(self,v):
        from round19_snapshots import blob
        key=v['sha256']
        if key not in self.cache:
            r=self.index[key];self.cache[key]=blob(self.container,r['offset'],key)
            if len(self.cache)>4:self.cache.pop(next(iter(self.cache)))
        return self.cache[key]
    def fields(self,v):
        raw=self.blob(v)
        if len(raw)!=57+N*135:raise RuntimeError('Unsupported native complete map schema')
        a={name:np.ndarray((N,),kind,buffer=raw,offset=57+offset,strides=(135,)) for name,kind,offset in [('confidence','<f4',12),('bootstrap','<f4',16),('test','<f4',20),('occupancy','<f4',28),('seen','<f8',32)]}
        a['prior']=raw[56];return a

def kernel():
    src=Path(__file__).with_name('old_ray_provenance.cpp');binary=TMP/('old_ray_'+sha(src)[:16]+'.so')
    if not binary.exists():subprocess.run(['c++','-std=c++14','-O3','-DNDEBUG','-I/opt/ros/noetic/include','-shared','-fPIC',str(src),'-o',str(binary)],check=True)
    lib=ct.CDLL(str(binary));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');f=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS');u=np.ctypeslib.ndpointer(np.uint32,flags='C_CONTIGUOUS')
    lib.traverse.argtypes=[a,ct.c_int,f,f,f,f,ct.c_int]+[ct.c_double]*5+[u];return lib

def ray_rows(msg):
    kinds={1:'i1',2:'u1',3:'<i2',4:'<u2',5:'<i4',6:'<u4',7:'<f4',8:'<f8'}
    def field(name):
        f=next(x for x in msg.fields if x.name==name);return np.ndarray((msg.height,msg.width),kinds[f.datatype],buffer=msg.data,offset=f.offset,strides=(msg.row_step,msg.point_step)).reshape(-1)
    names=['x','y','z','origin_x','origin_y','origin_z','sensor_id','hit','evidence_kind','near_x','near_y','near_z','near_self']
    sec=field('source_stamp_sec').astype(np.int64);ns=field('source_stamp_nsec').astype(np.int64);source=sec*1_000_000_000+ns
    valid=(ns<1_000_000_000)&(source>0)&(source<=msg.header.stamp.to_nsec())
    return np.ascontiguousarray(np.column_stack([*[field(n) for n in names],valid]),float)

def writes(tag,lib):
    from retained_packets import packets
    from sensor_msgs.msg import PointCloud2
    import yaml
    folder=R23/'windows'/tag;maps=Maps(folder);selected=json.loads((R23/'VisCDF_online'/tag/'D4.json').read_text())['rows']
    target_ids=sorted(set(int(i) for r in selected for i in point_ids(r['selected']['points'])))
    # Identify actual mutation snapshots using observed target-cell source stamps,
    # rather than a nearest-clock map lookup.
    post={}
    for vi,v in enumerate(maps.versions):
        if vi==0:continue
        a=maps.fields(v)
        for stamp in np.unique(np.rint(a['seen'][target_ids]*1e9).astype(np.int64)):
            if stamp>0 and stamp not in post:post[int(stamp)]=vi
    prepared=json.loads((folder/'prepared.json').read_text());rt=Path(prepared['folder'])/'baseline/fixed/runtime'
    cfg=yaml.safe_load((rt/'src/care_confidence_map/config/confidence_map_static_box_ray.yaml').read_text())['confidence_map']
    if cfg.get('ray_persistent_occupied') is not True:raise RuntimeError('Replay only supports actual persistent-occupied mode')
    events=[];checks=[];missing=[];matched=set()
    for meta,body in packets(OUT/'retention_staging'/tag/'causal_messages.zlib'):
        if meta['topic']!='/care_planner/perception/valid_interval_tof_rays':continue
        msg=PointCloud2();msg.deserialize(body);stamp=msg.header.stamp.to_nsec()
        if stamp not in post:continue # No accepted target write with this source stamp.
        matched.add(stamp);vi=post[stamp];before=maps.fields(maps.versions[vi-1]);after=maps.fields(maps.versions[vi]);rays=ray_rows(msg);mask=np.empty(N,np.uint32)
        lib.traverse(rays,len(rays),*[np.ascontiguousarray(before[n]) for n in ('confidence','occupancy','bootstrap','test')],int(before['prior']),
            *[cfg[n] for n in ('ray_free_start_range','ray_step','ray_endpoint_guard_distance','ray_min_valid_range','ray_max_valid_range')],mask)
        actual=(np.abs(after['seen']*1e9-stamp)<.5)&(after['confidence']>.5)&(after['occupancy']<=.5)
        mismatch=np.flatnonzero(actual!=(mask!=0))
        carried=(np.abs(before['seen']*1e9-stamp)<.5)&(before['confidence']>.5)&(after['occupancy']<=.5)
        carry_mismatch=np.flatnonzero(actual!=((mask!=0)|carried))
        checks.append(dict(source_ns=stamp,packet_receipt_ns=meta['receipt_ns'],post_revision=maps.versions[vi]['revision'],before_record_ns=maps.versions[vi-1]['ros_ns'],post_record_ns=maps.versions[vi]['ros_ns'],mismatched_cells=int(len(mismatch)),target_mismatches=[i for i in mismatch.tolist() if i in target_ids],already_same_stamp_cells=int(carried.sum()),after_carry_mismatches=carry_mismatch.tolist(),carry_targets=[i for i in np.flatnonzero(carried).tolist() if i in target_ids],mismatch_detail=[dict(cell=int(i),predicted=bool(mask[i]),actual=bool(actual[i]),before_seen_ns=int(round(before['seen'][i]*1e9))) for i in mismatch[:50]]))
        # A mismatch anywhere prevents treating this packet as a qualified replay.
        if len(mismatch):missing.append(dict(source_ns=stamp,cells=mismatch[:50].tolist()))
        upper=max(stamp,int(maps.versions[vi]['ros_ns']))
        for cell in target_ids:
            if actual[cell]:events.append(dict(cell=cell,sensors_certain=int(mask[cell]) if not len(mismatch) else 0,sensors_possible=int(mask[cell]) if not len(mismatch) else 255,source_ns=stamp,write_lower_ns=stamp,write_upper_ns=upper,revision=maps.versions[vi]['revision'],head_attribution_qualified=not len(mismatch)))
    # Actual FREE writes are directly visible in immutable native map fields.
    # If an intermediate callback cannot be reconstructed, preserve an honest
    # sensor-attribution interval instead of discarding that actual write.
    for stamp in sorted(set(post)-matched):
        vi=post[stamp];after=maps.fields(maps.versions[vi]);upper=int(maps.versions[vi]['ros_ns'])
        if upper<stamp:raise RuntimeError('Legacy write upper clock precedes acquisition')
        for cell in target_ids:
            if abs(after['seen'][cell]*1e9-stamp)<.5 and after['confidence'][cell]>.5 and after['occupancy'][cell]<=.5:
                events.append(dict(cell=cell,sensors_certain=0,sensors_possible=255,source_ns=stamp,write_lower_ns=stamp,write_upper_ns=upper,revision=maps.versions[vi]['revision'],head_attribution_qualified=False))
    if any(int(e['write_upper_ns'])<e['source_ns'] for e in events):raise RuntimeError('Invalid legacy observation clock bound')
    save(OUT/'VA'/tag/'write_replay.json',dict(qualified=not missing,interval_bounds_qualified=True,events=events,checks=checks,unreconciled=missing,
        unresolved_head_write_events=sum(not e['head_attribution_qualified'] for e in events),
        scope='Full33212-cell native free-traversal reconciliation for each target-writing packet. Legacy actual write time is bounded by acquisition and post-mutation immutable snapshot record; no nearest-map join.'))
    return events,not missing

def run():
    causes();lib=kernel();rows=[]
    for tag in NEW:
        events,qualified=writes(tag,lib)
        for i,r in enumerate(json.loads((R23/'VisCDF_online'/tag/'D4.json').read_text())['rows']):
            s=r['selected'];start=s['ros_ns'];end=start+3_000_000_000;sid=s['selected_sensor'];ids=point_ids(s['points'])
            for j,cell in enumerate(ids):
                relevant=[e for e in events if e['cell']==cell]
                def hit(chosen,certain):
                    return any((not chosen or e['sensors_certain' if certain else 'sensors_possible']&(1<<sid)) and ((start<=e['write_lower_ns'] and e['write_upper_ns']<=end) if certain else (e['write_upper_ns']>=start and e['write_lower_ns']<=end)) for e in relevant)
                rows.append(dict(tag=tag,selection=i+1,point=j+1,cell=int(cell),sensor=sid,prediction=float(s['heads'][j][sid+1]),
                    any_certain=hit(False,True),any_possible=hit(False,False),selected_certain=hit(True,True),selected_possible=hit(True,False),replay_qualified=qualified))
        print('VA old native write replay',tag,'qualified',qualified,flush=True)
    edges=[-float('inf'),0.,.05,.1,.25,.5,1.,float('inf')];bins=[]
    for a,b in zip(edges[:-1],edges[1:]):
        v=[r for r in rows if a<=r['prediction']<b];n=len(v)
        bins.append(dict(bin=str(a)+'..'+str(b),n=n,any_interval=None if not n else [sum(r[k] for r in v)/n for k in ('any_certain','any_possible')],selected_interval=None if not n else [sum(r[k] for r in v)/n for k in ('selected_certain','selected_possible')]))
    save(OUT/'VA/selected_then_seen.json',dict(rows=rows,bins=bins,points=len(rows),all_replay_qualified=all(r['replay_qualified'] for r in rows),legacy_time_interval_explicit=True,interval_bounds_qualified=True,head_uncertainty_explicit=True,scope='Actual native-map FREE writes give any-sensor bounds. Selected-sensor bounds widen to all eight possible sensors when whole-grid replay fails. Exact attribution is not claimed for these legacy events.'))

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    with allocation('VisCDF previous selections offline write analysis'):run()
