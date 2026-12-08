"""Preregistered query-distribution and batch timing, isolated from simulations."""
import argparse,gzip,platform,sys
import numpy as np
from round26_common import *
from speed28 import configure,summary

def labels9(gain,q,points):
    heads=gain.labels(q,points)
    return np.column_stack((heads.any(axis=1),heads))

def setup():
    torch=configure()
    m=json.loads(Path(json.loads((OUT/'ETP/active_build.json').read_text())['manifest']).read_text())
    sys.path.insert(0,str(Path(m['source_tree'])/'src/care_visibility_cdf/scripts'))
    os.environ['CARE_ETP_NATIVE_CACHE']=m['EtP_native_cache']
    from etp_geometry_oracle import Oracle
    from etp_oracle_gain import OracleGain
    from r1_visibility_model import load_r1_checkpoint
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    oracle=Oracle();limits=oracle.limits
    model,_=load_r1_checkpoint(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt','cpu')
    os.environ['CARE_AV_ANALYTIC_SCORE']='true'
    runtime=PerSensorVisibilityRuntime(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),torch.device('cpu'),limits[:,0],limits[:,1],allow_nominal_proposals=True)
    assert runtime.model.full_model.__class__.__name__=='AnalyticViewScore'
    return torch,oracle,OracleGain,model.full_model,runtime

def extract():
    assert(OUT/'SPD/plan29.json').exists()
    torch,oracle,Gain,model,runtime=setup();rng=np.random.RandomState(2026112620)
    old={k:v for k,v in np.load(R28/'SPD/inputs.npz').items()};centers=np.column_stack(np.unravel_index(np.arange(33212),(38,38,23)))*.05+[-.95,-.95,0.]
    # Uniform layer remains the preserved Round28 experiment. This construction
    # conditions saved physical poses on real frusta. This stratum includes
    # FREE and UNKNOWN centers, as required by the user frustum-only definition.
    qq=[];pp=[];mm=[];sources=[]
    for j in np.linspace(0,len(old['q'])-1,400,dtype=int):
        q=old['q'][j];mid=int(old['map_ids'][j]);u=centers;heads,_=oracle.frames(q[None])
        local=np.einsum('sji,nsj->nsi',heads[0,:,:3,:3],u[:,None]-heads[0,:,:3,3]);x,y,z=np.moveaxis(local,-1,0)
        visible=((abs(x)<=z*np.tan(oracle.hfov/2))&(abs(y)<=z*np.tan(oracle.vfov/2))&(z>=.02)&(z<=.75)).any(axis=1)
        good=np.flatnonzero(visible)
        if not len(good):continue
        selected=rng.choice(good,size=min(50,len(good)),replace=False)
        for p in u[selected]:qq.append(q);pp.append(p);mm.append(mid);sources.append(int(j))
        if len(qq)>=10000:break
    if len(qq)<10000:raise RuntimeError('Insufficient distinct frustum-conditioned pairs; no artificial duplication')
    np.savez_compressed(OUT/'SPD/inside_frustum.npz',q=qq[:10000],p=pp[:10000],map_ids=mm[:10000],source_rows=sources[:10000])
    records=[];worlds=[];occupied=[];provenance=[]
    for p in sorted((OUT/'decision_audit').glob('c639g*/published_decision_payloads.json.gz')):
        tag=p.parent.name;payload=json.loads(gzip.decompress(p.read_bytes()));r=json.loads((OUT/'windows'/tag/'world_observer.json').read_text());world=r['source_world'];wid=len(worlds);worlds.append(world)
        from map_codec29 import decode
        index=json.loads((p.parent/'consumed_float_maps.index.json').read_text())['rows'];raw,_=next(decode(p.parent/'consumed_float_maps.sblocks',index[:1]))
        occ=np.ndarray((33212,),'<f4',buffer=raw,offset=57+28,strides=(135,))>.5;occupied.append(centers[occ])
        for query in payload['queries']:
            for k,row in enumerate(query['inputs_p_then_q']):records.append((row,wid,tag,query.get('sequence'),k))
        provenance.append(dict(file=str(p),sha256=sha(p),world=world,world_sha256=sha(world),conditioning_occupied_snapshot_sha256=index[0]['sha256']))
    chosen=rng.choice(len(records),10000,replace=len(records)<10000);selected=[records[j]for j in chosen];values=np.asarray([r[0]for r in selected])
    np.savez_compressed(OUT/'SPD/actual_targets.npz',q=values[:,3:],p=values[:,:3],world_ids=[r[1]for r in selected])
    save(OUT/'SPD/input_sources29.json',dict(inside_pairs=10000,inside_unique_physical_source_rows=len(set(sources[:10000])),actual_available_pairs=len(records),actual_sampled_pairs=10000,actual_distinct_selected_indices=len(set(chosen.tolist())),actual_pair_identities=[dict(tag=r[2],query_sequence=r[3],pair_index=r[4])for r in selected],worlds=worlds,occupied=[p.tolist()for p in occupied],sources=provenance,known_map_scope='For latency benchmarking only, actual-target stratum uses each window first retained planning-consumed snapshot occupancy. It is not claimed to be the map paired with a VisCDF query; that binding is unpublished. No temporal replay or visibility-accuracy inference.',old_uniform_inputs_sha256=sha(R28/'SPD/inputs.npz')))
    print('SPD_INPUTS',len(qq[:10000]),len(records),flush=True)

def batches(tag,online_only=False):
    import io,zipfile
    torch,oracle,Gain,model,runtime=setup()
    with zipfile.ZipFile(OUT/'paper_windows/round29'/(tag+'.zip'))as z:
        snap=np.load(io.BytesIO(z.read('window/viscdf_audit/etp_snapshot_1.npz')))
        events=[json.loads(l)for l in z.read('window/viscdf_audit/etp_progress.jsonl').splitlines()]
        world=json.loads(z.read('window/world_observer.json'))['source_world']
        pose=np.asarray(next(r for r in events if r['kind']=='decision_started')['q'])
        unknown=snap['unknown'].copy()
    sizes=set()if online_only else{1,32,1024};hist={}
    for p in(OUT/'decision_audit').glob('c639g*/published_decision_payloads.json.gz'):
        for query in json.loads(gzip.decompress(p.read_bytes()))['queries']:
            k=str(len(query['inputs_p_then_q']));hist[k]=hist.get(k,0)+1;sizes.add(int(k))
    original=OUT/'SPD/batches29.json'
    if online_only:
        measured={r['batch']for r in json.loads(original.read_text())['rows']if r['method']=='V1'}
        sizes-=measured
    gain=Gain(oracle,world);rng=np.random.RandomState(2026112620);rows=[]
    def benchmark(name,call,n,scope):
        call();times=[];check=[]
        for repeat in range(5):
            start=time.perf_counter_ns();answer=call();times.append((time.perf_counter_ns()-start)/1e6);check.append(float(answer))
        rows.append(dict(method=name,batch=n,scope=scope,summary=summary(times),milliseconds=times,output_checksum=check))
        print('SPD_BATCH',name,n,summary(times)['p50_ms'],flush=True)
    for size in sorted(sizes):
        points=unknown[rng.choice(len(unknown),size,replace=size>len(unknown))];x=torch.as_tensor(np.column_stack((points,np.tile(pose,(size,1)))),dtype=torch.float32)
        benchmark('V1',lambda:model(x).detach().sum().item(),size,'One actual saved pose; UNKNOWN points from one decision-start snapshot; all9 outputs')
        benchmark('O3',lambda:labels9(gain,pose,points).sum(),size,'Same pose/points; all8 binary sensor labels plus explicit union')
    candidates=rng.uniform(oracle.limits[:,0],oracle.limits[:,1],size=(32,7))
    def neural_workload():
        total=0.
        for q in candidates:
            for start in range(0,len(unknown),1024):
                p=unknown[start:start+1024];x=torch.as_tensor(np.column_stack((p,np.tile(q,(len(p),1)))),dtype=torch.float32);total+=model(x).detach().sum().item()
        return total
    if not online_only:
        benchmark('V1_32xUNKNOWN',neural_workload,32*len(unknown),'32 candidate poses times all workspace UNKNOWN; neural chunks1024, no sampling/filter/signoff cost')
        benchmark('O3_32xUNKNOWN',lambda:sum(labels9(gain,q,unknown).sum()for q in candidates),32*len(unknown),'Same candidates/UNKNOWN; actual EtP O3 chunk256, explicit union, no route/filter/signoff cost')
    save(OUT/'SPD'/('batches29_online_supplement.json'if online_only else'batches29.json'),dict(rows=rows,source_tag=tag,core_sha256=sha(OUT/'paper_windows/round29'/(tag+'.zip')),actual_online_batch_histogram=hist,original_batch_sha256=sha(original)if online_only else None,unknown_count=len(unknown),candidates=candidates.tolist(),neural_chunk=1024,O3_chunk=256,neural_labels='Learned frustum/range only, no occlusion',gradient_status='Pending required user clarification; no gradient timing inferred from forward costs'))

def measure(layer):
    torch,oracle,Gain,model,runtime=setup();record=json.loads((OUT/'SPD/input_sources29.json').read_text());old={k:v for k,v in np.load(R28/'SPD/inputs.npz').items()}
    data=np.load(OUT/'SPD'/('inside_frustum.npz'if layer=='inside'else'actual_targets.npz'));q=data['q'];p=data['p'];x=torch.as_tensor(np.column_stack((p,q)),dtype=torch.float32)
    worlds=record['worlds']if layer=='actual'else[json.loads((R28/'SPD/inputs.json').read_text())['states'][0]['world']]
    gains=[Gain(oracle,w)for w in worlds];ids=data['world_ids']if layer=='actual'else np.zeros(len(q),int)
    centers=np.column_stack(np.unravel_index(np.arange(33212),(38,38,23)))*.05+[-.95,-.95,0.]
    occupied=[np.asarray(r,float).reshape(-1,3)for r in record['occupied']]if layer=='actual'else{int(k):centers[old['grids'][k]==2]for k in np.unique(data['map_ids'])}
    current=[None]
    from occupied_occlusion import first_blocker
    from validate_visibility_oracle import fk_transform,DEFAULT_JOINT_NAMES
    def external(points,pose,sid):
        tf=fk_transform(runtime.sensor_chains[int(sid)],dict(zip(DEFAULT_JOINT_NAMES,pose)))
        return dict(blocked=any(first_blocker(tf[:3,3],point,current[0])is not None for point in points))
    runtime.external_occlusion_check=external
    methods=[('V1',lambda j:model(x[j:j+1])),('analytic',lambda j:runtime.model.full_model(x[j:j+1])),('O3',lambda j:labels9(gains[int(ids[j])],q[j],p[j:j+1]))]
    for name,call in methods:
        target=OUT/'SPD/timings29'/(layer+'_'+name+'.npz');target.parent.mkdir(exist_ok=True)
        if target.exists():continue
        for j in range(30):current[0]=occupied[int(ids[j])if layer=='actual'else int(data['map_ids'][j])];call(j)
        values=np.zeros((5,len(q)));started=time.time_ns()
        for repeat in range(5):
            for j in range(len(q)):
                current[0]=occupied[int(ids[j])if layer=='actual'else int(data['map_ids'][j])]
                t=time.perf_counter_ns();answer=call(j);values[repeat,j]=(time.perf_counter_ns()-t)/1e6
                if(j+1)%1000==0:print('SPD',layer,name,repeat+1,j+1,flush=True)
            np.savez_compressed(target.with_suffix('.checkpoint.npz'),milliseconds=values[:repeat+1])
        np.savez_compressed(target,milliseconds=values)
        save(target.with_suffix('.json'),dict(layer=layer,method=name,pooled=summary(values.ravel()),repetitions=[summary(v)for v in values],start_wall_ns=started,end_wall_ns=time.time_ns(),inputs_sha256=sha(OUT/'SPD'/('inside_frustum.npz'if layer=='inside'else'actual_targets.npz')),times_sha256=sha(target),hardware=dict(cpu=platform.processor(),torch=torch.__version__,threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),MKL=torch.backends.mkl.is_available())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['extract','inside','actual','batch','online_batch']);p.add_argument('--tag',default='c639eg06023e1');a=p.parse_args()
    with allocation('Round29 SPD '+a.action+' exclusive offline'):
        extract()if a.action=='extract'else batches(a.tag,a.action=='online_batch')if a.action in('batch','online_batch')else measure(a.action)
