"""Preregister, extract causal saved inputs, then measure actual deployment APIs."""
import argparse,platform,sys,types
import numpy as np
from round26_common import *

TAGS=['c637etp010e1retry1','c637etp010e1retry2']
def plan():
    value=dict(round=28,seed=2026112620,pairs=10000,repetitions=5,warmup=30,
        methods=['V1_all9_CPU','AV-A_existing_all9_FOV_primitive_LOS','EtP_O3_all8_plus_union'],
        single_query='One saved actual1ms post-state q plus one seeded UNKNOWN center from the latest preceding published50mm tracking map in each of two retained complete Round27 windows;5000 per window. Identical ordered inputs for all methods.',
        maps='Published causal map, not claimed to be a replay of planner-consumed versions. Native maps and physical poses remain hashed input evidence.',
        device='ncdf_l4c CPU; torch intra2 inter2; MKL/OMP/OpenBLAS2; online all9 forward; no backward timing in the single-query result',
        timing='Inputs and map reconstruction excluded; any runtime known-occupied callback included. Original scorer and batch APIs unchanged; no cross-method semantic/accuracy equivalence claimed.',
        decision='EtP gain workload:32 uniformly sampled candidates at each retained decision-start snapshot; all box UNKNOWN cells, fixed chunk256, original filter plus O3 gain. Repeated5 times; route signing excluded (not a native ROS replay).',
        F0L_complete_decision_status='Required but currently blocked: old exact decision maps/full generation inputs were retired under approved retention. Retained model query summaries cannot substitute for a complete search. Mark missing rather than infer whole-search latency from query counts.',
        output='Every individual timing saved; p50,p99,max recomputed. Per-repetition and pooled tables. Warmup excluded. Host lease held for entire measurement.',
        V1_label_scope='Training frustum and range only, no self/scene occlusion',wall_ns=time.time_ns(),source_sha256=sha(__file__))
    immutable(OUT/'SPD/plan.json',value)
    save(OUT/'SPD/plan_sha.json',dict(sha256=sha(OUT/'SPD/plan.json'),wall_ns=time.time_ns()))
    print('SPD preregistration',sha(OUT/'SPD/plan.json'),flush=True)

def configure(load_torch=True):
    scripts=FROZEN_AVX/'src/care_visibility_cdf/scripts';sys.path[:0]=[str(scripts),
        str(WORKTREE/'experiments/viscdf_round25'),str(ROOT/'devel/lib/python3/dist-packages'),
        '/opt/ros/noetic/lib/python3/dist-packages','/usr/lib/python3/dist-packages']
    os.environ.update(ROS_PACKAGE_PATH=str(FROZEN_AVX/'src')+':/opt/ros/noetic/share',
        CARE_VISCDF_AUDIT_LOG='false',CARE_BACKEND_AUDIT_FILE='',CARE_VISCDF_ONLY_VIEW_SEARCH='false')
    if not load_torch:return None
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    return torch

def extract():
    if not(OUT/'SPD/plan.json').exists():raise RuntimeError('Plan SHA must precede extraction/measurement')
    configure(load_torch=False)
    from window_score import PHYSICS,native_grids
    rng=np.random.RandomState(2026112620);inputs=[];q=[];p=[];map_ids=[];grids=[];states=[]
    for tag in TAGS:
        folder=R27/'windows'/tag;prep=json.loads((folder/'prepared.json').read_text());result=json.loads((folder/'result.json').read_text())
        run=Path(result['raw_run_directory']);bag=run/'geometry_observations.bag';maps=native_grids(bag)
        stamps=np.asarray([r[0]for r in maps],np.int64);base=len(grids);grids.extend(r[2]for r in maps)
        phy=np.memmap(folder/'physics.bin',dtype=PHYSICS,mode='r');lo=result['clock']['arm_clock_ns'];hi=lo+60_000_000_000
        good=np.flatnonzero((phy['ns']>=lo)&(phy['ns']<=hi));chosen=good[np.linspace(0,len(good)-1,5000,dtype=int)]
        centers=np.column_stack(np.unravel_index(np.arange(33212),(38,38,23)))*.05+[-.95,-.95,0.]
        for at in chosen:
            mid=int(np.searchsorted(stamps,phy['ns'][at],side='right')-1)
            if mid<0:raise RuntimeError('Missing preceding real map')
            unknown=np.flatnonzero(maps[mid][2]==0)
            if not len(unknown):raise RuntimeError('No UNKNOWN query target in saved map')
            q.append(phy['states'][at,14:21].copy());p.append(centers[rng.choice(unknown)]);map_ids.append(base+mid)
        vf=folder/'viscdf_audit';snapshot=vf/'etp_snapshot_1.npz';event=next(json.loads(l)for l in(vf/'etp_progress.jsonl').read_text().splitlines()if json.loads(l)['kind']=='decision_started')
        with np.load(snapshot)as z:unknown=z['unknown'].copy();occupied=z['occupied'].copy();identity=json.loads(str(z['map_identity']))
        observer=json.loads((folder/'world_observer.json').read_text());world=observer['source_world']
        states.append(dict(tag=tag,q=event['q'],map_identity=identity,world=world,snapshot=str(snapshot)))
        inputs.extend(dict(file=str(f),sha256=sha(f))for f in[folder/'physics.bin',bag,snapshot,Path(world),vf/'etp_progress.jsonl'])
        print('SPD causal inputs',tag,'5000 pairs',len(maps),'maps',flush=True)
    order=rng.permutation(10000);data=OUT/'SPD/inputs.npz'
    np.savez_compressed(data,q=np.asarray(q)[order],p=np.asarray(p)[order],map_ids=np.asarray(map_ids)[order],grids=np.asarray(grids,np.uint8))
    save(OUT/'SPD/inputs.json',dict(file=str(data),sha256=sha(data),pairs=10000,states=states,inputs=inputs,plan_sha256=sha(OUT/'SPD/plan.json')))

def summary(values):
    a=np.asarray(values,float)
    return dict(n=len(a),p50_ms=float(np.percentile(a,50)),p99_ms=float(np.percentile(a,99)),max_ms=float(np.max(a)))

def measure():
    torch=configure();record=json.loads((OUT/'SPD/inputs.json').read_text());data=Path(record['file'])
    if sha(data)!=record['sha256']:raise RuntimeError('SPD frozen input hash differs')
    with np.load(data)as z:q=z['q'].copy();p=z['p'].copy();mid=z['map_ids'].copy();grids=z['grids'].copy()
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from r1_visibility_model import load_r1_checkpoint
    from a1_oracle import Oracle
    # Same final EtP geometry implementation and cache as its audited overlay.
    selected=json.loads((OUT/'ETP/active_build.json').read_text());manifest=json.loads(Path(selected['manifest']).read_text())
    tree=Path(manifest['source_tree']);sys.path.insert(0,str(tree/'src/care_visibility_cdf/scripts'))
    os.environ['CARE_ETP_NATIVE_CACHE']=manifest['EtP_native_cache']
    from etp_geometry_oracle import Oracle as EtPOracle
    from etp_oracle_gain import OracleGain
    from occupied_occlusion import first_blocker
    from validate_visibility_oracle import fk_transform,DEFAULT_JOINT_NAMES
    oracle=EtPOracle();limits=oracle.limits
    model,_=load_r1_checkpoint(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt','cpu');model=model.full_model
    os.environ['CARE_AV_ANALYTIC_SCORE']='true'
    runtime=PerSensorVisibilityRuntime(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),
        str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        torch.device('cpu'),limits[:,0],limits[:,1],allow_nominal_proposals=True)
    analytic=runtime.model.full_model
    if analytic.__class__.__name__!='AnalyticViewScore':raise RuntimeError('Actual AV-A scorer not selected')
    centers=np.column_stack(np.unravel_index(np.arange(33212),(38,38,23)))*.05+[-.95,-.95,0.]
    occupied={int(k):centers[grids[k]==2]for k in np.unique(mid)};current=[occupied[int(mid[0])]]
    def external(points,pose,sid):
        tf=fk_transform(runtime.sensor_chains[int(sid)],dict(zip(DEFAULT_JOINT_NAMES,pose)))
        return dict(blocked=any(first_blocker(tf[:3,3],point,current[0])is not None for point in points))
    runtime.external_occlusion_check=external
    gains=[OracleGain(oracle,s['world'])for s in record['states']]
    # Both retained worlds are empty-scene task010; enforce, never assume.
    if any(g.boxes for g in gains):raise RuntimeError('Single-query world lookup needs a per-pair world id for boxes')
    x=torch.as_tensor(np.column_stack((p,q)),dtype=torch.float32)
    methods=[('V1_all9_CPU',lambda j:model(x[j:j+1])),
        ('AV-A_existing_all9_FOV_primitive_LOS',lambda j:analytic(x[j:j+1])),
        ('EtP_O3_all8_plus_union',lambda j:gains[0].labels(q[j],p[j:j+1]))]
    all_results={};timing=OUT/'SPD/timings';timing.mkdir(exist_ok=True)
    for name,call in methods:
        target=timing/(name+'.npz')
        if target.exists():continue
        for j in range(30):current[0]=occupied[int(mid[j])];call(j)
        values=np.full((5,len(q)),np.nan);started=time.time_ns()
        for repeat in range(5):
            for j in range(len(q)):
                current[0]=occupied[int(mid[j])];began=time.perf_counter_ns();answer=call(j)
                values[repeat,j]=(time.perf_counter_ns()-began)/1e6
                if j%1000==999:
                    save(OUT/'SPD/progress.json',dict(method=name,repeat=repeat+1,pairs_done=j+1,wall_ns=time.time_ns()))
                    print('SPD',name,'repeat',repeat+1,'pairs',j+1,flush=True)
            np.savez_compressed(target.with_name(name+'.checkpoint.npz'),milliseconds=values)
        np.savez_compressed(target,milliseconds=values)
        save(target.with_suffix('.json'),dict(method=name,pooled=summary(values.ravel()),repetitions=[summary(v)for v in values],
            began_wall_ns=started,ended_wall_ns=time.time_ns(),inputs_sha256=sha(data),timings_sha256=sha(target)))
    decision=[]
    for i,state in enumerate(record['states']):
        with np.load(state['snapshot'])as z:unknown=z['unknown'].copy()
        rng=np.random.RandomState(2026112620);candidates=rng.uniform(limits[:,0],limits[:,1],size=(32,7));times=[];ray_times=[]
        gains[i].evaluate(candidates[0],unknown,state['map_identity'])
        for repeat in range(5):
            began=time.perf_counter_ns();ray=0.
            for pose in candidates:
                t=time.perf_counter_ns();gains[i].evaluate(pose,unknown,state['map_identity']);ray+=(time.perf_counter_ns()-t)/1e6
            times.append((time.perf_counter_ns()-began)/1e6);ray_times.append(ray)
        decision.append(dict(tag=state['tag'],method='EtP_O3_gain32_workload',candidates=32,unknown_cells=len(unknown),
            full_gain_batch=summary(times),individual_ms=times,ray_ms=ray_times,
            scope='Complete32-candidate gain computation only; original route-filter/signoff and full baseline decision excluded and missing, not called an end-to-end search'))
    save(OUT/'SPD/decision.json',dict(rows=decision,F0L_end_to_end=None,EtP_end_to_end=None,
        missing='No restored complete frozen F0L search input; gain-only workload does not substitute for full selection/signoff decision'))
    results=[json.loads(f.read_text())for f in timing.glob('*.json')]
    save(OUT/'SPD/results.json',dict(single_query=results,decision=decision,qualified=False,partial=True,
        missing=['Complete F0L selection decision timing','Complete EtP filtering/ranking/route-signoff decision timing'],
        hardware=dict(cpu=platform.processor(),cpuinfo=Path('/proc/cpuinfo').read_text().split('model name',1)[-1].splitlines()[0],
            torch=torch.__version__,threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),MKL=torch.backends.mkl.is_available()),
        plan_sha256=sha(OUT/'SPD/plan.json'),inputs_sha256=sha(data),source_sha256=sha(__file__),
        limitation='Identical real saved(q,p,map) single-query workload; method semantics differ. V1 labels exclude occlusion. Gain-only32xUNKNOWN cost is explicit, not a complete decision claim.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','extract','measure']);a=p.parse_args()
    if a.action=='plan':plan()
    else:
        with allocation('Round28 SPD '+a.action+'; exclusive offline, no Gazebo'):
            extract()if a.action=='extract'else measure()
