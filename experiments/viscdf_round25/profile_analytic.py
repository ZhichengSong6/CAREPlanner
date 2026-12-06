"""Instrument the existing analytic scorer; no optimization or policy change."""
import collections,contextlib,gzip,sys,types
import numpy as np
from round25_common import *
sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
from selection_states import lines
from frozen_view_state import FrozenMap

def run():
    import torch
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from analytic_view_score import AnalyticViewScore
    from a1_oracle import Oracle
    os.environ.update(CARE_AV_ANALYTIC_SCORE='true',CARE_VISCDF_AUDIT_LOG='false',CARE_VISCDF_ONLY_VIEW_SEARCH='false')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    limits=Oracle().limits
    runtime=PerSensorVisibilityRuntime(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),
       str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
       torch.device('cpu'),limits[:,0],limits[:,1],allow_nominal_proposals=True)
    full=runtime.model.full_model;totals=collections.defaultdict(int);stack=[]
    @contextlib.contextmanager
    def timed(name):
        began=time.perf_counter_ns();frame=[0];stack.append(frame)
        try:yield
        finally:
            elapsed=time.perf_counter_ns()-began;stack.pop();totals[name]+=elapsed-frame[0]
            if stack:stack[-1][0]+=elapsed
    def wrap(obj,name,category):
        original=getattr(obj,name)
        def instrument(*a,**kw):
            with timed(category):return original(*a,**kw)
        setattr(obj,name,instrument)
    from geometry_visibility_backend import AnalyticGeometry
    wrap(AnalyticGeometry,'_torch_planes','FK_and_plane_Jacobian')
    import per_sensor_visibility_runtime as ps
    wrap(ps,'fk_transform','FK_numpy')
    import check_visibility_self_occlusion as oc
    if hasattr(oc,'fk_transform'):wrap(oc,'fk_transform','FK_numpy')
    wrap(ps,'raycast_self_occlusion','self_occlusion_rays')
    wrap(ps,'raycast_self_occlusion_many','self_occlusion_rays')
    wrap(runtime,'_approach_order_geometry','filter_Python')
    wrap(torch.autograd,'grad','gradient_backward')
    sampled=[];windows=[];searches=[]
    for file in sorted((R24/'windows').glob('c634ava*/result.json')):
        r=json.loads(file.read_text());tag=r['tag'];lo=r['clock']['arm_clock_ns'];hi=r['clock']['cutoff_ros_ns'];folder=file.parent
        queries=[]
        for path in sorted((folder/'viscdf_audit').glob('queries_*.jsonl')):
            queries.extend(q for q in lines(path)if q.get('ros_ns')is not None and lo<=q['ros_ns']<=hi and q.get('role')!='selected_pose_measurement')
        chosen=np.linspace(0,len(queries)-1,min(8,len(queries)),dtype=int)
        receipts=json.loads((folder/'map_receipt_join.json').read_text())['rows'];receipts=sorted([r for r in receipts if r['receipt']['node']=='/trajectory_vbc_selector_node'],key=lambda r:r['receipt']['received_wall_ns'])
        wall=np.asarray([r['receipt']['received_wall_ns']for r in receipts],np.int64)
        pairs=np.genfromtxt(R24/'windows/timing'/tag/'clock_pairs.csv',delimiter=',',names=True,dtype=np.int64);offset=pairs['wall_unix_ns']-pairs['monotonic_ns']
        local=[]
        for k in chosen:
            query=queries[k];x=torch.tensor(query['inputs_p_then_q'],dtype=torch.float32,requires_grad=True);heads=query['head_ids'];totals.clear();began=time.perf_counter_ns()
            a=np.searchsorted(wall,query['monotonic_ns']+int(offset.min())-5000,side='right')-1;b=np.searchsorted(wall,query['monotonic_ns']+int(offset.max())+5000,side='right')-1
            if a<0 or a!=b:continue
            receipt=receipts[a];frozen=FrozenMap(dict(snapshot_folder=str(folder),snapshot_sha256=receipt['snapshot_sha256'],snapshot_key=receipt['snapshot_key'],actual_query_sim_ns=int(receipt['receipt']['query_sim_ns']),map_receipt=receipt))
            def external(points,q,sid):
                with timed('scene_known_occupied_rays'):return frozen.external(runtime,points,q,sid)
            runtime.external_occlusion_check=external
            totals.clear();began=time.perf_counter_ns()
            with timed('model_Python_and_tensor_ops'):
                if heads==[0]:value=full.forward_union(x)
                elif heads==list(range(1,9)):value=full.forward_sensors(x)
                elif heads==list(range(9)):value=full(x)
                elif len(heads)==1:value=full.forward_sensor(x,heads[0]-1)
                else:raise RuntimeError('Unknown actual queried head set')
            gradient=torch.autograd.grad(value.min(),x)[0][:,3:];elapsed=time.perf_counter_ns()-began
            timing=dict(totals);timing['unattributed_Python']=elapsed-sum(timing.values())
            if min(timing.values())<0:raise RuntimeError('Overlapping profiler categories')
            grad=gradient.detach().numpy().reshape(-1);row=dict(tag=tag,original_query_sequence=query['sequence'],heads=heads,points=len(x),
                  elapsed_ms=elapsed/1e6,exclusive_ms={n:v/1e6 for n,v in timing.items()},gradient=grad.tolist(),gradient_zero=bool(np.linalg.norm(grad)<=1e-12),
                  external_scene_callback_enrolled=getattr(runtime,'external_occlusion_check',None)is not None)
            sampled.append(row);local.append(row)
        prepared=json.loads((folder/'prepared.json').read_text());rt=Path(prepared['folder'])/'baseline/fixed/runtime'
        trace=list(lines(rt/'outputs/cdf_model_ab'/(tag+'_observation.jsonl')))
        starts={x['fields']['generation_event_id']:x for x in trace if x['stage']=='generation_started'}
        for t in trace:
            if t['stage']!='generated'or t['fields'].get('generation_event_id')not in starts:continue
            begin=starts[t['fields']['generation_event_id']];a=round(begin['monotonic_s']*1e9);b=round(t['monotonic_s']*1e9)
            if not lo<=t.get('ros_ns',round(t.get('ros_s',-1)*1e9))<=hi:
                # Trace walltime remains authoritative for a complete search;
                # source query rows are already clipped to the actual window.
                pass
            used=[q for q in queries if a<=q['monotonic_ns']<=b]
            searches.append(dict(tag=tag,generation_id=t['fields']['generation_event_id'],wall_s=(b-a)/1e9,
                 completed_search_calls_inside_window=len(used),point_pairs=sum(len(q['inputs_p_then_q'])for q in used),reported_compute_ms=t['fields']['compute_ms']))
        windows.append(dict(tag=tag,queries=len(queries),sampled_queries=len(local),recorded_query_ms_p50=float(np.percentile([q['model_ns']/1e6 for q in queries],50)),recorded_query_ms_p99=float(np.percentile([q['model_ns']/1e6 for q in queries],99))))
        print('AP sampled',tag,len(local),flush=True)
    names=sorted({k for r in sampled for k in r['exclusive_ms']});aggregate={n:dict(mean_ms=float(np.mean([r['exclusive_ms'].get(n,0.)for r in sampled])),p50_ms=float(np.median([r['exclusive_ms'].get(n,0.)for r in sampled])))for n in names}
    zero=sum(r['gradient_zero']for r in sampled);directions=[]
    for a,b in zip(sampled[:-1],sampled[1:]):
        ga=np.asarray(a['gradient']);gb=np.asarray(b['gradient'])
        if ga.shape==gb.shape and np.linalg.norm(ga)>1e-12 and np.linalg.norm(gb)>1e-12:
            directions.append(float(ga@gb/(np.linalg.norm(ga)*np.linalg.norm(gb)))>1-1e-6)
    save(OUT/'AP/results.json',dict(windows=windows,searches=searches,sampled_queries=sampled,exclusive_time_summary=aggregate,
         gradient_zero_fraction=zero/len(sampled),consecutive_sample_same_direction_fraction=None if not directions else sum(directions)/len(directions),
         scene_ray_scope='Original first_blocker against occupied centers in the unique last actually consumed private map at each sampled query completion. Ambiguous map timing samples are skipped. This is a frozen-map profiler, not a replay of the original asynchronous external map callback.',
         sampling='8 evenly spaced original in-window planner queries per window, up to72; exact recorded p/q and head sets. Input-gradient min objective, CPU2 threads. Profiling timers add overhead; original D3 timing reported separately.',
         gradient_scope='Zero-gradient fraction measured on fixed real query samples. Consecutive sample alignment is descriptive, not proof of identical adjacent optimizer updates.',
         binary_occlusion_behavior='Blocked branch returns min(score,-1e-6), giving exactly zero derivative whenever a positive score is capped; no derivative through the binary intersection decision.',
         torch_threads=torch.get_num_threads(),production_code_changed=False))

if __name__=='__main__':
    with allocation('Round25 analytic scorer profiling without optimization'):run()
