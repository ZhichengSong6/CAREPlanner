"""Real frozen-map AV-R smoke with a checkpoint-load trap; no ROS actors."""
import sys,types
import numpy as np
from round25_common import *
sys.path[:0]=[str(WORKTREE/'src/care_visibility_cdf/scripts'),str(ROOT/'devel/lib/python3/dist-packages'),'/opt/ros/noetic/lib/python3/dist-packages']
os.environ['ROS_PACKAGE_PATH']=str(WORKTREE/'src')+':/opt/ros/noetic/share'

def run():
    import torch
    from a1_oracle import Oracle
    from frozen_view_state import FrozenMap,Stamp
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from random_view_online import runtime_generate
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    os.environ.update(CARE_AV_RANDOM_VIEW='true',CARE_AV_ANALYTIC_SCORE='false',CARE_VISCDF_ONLY_VIEW_SEARCH='false',CARE_VISCDF_AUDIT_LOG='false')
    def forbidden(*a,**kw):raise RuntimeError('AV-R attempted torch checkpoint loading')
    torch.load=forbidden
    oracle=Oracle();runtime=PerSensorVisibilityRuntime(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),
         str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
         torch.device('cpu'),oracle.limits[:,0],oracle.limits[:,1],allow_nominal_proposals=True)
    bundle=(runtime.model,runtime.checkpoint)
    runtime=PerSensorVisibilityRuntime(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),
         str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
         torch.device('cpu'),oracle.limits[:,0],oracle.limits[:,1],allow_nominal_proposals=True,r1_bundle=bundle)
    if runtime.model.full_model is not bundle[0].full_model:raise RuntimeError('Shared constructor did not preserve original full-model identity')
    state=next(r for r in json.loads((OUT/'VQ/states.json').read_text())['rows']if r['restorable']);frozen=FrozenMap(state)
    class OriginalMapOwner:
        def snapshot(self):return frozen.occupied,frozen.ns/1e9
        def candidate_check(self,p,q,s):return frozen.external(runtime,p,q,s)
    owner=OriginalMapOwner();runtime.external_occlusion_check=owner.candidate_check
    rows=[]
    for i in range(4):
        result=runtime_generate(runtime,state['points'],state['current_q'],state['current_q']);choice=result['random_search']
        rows.append(dict(accepted=result['accepted'],candidate_poses=choice['candidate_poses'],filter_calls=choice['filter_calls'],source=result['visibility_backend']))
    # Diagnostic nine-head outputs are native analytic values, visibly sourced;
    # no arbitrary zero-valued "VisCDF prediction" is manufactured.
    x=torch.tensor(np.c_[state['points'],np.repeat(np.asarray(state['current_q'])[None],len(state['points']),axis=0)],dtype=torch.float32)
    values=runtime.model.full_model(x)
    good=all(r['candidate_poses']<=4 and r['filter_calls']<=4 for r in rows)and torch.isfinite(values).all().item()and values.shape==(len(x),9)
    from vbc_deadline_waypoint_rolling_impl import RollingVbcDeadlineWaypointNode
    from r1_visibility_model import HierarchicalUnionView
    from viscdf_query_audit import attach,selected
    log=TMP/('AVR_adapter_'+str(time.time_ns()));log.mkdir();os.environ.update(CARE_VISCDF_AUDIT_LOG='true',CARE_VISCDF_AUDIT_DIR=str(log))
    attach(runtime.model.full_model);runtime._random_view_rng=np.random.RandomState(runtime._random_view_seed)
    node=RollingVbcDeadlineWaypointNode.__new__(RollingVbcDeadlineWaypointNode);node._per_sensor_runtime=runtime
    node.device=torch.device('cpu');node.safety_margin_s=.3;node.model=HierarchicalUnionView(runtime.model.full_model)
    node._sample_trajectory=lambda *unused:np.asarray(state['current_q'])
    waypoint=node._generate_active_set_waypoint(state['points'],types.SimpleNamespace(header=types.SimpleNamespace(stamp=Stamp(state['selected_ros_ns']))),0.,None)
    hybrid=waypoint['per_sensor_hybrid'];event=selected(runtime.model.full_model,'offline_test','offline_region',waypoint['q_vis'],state['points'],hybrid['selected_sensor_id'],[1.]*7,hybrid['selected_filter_receipt'])
    chosen=[json.loads(l)for p in log.glob('selected_*.jsonl')for l in p.open()]
    good=good and bool(event)and len(chosen)==1 and chosen[0]['filter_binding']['valid']and chosen[0]['source']=='random_native_filter_diagnostics'
    save(OUT/'checks'/os.environ.get('CARE_AVR_CHECK_RECEIPT','AVR_adapter.json'),dict(passed=good,checkpoint_load_trap=True,VisCDF_loads=0,VisCDF_queries=0,rows=rows,
        diagnostic_heads_source=runtime.model.full_model._audit_value_source,diagnostic_heads_shape=list(values.shape),
        real_waypoint_return_contract=True,unbundled_constructor_tested=True,production_shared_bundle_constructor_tested=True,
        direct_selected_filter_binding=chosen[0]['filter_binding'],offline_logs=str(log),
        source_sha256={n:sha(WORKTREE/'src/care_visibility_cdf/scripts'/n)for n in('random_view_search.py','random_view_online.py','random_view_model.py','r1_visibility_model.py','per_sensor_visibility_runtime.py')},
        scope='Unconstructed ROS-free runtime smoke; not a task or rehearsal result. Original measured-map callback and full native filter used.'))
    print('AV-R offline adapter',good,rows,flush=True)
    if not good:raise RuntimeError('Random adapter smoke failed')

if __name__=='__main__':run()
