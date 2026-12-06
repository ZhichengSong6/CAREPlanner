"""Exercise the real shared V1, random chooser and frozen geometric fallback."""
import sys,types,threading
import numpy as np
from round25_common import *
sys.path[:0]=[str(WORKTREE/'src/care_visibility_cdf/scripts'),str(ROOT/'devel/lib/python3/dist-packages'),'/opt/ros/noetic/lib/python3/dist-packages']

def run():
    os.environ['ROS_PACKAGE_PATH']=str(WORKTREE/'src')+':/opt/ros/noetic/share'
    import torch,rospy
    from a1_oracle import Oracle
    from frozen_view_state import FrozenMap,Stamp
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from random_view_online import runtime_generate
    from rolling_visibility_guidance import rolling_visibility_target,RollingVisibilityGuidance
    from r1_visibility_model import PrivateTailCDF,HierarchicalUnionView
    from viscdf_query_audit import selected
    from vbc_blocker_aware_acquisition_impl import BlockerAwareVisibilityAcquisitionWaypointNode as Node
    from observation_identity import observation_token,observation_region_token
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    log=TMP/('AVX_scope_'+str(time.time_ns()));log.mkdir()
    os.environ.update(CARE_AV_RANDOM_VIEW='true',CARE_AV_GEOMETRIC_GUIDANCE='false',CARE_AV_ANALYTIC_SCORE='false',CARE_VISCDF_ONLY_VIEW_SEARCH='false',CARE_VISCDF_AUDIT_LOG='true',CARE_VISCDF_AUDIT_DIR=str(log),ROS_PACKAGE_PATH=str(WORKTREE/'src')+':/opt/ros/noetic/share')
    oracle=Oracle();args=(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),
        str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        torch.device('cpu'),oracle.limits[:,0],oracle.limits[:,1])
    runtime=PerSensorVisibilityRuntime(*args,allow_nominal_proposals=True)
    bundle=(runtime.model,runtime.checkpoint)
    runtime=PerSensorVisibilityRuntime(*args,allow_nominal_proposals=True,r1_bundle=bundle)
    assert isinstance(runtime.model.full_model,PrivateTailCDF)and runtime.model.full_model is bundle[0].full_model
    state=next(r for r in json.loads((OUT/'VQ/states.json').read_text())['rows']if r['restorable']);frozen=FrozenMap(state)
    class Owner:
        def snapshot(self):return frozen.occupied,frozen.ns/1e9
        def candidate_check(self,p,q,s):return frozen.external(runtime,p,q,s)
    owner=Owner();runtime.external_occlusion_check=owner.candidate_check
    stream=runtime.model.full_model._query_audit;before=stream.sequence
    # The actual chooser, with the original native filter and real private map.
    result=runtime_generate(runtime,state['points'],state['current_q'],state['current_q'])
    assert result['accepted']and stream.sequence==before
    node=Node.__new__(Node);node._per_sensor_runtime=runtime;node.device=torch.device('cpu');node.model=HierarchicalUnionView(runtime.model.full_model)
    node.clamp_q=True;node.q_min=runtime.q_min;node.q_max=runtime.q_max
    node.safety_margin_s=.3;node._sample_trajectory=lambda *unused:np.asarray(state['current_q'])
    # Rewind only this standalone test's RNG, never an online run.
    runtime._random_view_rng=np.random.RandomState(runtime._random_view_seed)
    waypoint=node._generate_active_set_waypoint(state['points'],types.SimpleNamespace(header=types.SimpleNamespace(stamp=Stamp(state['selected_ros_ns']))),0.,None)
    assert stream.sequence==before
    q=np.asarray(state['current_q']);goal=np.asarray(waypoint['q_vis']);mask=np.ones(7);sid=waypoint['per_sensor_selected_sensor_id']
    os.environ['CARE_AV_RANDOM_VIEW']='false'
    baseline=rolling_visibility_target(runtime,state['points'],q,goal,mask,sid,.05,True)
    os.environ['CARE_AV_RANDOM_VIEW']='true'
    random_guidance=rolling_visibility_target(runtime,state['points'],q,goal,mask,sid,.05,True)
    assert all(np.array_equal(baseline[k],random_guidance[k])for k in('target','gradient','q_eval'))
    assert baseline['value']==random_guidance['value']and baseline['backoff']==random_guidance['backoff']
    ob=dict(id=1,points=state['points'],q_vis=goal,q_vis_joint_mask=mask,per_sensor_selected_sensor_id=sid)
    published=dict(ob,observation_token=observation_token(ob),region_token=observation_region_token(ob))
    node.__dict__.update(frontier_steering_enabled=True,_obligations=[ob],_repair_stack=[1],_obligation_lock=threading.RLock(),
        _schedule_publish_lock=threading.RLock(),_frontier_lock=threading.RLock(),_latest_measured_q=q,_trace_measured=(q,1.),
        rolling_guidance_mode='drive',vbc_gated_frontier_step_enabled=True,frontier_vbc_escalation_enabled=True,
        _frontier_feedback_failures=0,frontier_vbc_escalation_after=3,frontier_gradient_eps=1e-6,
        frontier_escalated_step_inf=.1,frontier_step_inf=.05,_trace_published_target=published,_last_active_layer_ids=[1],
        _rolling_guidance=RollingVisibilityGuidance(),_guidance_feedback=None,_frontier_compute_count=0,_frontier_error_count=0)
    node._shared_path_candidate_ids=lambda by_id,active:list(by_id)
    old_now=rospy.Time.now;rospy.Time.now=staticmethod(lambda:Stamp(1_000_000_000))
    try:
        original=node._compute_visibility_frontier()
        assert original.get('guidance')is not None
        os.environ['CARE_AV_GEOMETRIC_GUIDANCE']='true';before_geometry=stream.sequence
        geometric=node._compute_visibility_frontier()
        assert stream.sequence==before_geometry and np.array_equal(geometric['target'],original['legacy_target'])
    finally:rospy.Time.now=old_now
    event=selected(runtime.model.full_model,'offline_test','offline_region',goal,state['points'],sid,[1.]*7,waypoint['per_sensor_hybrid']['selected_filter_receipt'])
    chosen=[json.loads(l)for p in log.glob('selected_*.jsonl')for l in p.open()]
    assert event and len(chosen)==1 and chosen[0]['filter_binding']['valid']and chosen[0]['source']=='viscdf'
    queries=[json.loads(l)for p in log.glob('queries_*.jsonl')for l in p.open()]
    assert all(r['role']in('guidance','selected_pose_measurement')for r in queries)
    save(OUT/'checks/AVX_scope.json',dict(passed=True,shared_V1_instance=True,random_selection_VisCDF_queries=0,
        original_guidance_bitwise_equal_with_random_flag=True,geometric_target_bitwise_equal_original_legacy_target=True,
        geometric_guidance_VisCDF_queries=0,D4_actual_V1_heads=True,direct_filter_binding=True,
        query_roles={k:sum(r['role']==k for r in queries)for k in('selection','guidance','selected_pose_measurement','unclassified')},
        logs=str(log),C2_equivalent=False,C2_reason='C2 globally replaced V1 including compatibility, other guidance callers, warmup and D4. No complete path equivalence is claimed.',
        source_sha256=sha(__file__),scope='Real production class methods on a ROS-free fixture and exact recorded map; not a task window.'))
    print('AVX shared V1, zero-query random selection and exact original geometry fallback PASS',flush=True)

if __name__=='__main__':run()
