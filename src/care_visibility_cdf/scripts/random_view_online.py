"""AV-R production adapter around the frozen offline/online random policy."""
import copy,json,math,os,time
from pathlib import Path
import numpy as np
from random_view_search import choose

def runtime_generate(runtime,points,q_zero,branch_seed=None):
    from validate_visibility_oracle import DEFAULT_SENSOR_FRAMES
    from viscdf_query_audit import QueryAudit
    if not hasattr(runtime,'_random_view_rng'):
        runtime._random_view_seed=int(os.environ.get('CARE_AV_RANDOM_SEED','2026120647'))
        runtime._random_view_rng=np.random.RandomState(runtime._random_view_seed)
        runtime._random_view_calls=0
    runtime._random_view_calls+=1
    checker=getattr(runtime,'external_occlusion_check',None);owner=getattr(checker,'__self__',None)
    occupied,stamp=(owner.snapshot()if owner is not None and hasattr(owner,'snapshot')else(None,0.))
    from visibility_ablation_scope import scope
    with scope(runtime.model,'selection')as stream:
        before=None if stream is None else getattr(stream.local,'last_record_sequence',0)
        choice=choose(runtime,points,runtime._random_view_rng,occupied)
        after=None if stream is None else getattr(stream.local,'last_record_sequence',0)
        if before!=after:raise RuntimeError('Random candidate choice queried VisCDF')
    if choice['candidate_poses']>4 or choice['filter_calls']>4:raise RuntimeError('AV-R search budget exceeded')
    geometry=None;sid=int(choice.get('selected_sensor',-1))
    if choice['found']:
        geometry=copy.deepcopy(choice['native_geometry']);original=geometry.get('audit_filter_receipt')
        geometry.update(accepted=True,reject_reason='AVR_any_target_native_witness',native_point_passes=choice['point_passes'])
        contract=dict(kind='AVR_any_target',native_all_points_filter_identity=None if original is None else dict(pid=original['pid'],sequence=original['sequence']),
            point_passes=choice['point_passes'],native_all_points_accepted=choice['native_geometry']['accepted'])
        from viscdf_filter_audit import record_filter
        record_filter(geometry,np.asarray(points,float).reshape(-1,3),np.asarray(choice['q']),sid,
            fov_pass=True,los_pass=True,contract=contract)
    if os.environ.get('CARE_VISCDF_AUDIT_LOG')=='true':
        folder=Path(os.environ['CARE_VISCDF_AUDIT_DIR']);folder.mkdir(exist_ok=True)
        record=dict(schema=1,pid=os.getpid(),sequence=runtime._random_view_calls,ros_ns=QueryAudit.stamp(),monotonic_ns=time.monotonic_ns(),
             seed=runtime._random_view_seed,branch_seed=None if branch_seed is None else np.asarray(branch_seed).tolist(),points=np.asarray(points).tolist(),
             known_map_stamp_s=stamp,choice=choice,VisCDF_queries=0,same_thread_query_before=before,same_thread_query_after=after,full_filter_cap=4,candidate_pose_cap=4)
        with(folder/('random_search_%d.jsonl'%os.getpid())).open('a')as f:f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
    found=bool(choice['found']);q=choice.get('q');mask=[1.]*7 if found else None
    return dict(enabled=True,accepted=found,selected_sensor_id=sid,selected_sensor_frame=DEFAULT_SENSOR_FRAMES[sid]if found else'none',
         selected_rank=1 if found else-1,selected_q_vis=q,selected_joint_mask=mask,selected_filter_receipt=None if geometry is None else geometry.get('audit_filter_receipt'),
         scalar_q_zero=np.asarray(q_zero).tolist(),union_q_zero=np.asarray(q_zero).tolist(),branch_seed_q=None if branch_seed is None else np.asarray(branch_seed).tolist(),
         ranking=[],rejected_sensor_ids=[],attempts=[]if not found else[dict(sensor_id=sid,q_candidate=q,geometry=geometry)],
         compute_ms=1000*choice['wall_s'],visibility_backend='AVR_uniform_native_filter',value_kind='native_geometry_witness',
         random_search=choice,config=dict(candidate_pose_cap=4,full_filter_call_cap=4,VisCDF_queries=0))

def make_waypoint(node,points,trajectory,sweep_time,received):
    import torch
    nominal=np.asarray(node._sample_trajectory(trajectory,max(0.,sweep_time-node.safety_margin_s)),float)
    hybrid=runtime_generate(node._per_sensor_runtime,points,nominal,nominal)
    if not hybrid['accepted']:raise RuntimeError('AV-R no visible feasible candidate within fixed budget')
    q=np.asarray(hybrid['selected_q_vis']);p=np.asarray(points,float).reshape(-1,3)
    # Preserve legacy compatibility/telemetry fields using the original native
    # analytic adapter. These diagnostics do not choose or optimize the pose.
    values=node._per_point_values(torch.tensor(p,dtype=torch.float32,device=node.device),torch.tensor(q[None],dtype=torch.float32,device=node.device))
    initial=node._per_point_values(torch.tensor(p,dtype=torch.float32,device=node.device),torch.tensor(nominal[None],dtype=torch.float32,device=node.device))
    f=float(np.min(values));epoch=trajectory.header.stamp.to_sec()
    return dict(active_set_points_xyz=p.tolist(),active_set_size=len(p),active_set_centroid_xyz=p.mean(axis=0).tolist(),q_deadline_nominal=nominal.tolist(),q_deadline_initial_clamped=False,q_zero=q.tolist(),q_vis=q.tolist(),q_vis_joint_mask=[1.]*7,
        nominal_sweep_time_s=float(sweep_time),safety_margin_s=node.safety_margin_s,deadline_from_start_s=max(0.,sweep_time-node.safety_margin_s),
        deadline_absolute_ros_s=epoch+max(0.,sweep_time-node.safety_margin_s),deadline_epoch_source='trajectory_header',
        final_f_min=f,final_f_mean=float(np.mean(values)),final_f_per_point=values.tolist(),shared_learned_all_positive=bool(f>=0),
        initial_f_min=float(np.min(initial)),initial_f_mean=float(np.mean(initial)),initial_f_per_point=initial.tolist(),
        projection_root_source='AVR_no_projection',projection_zero_f=f,
        shared_solution_mode='AVR_uniform_first_native_visible',per_sensor_hybrid=hybrid,per_sensor_hybrid_used=True,
        per_sensor_selected_sensor_id=hybrid['selected_sensor_id'],per_sensor_selected_sensor_frame=hybrid['selected_sensor_frame'],per_sensor_selected_rank=1,
        distance_qvis_from_nominal=float(np.linalg.norm(q-nominal)),distance_qzero_from_nominal=float(np.linalg.norm(q-nominal)),projection_history=[],root_refinement_history=[],ascent_history=[],
        diagnostic_value_source='random_native_filter_diagnostics; no VisCDF prediction',config=hybrid['config'])
