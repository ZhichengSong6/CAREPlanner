"""Optional learned-only observation proposals; no FOV/ray oracle calls."""
import math
import os
import time
import numpy as np
import torch


def enabled():return os.environ.get('CARE_VISCDF_ONLY_VIEW_SEARCH','false')=='true'


def learned_acceptance(runtime,points,q,sensor):
    xyz=torch.as_tensor(np.asarray(points),dtype=torch.float32,device=runtime.device).reshape(-1,3)
    pose=torch.as_tensor(np.asarray(q),dtype=torch.float32,device=runtime.device).reshape(1,7)
    with torch.no_grad():values=runtime._head_values(xyz,pose)[:,int(sensor)].detach().cpu().numpy().reshape(-1)
    accepted=bool(len(values) and np.isfinite(values).all() and np.min(values)>=0.)
    return dict(accepted=accepted,reject_reason='accepted' if accepted else 'learned_viscdf_negative',
        criterion='VisCDF_sensor_head_sign',value_kind='learned_cspace_distance_rad',
        min_learned_value_rad=float(np.min(values)),predicted_values_rad=values.astype(float).tolist(),
        proposal_geometry='not_queried_learned_only',conservative_passes=None,
        min_conservative_g=math.nan,min_nominal_margin=math.nan,any_primitive_self_occluded=None,
        minimum_conservative_g_required=None,external_occlusion=None,per_point=[])


def generate(runtime,points_xyz,q_zero,branch_seed_row=None):
    # The unchanged learned projection/root/ascent optimizer supplies q. Only
    # its network head sign selects a proposal. Geometry remains downstream in
    # the ordinary motion safety verifier, never in visibility search.
    from evaluate_direct_vs_projection_ascent import DEFAULT_SENSOR_FRAMES
    began=time.perf_counter();p=np.asarray(points_xyz,dtype=float).reshape(-1,3)
    zero=np.asarray(q_zero,dtype=float).reshape(7);seed=zero if branch_seed_row is None else np.asarray(branch_seed_row,dtype=float).reshape(7)
    if not len(p) or not np.isfinite(p).all() or not np.isfinite(seed).all():raise ValueError('Invalid learned-only search input')
    points=torch.as_tensor(p,dtype=torch.float32,device=runtime.device)
    q=torch.as_tensor(seed,dtype=torch.float32,device=runtime.device).reshape(1,7)
    scores,order=runtime.rank_sensors(points,q);attempts=[];selected=None
    for rank,sensor in enumerate(order.tolist(),1):
        if len(attempts)>=runtime.max_branch_attempts:break
        start=time.perf_counter();branch=runtime._optimize_branch(points,q,int(sensor),geometry_guided=False)
        criterion=learned_acceptance(runtime,p,branch['q_candidate'],int(sensor))
        branch.update(rank=rank,geometry=criterion,branch_latency_ms=1000*(time.perf_counter()-start));attempts.append(branch)
        if criterion['accepted']:selected=branch;break
    sensor=int(selected['sensor_id']) if selected is not None else -1
    return dict(enabled=True,visibility_backend='r1',observation_selector='VisCDF_only',value_kind='learned_cspace_distance_rad',
        accepted=selected is not None,selected_sensor_id=sensor,selected_sensor_frame=DEFAULT_SENSOR_FRAMES[sensor] if sensor>=0 else 'none',
        selected_rank=int(selected['rank']) if selected is not None else -1,
        selected_q_vis=selected['q_candidate'] if selected is not None else None,
        selected_joint_mask=runtime.sensor_masks_np[sensor].astype(float).tolist() if sensor>=0 else None,
        scalar_q_zero=zero.tolist(),union_q_zero=zero.tolist(),branch_seed_q=seed.tolist(),ranking_source='VisCDF_at_branch_seed',
        ranking=order.tolist(),ranking_frames=[DEFAULT_SENSOR_FRAMES[int(s)] for s in order.tolist()],
        scores_at_scalar_q_zero=scores.tolist(),scores_at_branch_seed=scores.tolist(),attempts=attempts,
        rejected_sensor_ids=[a['sensor_id'] for a in attempts if not a['geometry']['accepted']],
        replacement_diversity=[],replacement_group_priority=None,replacement_score_override=None,replacement_geometry_order=[],
        sensor_priority=dict(reason='learned_head_rank'),task_rejoin=dict(enabled=False,selected_by='first_learned_positive',candidates=[]),
        compute_ms=1000*(time.perf_counter()-began),config=dict(branch_solver='unchanged_learned_projection_root_ascent',
            require_primitive_los=False,analytic_fov_used=False,ray_queries=0,checkpoint=runtime.checkpoint_path))
