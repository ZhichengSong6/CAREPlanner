"""Default-off AV-R: uniform poses, original geometry, four filter calls.

No learned value or gradient is evaluated. Cheap original frustum tests avoid
spending a LOS call on a head with no in-frustum target. Full FOV/LOS calls
across all four candidate poses share one hard budget of four.
"""
import os,time
from pathlib import Path
import numpy as np

def enabled():return os.environ.get('CARE_AV_RANDOM_VIEW','false')=='true'

class KnownOccupiedScreen:
    """Reuse F0's existing sampled occupied-volume rule without loading a CDF."""
    def __init__(self,runtime):
        import sys
        root=Path(runtime.reference_urdf_path).parents[3]
        for name in('egocentric_arm_planner','care_confidence_map'):
            path=str(root/'src'/name/'scripts')
            if path not in sys.path:sys.path.append(path)
        from occupied_occlusion import RouteProposer
        from known_ground import KnownGround
        from primitive_point_geometry import load_primitives
        self.rule=RouteProposer.__new__(RouteProposer)
        self.rule.occupied_resolution=.05;self.rule.occupied_margin=0.
        self.rule.ground=KnownGround(runtime.reference_urdf_path,str(root/'src/egocentric_arm_planner/config/known_ground_geometry.json'),backend='python')
        self.rule.point_primitives=load_primitives(runtime.self_filter_urdf_path)
    def __call__(self,q,occupied):
        return self.rule.sampled_occupied_clearance(np.asarray(q)[None],occupied)>=0.

def point_passes(runtime,geometry):
    hits=(geometry.get('external_occlusion')or{}).get('hits',[])
    if(geometry.get('external_occlusion')or{}).get('blocked')and not hits:return [False]*len(geometry['per_point'])
    bad={tuple(h['point'])for h in hits}
    return [bool((runtime.allow_nominal_proposals or r['conservative_g']+1e-12>=runtime.min_conservative_g)
        and r['nominal_margin']>=0. and(not runtime.require_primitive_los or not r['primitive_self_occluded'])
        and tuple(r['point_xyz'])not in bad)for r in geometry['per_point']]

def choose(runtime,points,rng,occupied,known_clearance=None):
    from validate_visibility_oracle import fk_transform,sensor_margin,DEFAULT_JOINT_NAMES
    points=np.asarray(points,float).reshape(-1,3);began=time.perf_counter_ns();attempts=[];calls=0;frustum_tests=0
    for candidate in range(4):
        q=rng.uniform(runtime.q_min_np,runtime.q_max_np);row=dict(candidate=candidate+1,q=q.tolist(),known_collision_free=None,
            known_collision_stage='Unchanged downstream SCP and final trajectory audit'if known_clearance is None else'Optional offline diagnostic screen',heads=[]);attempts.append(row)
        if known_clearance is not None and not known_clearance(q,occupied):continue
        if known_clearance is not None:row['known_collision_free']=True
        qmap=dict(zip(DEFAULT_JOINT_NAMES,q))
        for sid in rng.permutation(8).tolist():
            transform=fk_transform(runtime.sensor_chains[sid],qmap);frustum_tests+=1
            if not any(sensor_margin(p,transform,runtime.nom_hfov,runtime.nom_vfov,runtime.nom_z_min,runtime.nom_z_max)[0]>=0 for p in points):continue
            if calls>=4:break
            calls+=1;geometry=runtime._candidate_geometry(points,q,sid);visible=point_passes(runtime,geometry)
            row['heads'].append(dict(sensor_id=sid,point_passes=visible,geometry=geometry))
            if any(visible):
                return dict(found=True,q=q.tolist(),selected_sensor=sid,selected_joint_mask=[1.]*7,point_passes=visible,
                    native_geometry=geometry,candidate_poses=len(attempts),filter_calls=calls,frustum_head_tests=frustum_tests,
                    attempts=attempts,wall_s=(time.perf_counter_ns()-began)/1e9,proposal_source='uniform_joint_limits_first_native_visible')
        if calls>=4:break
    return dict(found=False,q=None,selected_sensor=-1,selected_joint_mask=None,candidate_poses=len(attempts),filter_calls=calls,
        frustum_head_tests=frustum_tests,attempts=attempts,wall_s=(time.perf_counter_ns()-began)/1e9,
        reason='No accepted pose within four uniform candidates and four original full FOV/LOS calls')
