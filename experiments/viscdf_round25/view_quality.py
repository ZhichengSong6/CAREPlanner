"""Fresh frozen-state V/A proposals using original F0 solver functions.

R is added only after the pending user decision on the missing seed pool.
No node constructor, subscriber, publisher, simulator or trajectory output.
"""
import copy,sys,types
import numpy as np
from round25_common import *
sys.path[:0]=[str(WORKTREE/'src/care_visibility_cdf/scripts'),str(ROOT/'devel/lib/python3/dist-packages'),'/opt/ros/noetic/lib/python3/dist-packages']
os.environ['ROS_PACKAGE_PATH']=str(WORKTREE/'src')+':/opt/ros/noetic/share'
from frozen_view_state import FrozenMap,Stamp

def clean_diagnostics(value,path='',missing=None):
    if missing is None:missing=[]
    if isinstance(value,float)and not np.isfinite(value):missing.append(path);return None
    if isinstance(value,dict):return {k:clean_diagnostics(v,path+'.'+k,missing)for k,v in value.items()}
    if isinstance(value,list):return [clean_diagnostics(v,path+'['+str(i)+']',missing)for i,v in enumerate(value)]
    return value

class Policy:
    def __init__(self,kind,limits):
        import torch
        from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
        from vbc_deadline_waypoint_rolling_impl import RollingVbcDeadlineWaypointNode
        from r1_visibility_model import HierarchicalUnionView
        self.kind=kind;os.environ['CARE_AV_ANALYTIC_SCORE']='true'if kind=='A'else'false'
        self.runtime=PerSensorVisibilityRuntime(str(ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'),
            str(F0_SOURCE/'src/arm_description/urdf/Arm.urdf'),str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
            torch.device('cpu'),limits[:,0],limits[:,1],allow_nominal_proposals=True)
        node=RollingVbcDeadlineWaypointNode.__new__(RollingVbcDeadlineWaypointNode);self.node=node
        values=dict(projection_iters=10,projection_damping=.5,projection_epsilon_f=.03,projection_max_step_norm=.25,
                    root_refine_iters=12,root_tolerance_f=.002,ascent_steps=1,ascent_step_size=.05,ascent_max_step_norm=.25,
                    math_eps=1e-8,clamp_q=True,safety_margin_s=.3,shared_fallback_ascent_steps=8,conservative_oracle=None,nominal_oracle=None)
        for k,v in values.items():setattr(node,k,v)
        node.device=torch.device('cpu');node.q_min=torch.tensor(limits[:,0],dtype=torch.float32);node.q_max=torch.tensor(limits[:,1],dtype=torch.float32)
        node.model=HierarchicalUnionView(self.runtime.model.full_model)
    def propose(self,row,frozen):
        from candidate_replacement_runtime import high_witness_sensor_preference
        from observation_corridor_cost import body_path_probes,snapshot_cost,paired_legacy_corridor_costs
        import observation_task_rejoin as rejoin
        rt=self.runtime;node=self.node;os.environ['CARE_AV_ANALYTIC_SCORE']='true'if self.kind=='A'else'false'
        q=np.asarray(row['current_q']);points=np.asarray(row['points']);node._sample_trajectory=lambda *unused:q
        context=copy.deepcopy(row['generation_result']['fields']['per_sensor_hybrid']['task_rejoin'].get('context'))
        if context is not None:
            context['q_start']=q.tolist()
            if context.get('completion')is not None:context['completion']['measured_ros_s']=row['selected_ros_ns']/1e9
            context['_task_first_comparisons']=0
            def corridor(candidate,c):
                approach=body_path_probes(rt,c['q_start'],candidate);back=body_path_probes(rt,candidate,c['q_task']);probes=sorted(set(approach+back))
                return snapshot_cost(frozen.response(probes),probes,approach,back,frozen.ns,.5)
            context['corridor_evaluator']=corridor
            context['paired_corridor_evaluator']=lambda candidates,c:paired_legacy_corridor_costs(rt,candidates,c,frozen.response,lambda:frozen.ns,.5)
            context['corridor_pair_kind']='legacy_common_snapshot'
        rt.external_occlusion_check=lambda p,q,s:frozen.external(rt,p,q,s)
        filter_calls=[];original_filter=rt._candidate_geometry
        def logged_filter(*a,**kw):
            value=original_filter(*a,**kw);filter_calls.append(value);return value
        rt._candidate_geometry=logged_filter
        def branch(p,result):
            preferred=high_witness_sensor_preference(p,True,.85)
            options={}if not preferred else dict(preferred_sensor_ids=preferred,preference_reason='all_points_above_z_threshold')
            if context is not None:options['task_rejoin']=context
            hybrid=rt.generate(p,np.asarray(result['q_zero']),branch_seed_row=q,**options)
            result['per_sensor_hybrid']=hybrid
            if hybrid['accepted']:result['q_vis']=hybrid['selected_q_vis'];result['selected_sensor']=hybrid['selected_sensor_id']
            else:result['selected_sensor']=-1
            return result
        node._maybe_apply_per_sensor_hybrid=branch
        # Freeze only the queried robot deadline clock; wall compute/pruning
        # remains the unchanged original finite search budget for both methods.
        old_now=rejoin.task_now;rejoin.task_now=lambda:row['selected_ros_ns']/1e9
        began=time.perf_counter_ns()
        try:
            result=node._generate_active_set_waypoint(points,types.SimpleNamespace(header=types.SimpleNamespace(stamp=Stamp(row['selected_ros_ns']))),0.,None)
            return dict(found=True,q=result['q_vis'],selected_sensor=result['selected_sensor'],wall_s=(time.perf_counter_ns()-began)/1e9,
                scalar_fallback=not result['per_sensor_hybrid']['accepted'],filter_calls=len(filter_calls),solver=result)
        finally:rt._candidate_geometry=original_filter;rejoin.task_now=old_now

def evaluate(oracle,row,proposal,frozen):
    from online_viscdf_audit import scene_labels
    world=json.loads((Path(row['snapshot_folder'])/'world_observer.json').read_text())['source_world']
    if not proposal['found']:return dict(target_any_fraction=0.,target_selected_fraction=None,unknown_visible=0,joint_distance_rad=None,early_half_target_any_fraction=0.)
    q=np.asarray(proposal['q']);p=np.asarray(row['points']);sid=proposal['selected_sensor']
    lab=scene_labels(oracle,np.repeat(q[None],len(p),axis=0),p,world)['O3'];count=0
    for start in range(0,len(frozen.unknown),1024):
        unknown=frozen.unknown[start:start+1024];labels=scene_labels(oracle,np.repeat(q[None],len(unknown),axis=0),unknown,world)['O3'];count+=int(labels.any(axis=1).sum())
    path=np.linspace(np.asarray(row['current_q']),q,20);qq=np.repeat(path,len(p),axis=0);pp=np.tile(p,(20,1));early=scene_labels(oracle,qq,pp,world)['O3'].reshape(20,len(p),8)[:10].any(axis=(0,2))
    return dict(target_any_fraction=float(lab.any(axis=1).mean()),target_selected_fraction=None if sid<0 else float(lab[:,sid].mean()),unknown_visible=count,
                joint_distance_rad=float(np.linalg.norm(q-np.asarray(row['current_q']))),early_half_target_any_fraction=float(early.mean()),
                target_per_sensor=lab.tolist(),early_half_scope='Approximation: first10 of20 equally spaced straight joint interpolants, no executed-path/reachability claim.')

def run():
    import torch
    from a1_oracle import Oracle
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    os.environ.update(CARE_VISCDF_AUDIT_LOG='false',CARE_VISCDF_ONLY_VIEW_SEARCH='false',CARE_VISIBILITY_BACKEND='r1',
        CARE_TASK_FIRST_RESEARCH='true',CARE_COMPLETION_PRUNE_ENABLED='true',CARE_OBSERVATION_SELECTOR='observation',CARE_REPAIR_UNKNOWN_SOFT='true')
    data=json.loads((OUT/'VQ/states.json').read_text());oracle=Oracle();policies={k:Policy(k,oracle.limits)for k in('V','A')}
    registration=OUT/'VQ/VA_registration.json'
    value=dict(source_sha256=sha(__file__),frozen_map_source_sha256=sha(Path(__file__).with_name('frozen_view_state.py')),states_sha256=sha(OUT/'VQ/states.json'),
        same_q_map_targets_for_all=True,scalar_solver='Unconstructed original RollingVbcDeadlineWaypointNode._generate_active_set_waypoint',
        branch_solver='Original PerSensorVisibilityRuntime.generate, including original task-rejoin and finite search budget',
        context='Original recorded task-return context retained; q_start and frozen deadline clock set to current selection. Corridors and external known-occupied LOS query only the common frozen actual-consumption map.',
        A_no_external_timeout=True,internal_original_search_pruning_retained=True,
        ray_truth_offline_only=True,R_seed_policy='Pending user decision; not substituted')
    if registration.exists():
        if json.loads(registration.read_text())!=value:raise RuntimeError('Frozen VQ VA registration changed')
    else:
        previous=OUT/'VQ/VA_registration_before_JSON_fix.json'
        if previous.exists():
            old=json.loads(previous.read_text());oldsource=OUT/'VQ/source_versions'/(old['source_sha256']+'.py')
            import ast
            def policy_ast(source):
                return [ast.dump(n,include_attributes=False)for n in ast.parse(source).body if isinstance(n,ast.ClassDef)and n.name=='Policy']
            if policy_ast(oldsource.read_text())!=policy_ast(Path(__file__).read_text()):raise RuntimeError('Serialization revision changed the search policy')
            save(OUT/'VQ/serialization_revision.json',dict(previous_registration_sha256=sha(previous),policy_AST_identical=True,
                 reason='Original solver optional diagnostics include NaN. Encode these diagnostics as null, list their paths; primary q and metrics must remain finite. No valid proposal was saved before this serialization fix.',new_source_sha256=sha(__file__)))
        save(registration,value)
    for row in data['rows']:
        if not row['restorable']:continue
        frozen=FrozenMap(row)
        for kind,policy in policies.items():
            target=OUT/'VQ/proposals'/row['id']/(kind+'.json')
            if target.exists():continue
            proposal=policy.propose(row,frozen);metrics=evaluate(oracle,row,proposal,frozen)
            if not np.isfinite(proposal['q']).all():raise RuntimeError('Nonfinite actual proposal')
            missing=[];proposal['solver']=clean_diagnostics(proposal['solver'],missing=missing);proposal['solver_nonfinite_diagnostics_encoded_null']=missing
            save(target,dict(state_id=row['id'],tag=row['tag'],stack=row['stack'],policy=kind,proposal=proposal,metrics=metrics,registration_sha256=sha(registration)))
            print('VQ',row['id'],kind,'wall_s',round(proposal['wall_s'],3),'visible',metrics['target_any_fraction'],'unknown',metrics['unknown_visible'],flush=True)

if __name__=='__main__':
    with allocation('Round25 VQ frozen V/A proposals and exact O3 scoring'):run()
