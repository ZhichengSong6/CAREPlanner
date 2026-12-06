"""F0 V1 consumers, shared helpers, and the actual prior ablation scope."""
import ast
from round25_common import *

CONSUMERS={
 'vbc_deadline_waypoint_node.py':{
  '_refine_root_bisection':('selection','Per generated pose, up to root_refine_iters'),
  '_generate':('selection','Per single-target generation; projection/ascent bounded by original settings'),
  '_generate_waypoint':('selection','Per single-target generation; bounded original iterations'),
  '_learned':('shared','Value/gradient primitive; nearest concrete caller determines selection or warmup')},
 'vbc_deadline_waypoint_rolling_impl.py':{
  '_generate_active_set_waypoint':('selection','Each newly generated active-set pose; bounded original projection/ascent'),
  '_apply_per_sensor_hybrid_impl':('selection','Each generated/refreshed proposal'),
  '_per_point_values':('shared','Proposal value helper; reuse, activation and generation callers listed below')},
 'per_sensor_visibility_runtime.py':{
  'generate':('selection','Each branch search; original ranking/iteration/filter budget'),
  '_optimize_branch':('selection','Per attempted sensor branch; original finite projection/ascent limits'),
  '_refine_branch_root':('selection','Per zero crossing, at most root_refine_iters'),
  '_head_values':('shared','Rank/score values; concrete caller determines purpose'),
  'rank_sensors':('shared','Head-value primitive used by a named selection/guidance/warmup consumer'),
  'branch_score':('shared','Value primitive used by a named search or guidance consumer'),
  'branch_value_and_grad_numpy':('shared','NumPy bridge; inherits the concrete caller purpose'),
  'branch_score_numpy':('shared','NumPy bridge; inherits the concrete caller purpose'),
  '_ascent_objective':('selection','Per branch ascent step; original branch or geometric-objective path'),
  'branch_value_and_grad':('shared','Branch derivative primitive; search or guidance caller owns purpose'),
  'warmup':('selection','Startup only; two original rank/branch warmup iterations; excluded from task decision counts')},
 'vbc_blocker_aware_acquisition_impl.py':{
  '_cross_visibility_f_min':('selection','On proposal sharing/refinement compatibility'),
  '_match_candidate_compatible':('selection','On proposal reuse against a new obligation; geometry remains authoritative in nominal mode'),
  '_region_learned_slack':('selection','On shared-pose proposal ranking; not a native signoff'),
  '_activation_union_min':('selection','On selected-pose activation refresh; finite-value diagnostic'),
  '_compute_visibility_frontier':('guidance','On live frontier refresh, including original multi-region soft-min; exact-q cache applies')},
 'rolling_visibility_guidance.py':{
  'rolling_visibility_target':('guidance','Per changed measured q/target; one branch gradient and at most two proposal scores')},
 'native_view_selection.py':{'aligned':('guidance','Per aligned native-prefix comparison, at most two candidate hints')},
 'measured_task_route.py':{'_search':('guidance','On local task-route search, at most two blocker/frontier sets; optional gradient extensions')},
 'vbc_deadline_waypoint_online_node.py':{'_run_model_warmup':('selection','Startup only; two original union warmups plus branch warmup')},
 'viscdf_query_audit.py':{'selected':('selection','Passive D4 only: one nine-head measurement per selected event; counted separately')},
}
TOKENS={'model_value_and_grad_q','_learned','_per_point_values','_head_values','rank_sensors','branch_score_numpy',
        'branch_value_and_grad_numpy','branch_value_and_grad','branch_score','rolling_visibility_target'}

def run():
    # The enrolled F0L uses exactly these F0 decision paths with passive logs.
    source=Path(json.loads((OUT/'c/native_F0L_round25.json').read_text())['source_tree'])/'src/care_visibility_cdf/scripts'
    rows=[]
    for name,functions in CONSUMERS.items():
        path=source/name;tree=ast.parse(path.read_text())
        for f in ast.walk(tree):
            if not isinstance(f,ast.FunctionDef)or f.name not in functions:continue
            category,frequency=functions[f.name];calls=[]
            for n in ast.walk(f):
                if not isinstance(n,ast.Call):continue
                target=getattr(n.func,'id',getattr(n.func,'attr',''))
                direct=target in TOKENS or(isinstance(n.func,ast.Attribute)and target in('model','full_model'))or(isinstance(n.func,ast.Name)and target=='full_model')
                if direct:calls.append(dict(line=n.lineno,target=target))
            if calls:rows.append(dict(file='src/care_visibility_cdf/scripts/'+name,function=f.name,lines=[f.lineno,getattr(f,'end_lineno',f.lineno)],
                calls=calls,category=category,frequency=frequency,source_sha256=sha(path),gradient=any('grad'in c['target']or c['target']=='_learned'for c in calls)))
    value=dict(rows=rows,source_tree=str(source),F0L_manifest_sha256=sha(OUT/'c/native_F0L_round25.json'),
        safety_signoff_V1_consumers=[],safety_scope='F0 native candidate/execution VBC and occupied GCDF use their original map/geometry checks; no V1 query is used as their hard safety certificate. Those native source/binary identities are preserved.',
        shared_helper_scope='Shared functions are expanded into the named concrete consumers; they do not introduce a fourth decision category. Warmup and D4 measurements are separately counted, not candidate-search or live-guidance decisions.',
        excluded_nodes=['vbc_deadline_projection_smoke_node.py: standalone smoke, not in the F0 launched graph','ncdf_horizon_observer_node.py: standalone observer, not the F0 native VBC/execution auditor'],
        AVN=dict(switch='CARE_AV_NO_VIEW_SEARCH',site='vbc_visibility_acquisition_impl.py:_try_generate_once',
            changed='Early-return generation dispatch; global original V1 loader remains. Drive guidance code not replaced, but no observation target means it may have no work.',
            conclusion='Current stack stalls without observation search; not physical infeasibility; no one-to-one final rejection outcome exists for all SCP attempts.'),
        AVA=dict(switch='CARE_AV_ANALYTIC_SCORE',sites=['r1_visibility_model.py:load_r1_checkpoint','per_sensor_visibility_runtime.py:build_per_sensor_model'],
            changed='Shared model replaced by analytic_view_score for union/sensor values and gradients, including original live/preview guidance consumers.',
            revised_label='Selection + guidance joint analytic replacement',
            conclusion='0/9 is confounded by both model/guidance replacement and online computation delay; it cannot isolate selection quality or computation delay alone.'),
        C2_equivalent_to_final_AVRG=False,C2_reason='Global native compatibility model is replaced by a shared real V1 with scoped proposal-only native values and explicit geometric fallback; no complete path equivalence proof.')
    save(OUT/'VC/inventory.json',value)
    print('F0 V1 consumers',len(rows),'shared/decision/measurement rows; AV-A joint replacement confirmed',flush=True)

if __name__=='__main__':run()
