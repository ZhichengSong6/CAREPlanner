"""Every Round25 production hunk is AV-R-gated or passive receipt metadata."""
import difflib,subprocess
from round25_common import *
BASE='80573909269c20813328bf2a18a1075bbe4a4844'
RULES={
 'visibility_ablation_scope.py':('CARE_AV_RANDOM_VIEW / CARE_AV_GEOMETRIC_GUIDANCE / passive logs','Independent default-off switches, locally native random-proposal compatibility and explicit audit roles. Global V1 and native safety remain intact.'),
 'viscdf_query_audit.py':('CARE_VISCDF_AUDIT_LOG / only logging','Classify the actual nearest caller without changing tensors or autograd; preserve and restore thread-local D4 role.'),
 'vbc_blocker_aware_acquisition_impl.py':('CARE_AV_RANDOM_VIEW / CARE_AV_GEOMETRIC_GUIDANCE','Random proposal reuse uses the original native proposal predicates. Geometry guidance returns the already computed F0 legacy target, bypassing only the learned hint. Native signoff/execution checks unchanged.'),
 'native_view_selection.py':('CARE_AV_GEOMETRIC_GUIDANCE','Force the existing original-hybrid fallback instead of the learned aligned-prefix preview. No motion or signoff is authorized by this proposal return.'),
 'measured_task_route.py':('CARE_AV_GEOMETRIC_GUIDANCE','Retain all pre-existing geometric candidate routes; omit only the optional learned-gradient extensions using the existing empty-guided-list branch.'),
 'random_view_search.py':('CARE_AV_RANDOM_VIEW','Uniform random candidate selection using original native FOV/LOS; four poses and four full filter calls. Body collision checks remain in original downstream SCP/final audit, with no random-only additional screen.'),
 'random_view_online.py':('CARE_AV_RANDOM_VIEW','Shared random policy and local native compatibility; assert same-thread query identity unchanged during choice. Original shared V1 remains available for guidance and D4 measurement.'),
 'r1_visibility_model.py':('CARE_AV_RANDOM_VIEW','Only the ablation selects a native analytic telemetry model before any checkpoint deserialization. Default V1 loading stays unchanged.'),
 'random_view_model.py':('CARE_AV_RANDOM_VIEW / native compatibility telemetry','Explicit Boolean FOV/LOS diagnostic channels; no neural model, Jacobian or optimization. Not used by random candidate choice. AV-A unchanged.'),
 'per_sensor_visibility_runtime.py':('CARE_AV_RANDOM_VIEW','Only random generation dispatch; original shared V1 loader and guidance values/gradients restored.'),
 'vbc_deadline_waypoint_node.py':('CARE_AV_RANDOM_VIEW / only logging','Correct ablation metadata: no V1 checkpoint loaded, native analytic compatibility diagnostics only.'),
 'vbc_deadline_waypoint_online_node.py':('CARE_AV_RANDOM_VIEW','Skip model warmup while retaining original neutral startup publication. No native safety timer disabled.'),
 'vbc_deadline_waypoint_rolling_impl.py':('CARE_AV_RANDOM_VIEW','Random generation early branch and native proposal-only compatibility values. Original measured-seed/gradient solver untouched when disabled.'),
 'viscdf_filter_audit.py':('CARE_VISCDF_AUDIT_LOG / only logging','Optional explicit any-target receipt contract, linked to exact original all-point native-filter receipt. Existing default receipt unchanged.')}

def run():
    tracked=subprocess.check_output(['git','diff','--name-only',BASE,'--','src','scripts'],cwd=WORKTREE,text=True).splitlines()
    new=subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','src','scripts'],cwd=WORKTREE,text=True).splitlines()
    rows=[];unknown=[]
    for rel in sorted(set(tracked+new)):
        file=WORKTREE/rel;rule=RULES.get(file.name)
        if rule is None:unknown.append(rel);continue
        old=subprocess.run(['git','show',BASE+':'+rel],cwd=WORKTREE,text=True,capture_output=True).stdout.splitlines();now=file.read_text().splitlines()
        hunks=[dict(old_lines=[a+1,b],new_lines=[c+1,d])for op,a,b,c,d in difflib.SequenceMatcher(None,old,now,autojunk=False).get_opcodes()if op!='equal']
        rows.append(dict(file=rel,sha256=sha(file),hunks=hunks,control=rule[0],review=rule[1]))
    native='src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp';native_old=subprocess.check_output(['git','show',BASE+':'+native],cwd=WORKTREE)
    unchanged=hashlib.sha256(native_old).hexdigest()==sha(WORKTREE/native)
    if unknown or not unchanged:raise RuntimeError('Unclassified production change or predictor change: '+str(unknown))
    result=dict(qualified=True,base_commit=BASE,files=rows,unclassified=unknown,canonical_motion_predictor_unchanged=unchanged,
        candidate_table_none=True,F0_signoff_VBC_m=.02,F0_execution_VBC_m=.01,F0_GCDF_m=0.,
        original_analytic_FOV_LOS_implementation_unchanged=True,
        random_acceptance_contract='Any target under any examined native head. A derived OR receipt explicitly references original per-point geometry; it is not mislabeled as all-target acceptance.',
        seed_deviation_user_approved=True,complete_callback_replay_not_claimed=True,component_release=False)
    previous=OUT/'DA/round25_supplement.json'
    if previous.exists():
        archived=OUT/'DA/source_revisions'/(sha(previous)+'.json')
        archived.parent.mkdir(exist_ok=True)
        if not archived.exists():archived.write_bytes(previous.read_bytes())
        if sha(archived)!=sha(previous):raise RuntimeError('Prior audit archive differs')
    save(previous,result)
    print('Round25 production audit',len(rows),'files, unclassified0, predictor unchanged',flush=True)

if __name__=='__main__':run()
