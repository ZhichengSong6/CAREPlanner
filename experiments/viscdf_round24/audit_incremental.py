"""Complete production-source delta classification against accepted round23.

This is source review, not a historical callback-order replay or byte identity.
The accepted round23 F0 delta remains a separate immutable predecessor record.
"""
import difflib,json,subprocess
from round24_common import *
RULES={
'map_use_audit.hpp':('CARE_MAP_USE_AUDIT_LOG','Only pid/evaluation/query identity fields in existing passive audit and summary metadata.'),
'sensor_free_audit.hpp':('CARE_SENSOR_WRITE_AUDIT_LOG','Passive journal of accepted original FREE writes; no map cell is assigned by logger.'),
'confidence_map_node.cpp':('CARE_SENSOR_WRITE_AUDIT_LOG','OR sensor provenance only into a separate vector during original ray traversal; log after original occupied veto.'),
'tb1_parameters.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','Explicit schema/role binding; legacy is still default for old TB1 callers. No predictor change.'),
'tb1_safety.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','Role assertions M for measured forecasts, S for reference audits. No native F0 threshold relaxed.'),
'trajectory_vbc_selector_temporal_cluster_node.cpp':('CARE_MAP_USE_AUDIT_LOG','Only append direct evaluation/query identities to original signoff summaries.'),
'analytic_view_score.py':('CARE_AV_ANALYTIC_SCORE','Analytic value/gradient adapter only when explicit ablation enabled; approved seed/flow/budget preserved.'),
'observation_ablation.py':('CARE_AV_NO_VIEW_SEARCH / CARE_AV_ANALYTIC_SCORE','Default-off selection of the two approved ablations.'),
'r1_visibility_model.py':('CARE_AV_ANALYTIC_SCORE','Early explicit analytic branch; native V1 construction stays unchanged otherwise.'),
'viscdf_query_audit.py':('CARE_VISCDF_AUDIT_LOG','Only passive identity, provenance and detached output logging; returns numerical tensors unchanged.'),
'viscdf_filter_audit.py':('CARE_VISCDF_AUDIT_LOG','Record already computed native FOV/LOS results and verify carried identity; no candidate search or acceptance changes.'),
'observation_publish_audit.py':('CARE_VISCDF_AUDIT_LOG','Delegate original target publication then record emission and exact selected event.'),
'per_sensor_visibility_runtime.py':('CARE_AV_ANALYTIC_SCORE / CARE_VISCDF_AUDIT_LOG','Explicit AV-A adapter configuration; exact already computed filter receipt propagation. Original geometry boolean retained.'),
'vbc_blocker_aware_acquisition_impl.py':('CARE_AV_NO_VIEW_SEARCH / CARE_VISCDF_AUDIT_LOG','Early return only in AV-N; all other changes carry passive chosen-filter audit metadata.'),
'vbc_visibility_acquisition_impl.py':('CARE_VISCDF_AUDIT_LOG','Carry actual selected query/filter/event identities through original target message metadata.'),
'candidate_replacement_runtime.py':('CARE_VISCDF_AUDIT_LOG','Carry existing candidate filter receipt in passive runtime dictionary.'),
'native_view_selection.py':('CARE_VISCDF_AUDIT_LOG','Attach actual chosen pool alternative receipt; pool ordering and chosen pose unchanged.'),
'observation_activation_refresh.py':('CARE_VISCDF_AUDIT_LOG','Carry passive filter receipt through original activation.'),
'observation_identity.py':('CARE_VISCDF_AUDIT_LOG','Passive audit keys alongside original observation identity; numerical identity unchanged.'),
'replacement_execution_runtime.py':('CARE_VISCDF_AUDIT_LOG','Carry passive filter receipt through original replacement.'),
'vbc_deadline_waypoint_node.py':('CARE_VISCDF_AUDIT_LOG','Wrap original observation target publisher for passive emission proof.'),
'vbc_multi_deadline_obligation_impl.py':('CARE_VISCDF_AUDIT_LOG','Carry chosen shared-target filter receipt without numerical changes.'),
}

def run():
    files=subprocess.check_output(['git','diff','--name-only',PREVIOUS_COMMIT,'--','src','scripts'],cwd=WORKTREE,text=True).splitlines()
    unknown=[];rows=[]
    for rel in files:
        p=WORKTREE/rel;rule=RULES.get(p.name)
        if rule is None:unknown.append(rel);continue
        old=subprocess.run(['git','show',PREVIOUS_COMMIT+':'+rel],cwd=WORKTREE,text=True,capture_output=True)
        a=old.stdout.splitlines() if old.returncode==0 else [];b=p.read_text().splitlines()
        hunks=[dict(old_lines=[i+1,z],new_lines=[j+1,k]) for op,i,z,j,k in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
        rows.append(dict(file=rel,sha256=sha(p),hunks=hunks,control=rule[0],review=rule[1]))
    # Inherited mathematical stop predictor is literally byte-identical.
    motion='src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'
    import hashlib
    motion_unchanged=hashlib.sha256(subprocess.check_output(['git','show',PREVIOUS_COMMIT+':'+motion],cwd=WORKTREE)).hexdigest()==sha(WORKTREE/motion)
    result=dict(qualified=not unknown and motion_unchanged,base_commit=PREVIOUS_COMMIT,files=rows,unclassified=unknown,canonical_predictor_unchanged=motion_unchanged,
        inherited_DA='Accepted round23 audit of30files retained; not rerun.',binary_identical_to_F0=False,
        binary_difference_reason='New default-off instrumentation is compiled into mapper and verifier; native decision conditions reviewed, full old callback replay explicitly cancelled by user.',
        TB2_task_readiness=False,scope='Incremental source qualification only. Every physical mode still needs its own unchanged build enrollment, LOG rehearsal, controller gate, and applicable TB2/S2/S3/S4 receipts.')
    save(OUT/'DA/round24_supplement.json',result);save(OUT/'qualification/DA.json',dict(qualified=result['qualified'],audit_sha256=sha(OUT/'DA/round24_supplement.json'),unclassified=unknown,scope=result['scope']))
    print('Round24 production delta',len(rows),'unclassified',unknown,'predictor unchanged',motion_unchanged)
    if not result['qualified']:raise RuntimeError('Unclassified production delta')

if __name__=='__main__':run()
