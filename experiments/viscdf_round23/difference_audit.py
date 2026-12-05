"""Exhaustive frozen-source diff inventory with explicit reviewed ownership.

This is a code audit, not deterministic replay of missing historical callbacks.
Unreviewed files or missing source annotations close DA.
"""
import difflib
import hashlib
import json
from pathlib import Path
from common import OUT,WORKTREE,F0_SOURCE,sha,save

REVIEW={
 'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','Single candidate predictor, called only by explicitly enabled TB1 checks or offline calibration/CF; parameters unqualified after two failed batches.'),
 'src/care_confidence_map/include/care_confidence_map/tb1_grid.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR / CARE_REALTIME_GLOBAL_STOP','Native UNKNOWN grid adapter used only by enabled candidate safety checks; no F0 map changes.'),
 'src/care_confidence_map/include/care_confidence_map/tb1_parameters.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','SHA-bound candidate error/latency reader; unsupported bins fail closed.'),
 'src/care_confidence_map/include/care_confidence_map/tb1_safety.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR / CARE_REALTIME_GLOBAL_STOP','Candidate shared geometry checker; boundaryPoint is reachable only from offline/bench ABI, not the task view search.'),
 'src/care_confidence_map/include/care_confidence_map/tb1_signoff.hpp':('CARE_BRAKE_AWARE_SIGNOFF','Explicit disabled identity before initialization; retains original20mm VBC and10mm GCDF. No qualified F+ windows.'),
 'src/care_velocity_controller/include/care_velocity_controller/tb1_brake_channel.hpp':('CARE_STOP_OUTPUT_LATCH','Trusted sidecar under the same immutable stop-file mutex; candidate stock/limiter path only when S3 enabled.'),
 'src/care_confidence_map/src/tb1_monitor_node.cpp':('CARE_BRAKE_AWARE_MONITOR / CARE_REALTIME_GLOBAL_STOP','Separate candidate S2/S4 executable exits without those flags. Never started in formal F0L, and P3 remains blocked.'),
 'src/care_collision_cdf/scripts/cdf_input_audit.py':('CARE_MODEL_PAYLOAD_AUDIT_LOG','Only records exact model input/output payloads; original scalar/gradient math untouched.'),
 'src/care_confidence_map/CMakeLists.txt':('build only','Adds optional braking tools/includes; does not select a runtime controller.'),
 'src/care_confidence_map/package.xml':('build only','Optional braking dependency.'),
 'src/care_confidence_map/include/care_confidence_map/brake_bound_b3.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','Legacy B3 helper, dormant in F0L. B3 invalid; prohibited in formal F+ until replaced by qualified TB1.'),
 'src/care_confidence_map/include/care_confidence_map/brake_table_b3.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','Legacy B3 table reader, dormant in F0L and never a TB1 qualification.'),
 'src/care_confidence_map/include/care_confidence_map/brake_safety_b3.hpp':('CARE_BRAKE_AWARE_SIGNOFF','Legacy B3 engine singleton initializes only with flag ON. OFF check identity. Formal F+ gate closed pending TB1.'),
 'src/care_confidence_map/include/care_confidence_map/map_use_audit.hpp':('CARE_MAP_USE_AUDIT_LOG; only records','Hashes actual client service bytes and received identity/time; never asks for another map or changes a response.'),
 'src/care_confidence_map/src/brake_safety_monitor_b3_node.cpp':('CARE_BRAKE_AWARE_MONITOR / CARE_REALTIME_GLOBAL_STOP / CARE_STOP_OUTPUT_LATCH','Separate safety observer. B3 prediction forbidden in F0L; native monitors remain active. External measured-distance/contact/continuation supervision retained.'),
 'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_MAP_USE_AUDIT_LOG / CARE_COMMAND_AUDIT_LOG','Braking hook OFF in F0L. Passive map-use and executed-negative timestamps only. Original20mm VBC retained in ALL modes; original candidate/publish order unchanged.'),
 'src/care_velocity_controller/include/care_velocity_controller/command_audit.hpp':('CARE_COMMAND_AUDIT_LOG; only records','120-byte producer interval/source record; no velocity mutation. OFF no clock/file.'),
 'src/care_velocity_controller/include/care_velocity_controller/shared_stop_latch.hpp':('CARE_STOP_OUTPUT_LATCH','Cross-process mutually exclusive latch; OFF guard empty, no shared file.'),
 'src/care_velocity_controller/include/care_velocity_controller/expiring_velocity_core.hpp':('CARE_STOP_OUTPUT_LATCH; dormant excluded controller','Legacy expiring core is never instantiated or loaded by formal stock-controller deployment.'),
 'src/care_velocity_controller/src/expiring_velocity_controller.cpp':('CARE_STOP_OUTPUT_LATCH; dormant excluded controller','Legacy plugin hooks; formal stock controller attestation rejects this plugin.'),
 'src/care_visibility_cdf/scripts/per_sensor_visibility_runtime.py':('CARE_VISCDF_ONLY_VIEW_SEARCH','Optional learned-only branch bypasses geometry only when explicitly ON; FALSE in every formal mode. F0 search retained.'),
 'src/care_visibility_cdf/scripts/viscdf_only_search.py':('CARE_VISCDF_ONLY_VIEW_SEARCH','Independent future ablation, not used this round.'),
 'src/care_visibility_cdf/scripts/r1_visibility_model.py':('CARE_VISCDF_AUDIT_LOG; only records','Detached query copies after original inference. OFF no attached audit; parity previously verified on22800 retained inputs.'),
 'src/care_visibility_cdf/scripts/viscdf_query_audit.py':('CARE_VISCDF_AUDIT_LOG; only records','D3 exact queried heads/inputs/outputs; D4 selected pose adds an extra no-grad measurement, not a decision source.'),
 'src/care_visibility_cdf/scripts/vbc_visibility_acquisition_impl.py':('CARE_VISCDF_AUDIT_LOG; only records','Records accepted original q, joint mask and analytical filtering result; does not choose a different q.'),
 'src/egocentric_arm_planner/CMakeLists.txt':('build only','Adds include/dependency for optional output latch and emitter records.'),
 'src/egocentric_arm_planner/package.xml':('build only','Optional output-boundary build dependency.'),
 'src/egocentric_arm_planner/include/egocentric_arm_planner/trajectory_execution_manager.hpp':('CARE_STOP_LATCH_BENCH / only records','Friend declaration compiled only by bench; output function source/owner labels have unchanged default values.'),
 'src/egocentric_arm_planner/include/egocentric_arm_planner/velocity_qp_mpc_waypoint.hpp':('CARE_STOP_LATCH_BENCH / only records; inactive node','MPC not part of actual F0 chain or round23 qualification; legacy declarations only.'),
 'src/egocentric_arm_planner/src/trajectory_execution_manager.cpp':('CARE_STOP_OUTPUT_LATCH / CARE_COMMAND_AUDIT_LOG','Native tracking decisions and timer unchanged. OFF latch identity; publisher records branch/owner. ON latch suppresses queued nominal/reference outputs.'),
 'src/egocentric_arm_planner/src/velocity_qp_mpc_waypoint.cpp':('CARE_STOP_OUTPUT_LATCH / CARE_COMMAND_AUDIT_LOG; inactive node','Legacy MPC output hooks, not instantiated by F0L/F+ or new tests.'),
 'src/egocentric_arm_planner/scripts/command_audit.py':('CARE_COMMAND_AUDIT_LOG; only records','Python120-byte emitter record; OFF no clock or file.'),
 'src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py':('CARE_STOP_OUTPUT_LATCH / CARE_COMMAND_AUDIT_LOG','OFF ramp math/hold/freshness unchanged; records accepted input and output boundaries. ON latch discards old desired and ramps tozero.'),
 'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py':('CARE_STOP_OUTPUT_LATCH','OFF commit/audit bodies unchanged; ON suppresses successor publications after latch.'),
 'src/egocentric_arm_planner/scripts/shared_stop_latch.py':('CARE_STOP_OUTPUT_LATCH','Python counterpart of shared mutex/latch, inactive by default.'),
 'src/egocentric_arm_planner/scripts/round22_start_gate.py':('experiment launch only','Read-only global stop check, never clears markers.'),
 'scripts/test_phase_e_rate_limiter_hold.py':('test only','Fixtures accommodate optional inactive latch; not installed in a task node.'),
}

def inventory(root):
    return {str(p.relative_to(root)):p for sub in ('src','scripts') for p in (root/sub).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}

def run(supplement=False):
    a,b=inventory(F0_SOURCE),inventory(WORKTREE);rows=[];unchanged=0;unknown=[]
    for rel in sorted(set(a)|set(b)):
        old=sha(a[rel]) if rel in a else None;new=sha(b[rel]) if rel in b else None
        if old==new:unchanged+=1;continue
        annotation=REVIEW.get(rel)
        if annotation is None:unknown.append(rel)
        before=a[rel].read_text(errors='replace').splitlines() if rel in a else []
        after=b[rel].read_text(errors='replace').splitlines() if rel in b else []
        blocks=[dict(operation=t,F0_lines=[i+1,z],candidate_lines=[j+1,k])
                for t,i,z,j,k in difflib.SequenceMatcher(None,before,after,autojunk=False).get_opcodes() if t!='equal']
        rows.append(dict(file=rel,F0_sha256=old,candidate_sha256=new,hunks=blocks,
            control=None if annotation is None else annotation[0],review=None if annotation is None else annotation[1]))
    overhead=OUT/'DA/logging_overhead.json'
    measured=json.loads(overhead.read_text()) if overhead.exists() else None
    limiter=json.loads((OUT/'replay/limiter_logging/assessment.json').read_text())
    model=json.loads((OUT/'checks/model_audit_parity/assessment.json').read_text())
    fingerprints={}
    for target in ('trajectory_execution_manager_node','trajectory_vbc_selector_temporal_cluster_node'):
        p=OUT/'build'/(target+'.json')
        if p.exists():fingerprints[target]=json.loads(p.read_text())['sha256']
    result=dict(qualified=not unknown and bool(measured and measured['passed']),unannotated=unknown,
        changed_files=len(rows),unchanged_files=unchanged,rows=rows,logging_overhead=measured,
        native_binary_equality=False,native_binary_difference_reason='Tracker and VBC selector rebuilt to add optional latch/logging code; matching runtime decisions do not imply byte-identical binary. Planner, mapper, stock controller remain frozen.',
        existing_boundary_evidence=dict(limiter_decisions=sum(r['decisions'] for r in limiter['rows']),
            a_mismatches=sum(r['a_off_mismatches'] for r in limiter['rows']),b_mismatches=sum(r['b_logging_mismatches'] for r in limiter['rows']),
            model_values_bitwise_equal=model['passed']),production_binaries=fingerprints,
        scope='Every src/scripts file against recovered F0 source bytes, including additions/deletions. Experiment harness separately frozen in deployment manifest. No claim to reconstruct absent historical callbacks.')
    if supplement:
        result['accepted_P1_audit_sha256']=sha(OUT/'DA/difference_audit.json')
        result['scope']+=' Candidate-only closeout supplement; does not rewrite the accepted P1 audit or qualify P3.'
        save(OUT/'DA/TB1_supplement.json',result)
    else:
        save(OUT/'DA/difference_audit.json',result)
        save(OUT/'qualification/DA.json',dict(qualified=result['qualified'],audit_sha256=sha(OUT/'DA/difference_audit.json'),
            revised_plan='Full historical RP explicitly replaced by code audit',unannotated=unknown))
    print(json.dumps(dict(qualified=result['qualified'],changed_files=len(rows),unchanged_files=unchanged,unannotated=unknown),indent=2))
    if unknown:raise RuntimeError('Unreviewed source differences')

if __name__=='__main__':
    import sys
    run(supplement='--supplement' in sys.argv)
