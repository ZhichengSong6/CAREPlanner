"""Incremental source audit against the immutable deployed AV/F0L snapshot.

Includes newly added (untracked) production files. Compile dependency receipts
must separately prove no B3 reachability; source review never qualifies benches.
"""
import difflib,json
from round24_common import *
RULES={
 'tb1_safety.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','TB2 role checks and measured-prediction map receipt; only instantiated by explicit safety-layer entry points.'),
 'tb1_signoff.hpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR / CARE_TB2_INPUT_AUDIT_LOG','Both safety switches off return identity; S1 loads S, execution audit loads M, measured rejection latches before evidence/negative publication. Exact measured inputs are retained only by the separate input logger.'),
 'tb1_monitor_node.cpp':('CARE_REALTIME_GLOBAL_STOP / CARE_TB2_INLINE_MONITOR / CARE_TB2_MONITOR_RENEWAL','New P3-only monitor process. S4 retains1ms geometry/contact/original-output supervision and measured-rest certificate; no native F0 timer removed.'),
 'trajectory_vbc_selector_temporal_cluster_node.cpp':('CARE_BRAKE_AWARE_SIGNOFF / CARE_BRAKE_AWARE_MONITOR','Default-off added TB2 signoff/execution measured check; original20mm/10mm branches unchanged.'),
 'trajectory_execution_manager.cpp':('CARE_COMMAND_AUDIT_LOG / CARE_STOP_OUTPUT_LATCH / CARE_TB2_LOCAL_RECOVERY','Output guard, zero suppression after latch, authorized commit generation and queued-owner rejection only when enabled. Native GCDF/VBC hold conditions remain.'),
 'trajectory_execution_manager.hpp':('CARE_TB2_LOCAL_RECOVERY','Owner-aware reference publisher overload; old ABI wrapper retained.'),
 'joint_velocity_rate_limiter_node.py':('CARE_COMMAND_AUDIT_LOG / CARE_STOP_OUTPUT_LATCH / CARE_BRAKE_AWARE_MONITOR / CARE_TB2_LOCAL_RECOVERY','Calibrated production ramp retained; M guard before release; unsafe/stale fails closed; generation flushes retired queued input.'),
 'optimized_trajectory_continuity_node.py':('CARE_TB2_LOCAL_RECOVERY','Only newly native-approved commit plus fresh measured-rest M certificate may reset local latch; global/sticky continuation stops never reset.'),
 'tb1_brake_channel.py':('CARE_STOP_OUTPUT_LATCH','Exact accepted stock-validation trusted brake channel, called only inside enabled output latch path.'),
 'tb2_inline_monitor.py':('CARE_BRAKE_AWARE_MONITOR / CARE_TB2_INLINE_MONITOR','M-only same native forecast; actual original map/state/history; proposed next frame checked while output mutex held.11ms lease forces brake by unchanged21ms.'),
 'tb2_epoch.py':('CARE_TB2_LOCAL_RECOVERY','Default-off local generation protocol; wire-SHA authorization; immutable recovery evidence; global-file/sticky-violation checks.'),
 'tb2_epoch.hpp':('CARE_TB2_LOCAL_RECOVERY','Default-off producer/consumer generation and owner validation, no numerical command alteration when disabled.'),
 'tb2_online_api.cpp':('CARE_BRAKE_AWARE_MONITOR / CARE_TB2_INLINE_MONITOR','Native adapter loaded only by the enabled M guard; exact received grid/state/history and pending-speed envelope. Exported velocity-reader audit does not emit commands.'),
 'tb2_forecast_api.cpp':('CARE_BRAKE_AWARE_MONITOR / offline ABI','Included by the M adapter; explicitly initialized role. Offline reference/CF/boundary exports have no task search callers and never publish commands.'),
 'tb2_stock_output_gate.cpp':('CARE_STOP_OUTPUT_LATCH / CARE_TB2_INLINE_MONITOR / CARE_TB2_LOCAL_RECOVERY','Frozen stock controller remains loaded. Guard serializes output with latch, checks M lease/generation, emits only the enrolled brake/hold after stop. Disabled paths delegate unchanged stock operations.'),
 'window_supervisor.py':('CARE_TB2_LOCAL_RECOVERY','Existing independent geometry/contact supervisor retained. Only enabled recovery mode distinguishes newly certified owners from retired queued outputs; global safety stops are never reset.'),
 'command_proof.py':('CARE_TB2_LOCAL_RECOVERY / offline evidence','Default branch retains original F0L proof. Enabled postprocessor checks every output level and immutable local-recovery certificates; never changes live commands.'),
 'tb2_recovery_proof.py':('CARE_TB2_LOCAL_RECOVERY','Read-only shared evidence interpreter; no stop-file writes. Invalid or absent evidence cannot authorize a new owner.'),
 'tb2_runtime.py':('Fplus registered mode / safety switches','Deployment only; requires all exact-final physical receipts, initializes only fresh output latches, freezes role paths and helpers. No old global stop is cleared.'),
 'round22_prearm.py':('CARE_TB2_INLINE_MONITOR','Existing F0L prearm retained. Enabled path starts/attests native M/S4 before authority, requires warm actual-state forecast and both supervisors before benchmark arm.'),
 'round22_runtime.py':('Registered Fplus mode','Resets all new switches off; only explicit qualified F+M/F+ rows configure TB2. AV/F0L remain logging-only.'),
 'round11_runtime.py':('Registered Fplus mode','Only Fplus deployment installs exact frozen TB2 actor helpers. Native F0 search, timers and safety monitors are retained.'),
 'p3_window_evidence.py':('F+M / F+ read-only postprocessing','Numerical snapshot SHA/role checks and actual local-stop episodes; unrecovered episodes are censored, undefined brake category labels never invented.'),
 'finalize_window.py':('Registered F+M / F+ read-only postprocessing','Adds deterministic TB2 evidence only for explicit safety-layer modes; task launch gates remain unchanged.'),
 'current_retention.py':('Explicit verified retention action / read-only replay','Uses the same TB2 postprocessor for independent retention replay; byte-exact numeric equality required before normal-window retirement.'),
 'qualify_records.py':('Read-only LOG qualification','Allows explicitly right-censored recovery means. User-acknowledged lost category labels remain unavailable only with a hash-bound authorization and actual predicate evidence; no labels or zero counts are invented.'),
 'cf_history.py':('Read-only final-reader CF','Retains every causally supplied issued command so the native M reader chooses its own pending21ms window; state projection unchanged and no future command invented.'),
 'cf_current_window.py':('Registered F+M / F+ offline CF','Final safety modes use the immutable final M reader and full causal history. Original AV/F0L diagnostic results retain their previous adapter identity.'),
 'cf_monitor.py':('CARE_CF_FINAL_M_READER / offline only','Explicit final-reader diagnostic output tree, full causal history and exact tube-worst map alternative retained; no live process callers.'),
 'controller_binding.py':('Read-only live controller qualification','Optional existing ROS client avoids repeated node startup; every call still freshly reads the complete controller identity. Default CLI behavior is unchanged; P3 output gate is independently attested.'),
}

def run():
    source=TMP/'AV_heartbeat_c3/tree';rows=[];unknown=[]
    prefixes=('src/care_confidence_map/','src/egocentric_arm_planner/','src/care_velocity_controller/')
    groups=[(WORKTREE/prefix).rglob('*') for prefix in prefixes]
    extras=['tb2_online_api.cpp','tb2_forecast_api.cpp','tb2_stock_output_gate.cpp','window_supervisor.py','command_proof.py','tb2_recovery_proof.py','tb2_runtime.py',
            'harness/round22_prearm.py','harness/round22_runtime.py','harness/round11_runtime.py','p3_window_evidence.py','finalize_window.py','current_retention.py','qualify_records.py','cf_history.py','cf_current_window.py','cf_monitor.py','controller_binding.py']
    groups.append([WORKTREE/'experiments/viscdf_round24'/name for name in extras])
    for group in groups:
        for p in group:
            if not p.is_file() or p.is_symlink() or p.suffix not in ('.py','.cpp','.hpp','.h') or '__pycache__'in p.parts:continue
            rel=p.relative_to(WORKTREE);old=source/rel
            if old.exists() and old.read_bytes()==p.read_bytes():continue
            # Limit this supplement to the actual P3 changes, while unchanged
            # accepted AV logging files remain covered by their prior DA.
            rule=RULES.get(p.name)
            if rule is None:
                unknown.append(str(rel));continue
            a=old.read_text().splitlines() if old.exists()else[];b=p.read_text().splitlines()
            hunks=[dict(before=[i+1,j],after=[k+1,l]) for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
            rows.append(dict(file=str(rel),sha256=sha(p),control=rule[0],review=rule[1],hunks=hunks))
    value=dict(qualified=not unknown,baseline=str(source),files=rows,unclassified=unknown,source_review_only=True,physical_qualification=False,canonical_motion_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'))
    save(OUT/'DA/P3_supplement.json',value);print('P3 source audit',len(rows),'unclassified',unknown)
    if unknown:raise RuntimeError('Unclassified P3 production delta')

if __name__=='__main__':run()
