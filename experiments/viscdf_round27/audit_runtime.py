"""Fail-closed Round26 observer/launcher audit; frozen actors stay immutable."""
import ast,difflib
from round26_common import *

CHANGED={
 'window_storage.py':'Keep all original full-map numerical payloads until qualification and paper replay; skip costly re-encoding immediately before normal verified retirement. Known anomalies retain their full raw and may use lossless encoding. Include actual prearm node-list adapter invocations in preserved evidence. No measurement/decision change.',
 'harness/round22_runtime.py':'EtP-only default-off actor/world/cache binding; one qualified finite prearm membership-consumer fix in the already-instrumented private launch shell, with before/after SHA and invocation evidence; same four frozen actor source/binary/config values. No brake or native safety rule changes.',
 'window_supervisor.py':'Vectorize passive command-interval checks instead of repeated Python iteration over2s history. Same h/200ms/geometry/input checks and hold actions; all new late records checked before pruning; native actor safety unchanged.',
 'start_gate.py':'Require the original stock baseline receipt before Gazebo; existing numerical/live/stop/disk checks unchanged.',
 'harness/round25_windows.py':'Round26 isolated output authority; formal cap92; same production manifest/live/stop/prearm checks. Capture PATH/BASH_ENV and exact read-only readiness adapter source SHA; no predicate/timer change.',
 'harness/round11_runtime.py':'Extend existing diagnostic1227 and historical obstacle binding to round26; preserve first native guard failure snapshot before cleanup. Same1s guard condition/pause/raise logic, no numeric flag change.',
 'harness/round22_prearm.py':'Resolve controller/supervisor observer scripts in Round26 namespace; all native freshness/arm/stop rules unchanged.',
 'run_registered_window.py':'Round26 cohort names; remove obsolete brake-CF retention workflow; one window only, no automatic retry.',
 'finalize_window.py':'Remove brake-CF capture/columns by user instruction; retain physical/optical/DR/LOG review and add actual HOST/RTF evidence. Store R-GEN qualification separately from RH_F0L and bind its fixed scene04, full scene manifest and result SHA.',
 'qualify_records.py':'Exclude brake research columns, require HOST/RTF fields. Existing emitter/D3/D4/DR checks retained; exact contiguous actual selected-state lineage resolves persistent target-merge filter ambiguity without inventing queries or changing raw predicates.',
}
ADDED={
 'bootstrap_template.py':'Auxiliary legacy metadata uses retained closed c636rg019e1 protocol after original retirement. Explicit obsolete611 pre-overlay dependencies retirement list; retained611 hashes still checked, replaced obsolete native identity guard with actual enrolled frozen current source/binary checks before overlay. Original-byte losses disclosed, final native safety/signoff/config unchanged.',
 'check_no_leak.py':'Offline fixtures for resumed-clone child closure, forbidden world reads and missing traces. No Gazebo, arm, quota, production mutation or safety relaxation.',
 'whitelist_c.py':'User revision C exact per-file white-list retirement and static/prefix verification; operates only when invoked, never from a task window. Cleanup deviations and derived-index recovery retained in DR.',
 'storage_scope.py':'Earlier user-authorized TB raw retirement with protected-input hashes; not invoked by any task window.',
 'a1_oracle.py':'Offline original R22 O3 code with only explicit frozen F0 source authority and project-local compile cache; identical a1_mesh.cpp kernel; no online F0 oracle search.',
 'scene_schema.py':'Shared passive empty/single/multi-box reader, exact frozen-world binding and union surface counts; no planner/map/command publication.',
 'static_scene_monitor_multi.py':'Private passive recorder replacement only; all boxes independently described/read, single-box format retained; no production actor mutation or decision input.',
 'check_scenes.py':'Actual39 frozen artifacts through shared scene parser, O3 world reader and22-mask contract; empty/single-box backward checks; no Gazebo or model training.',
 'no_leak.py':'Whole-launch file/process syscall observer, prearm identities of planning ROS PIDs, cloned-child/thread closure, conservative forbidden scene/world access gate; no actor/physics/decision change.',
 'revision_a.py':'User revision A only: immutable SHA freeze of the actual39 scenes, generator sources, fixed development10 and preexisting finite search budget; exact missing-test15 exception, no arbitrary partial corpus and no generation/model changes.',
 'revision_a_driver.py':'User-authorized single owned SIGSTOP/SIGCONT interval; keep original RAM/RNG state, record checkpoint/process/CPU equality before resume. Load only frozen39, one R-GEN, fixed development order, no automatic retries or new repeats. Pause loans never resume the original calculation.',
 'repack_closed_maps.py':'Explicit4 closed old anomalous full-map captures only. Retain every frame and original native index/ZIP; remap causal delta offsets, compress identical delta bytes with zlib9, verify every original full payload SHA before replacing containers. Preserve old inventories/encoding receipts and all original result/qualification evidence; no data retirement or experiment.',
 'share_closed_static.py':'Explicit12 closed private runtimes only, including retained failures. Share identical static scripts/src/devel inodes after full SHA/permissions/owner/mtime comparison; every original path and byte remains. Never change raw logs, maps, models, scientific results, qualification, stops or frozen master actors. Active-runtime guard and explicit per-file allocated-byte ledger.',
 'encode_closed_anomalies.py':'Explicit closed failed-capture allowlist only. Reject any unindexed/truncated container tail before conversion; verify every original decoded full-frame SHA. Retain original indices, old inventories, raw ZIP and failed outcomes/reviews byte-identically; no requalification, experiment, stop release or raw numerical frame deletion.',
 'review_graph_abort.py':'Independent original prearm emitter/physics review of a CLI failure before bootstrap. Arm0/original0/contact0; explicitly no task clearance available, no stop marker exists or is cleared. Preserve full raw and missing-errno limitation.',
 'readiness_pipe.py':'Default-off single private-launcher prearm pipeline patch, surviving original sanitized environment. Complete finite node-list read, same membership predicate/error paths; native actor tree/binaries untouched. No PATH/BASH_ENV transport. When explicitly installed, replace grep-q with draining grep for this exact query only. Same Boolean membership, no retry or fabricated output; no actor source/binary/timer change.',
 'check_readiness_pipe.py':'Actual installed ROS CLI handler and original account-environment sanitizer, Catkin setup, deterministic split-print schedule; prove old EPIPE false-negative and repaired true/false/RPC-error outcomes, native SHA audit. No ROS master, Gazebo, arm or task.',
 'encode_protected_snapshots.py':'Only explicitly protected completed LOG anomaly: existing all-frame encoder verifies every original decoded SHA; preserves original indices/manifests, native ZIP, safety/result bytes and every float frame. Requalifies derived records without task retry. Original compressed containers replaced only after equivalent encoding; no frame/data retirement.',
 'dedup_static_runtime.py':'Only inactive already-paper-retired normal scripts/src/devel; verify identical bytes/permissions before sharing immutable content inodes. Every original path remains byte-identical. No journal, model weight, production-source mutation, raw retirement or decision change.',
 'retain_record_anomaly.py':'Preserve original failed LOG review and every raw input; requalify only immutable existing records and create an explicit full-raw retention exception. Never retries a task, changes the result or retires anomalous raw.',
 'check_filter_lineage.py':'Actual recorded ambiguous selections plus counterexamples and prior packet regression; exercise immutable F0 merge method without ROS/model construction. No new ray query, experiment, raw rewrite or decision change.',
 'native_filter_lineage.py':'Offline exact immediately-preceding producer-selected obligation-state lineage at identical7q/head/mask. Inherit actual carried receipt IDs for retained targets; reject discontinuities, future receipts and intervening contrary predicates. No raw rewrite, new query or later-map visibility claim.',
 'compact_private_diagnostics.py':'Only already-paper-retired safe normal windows: preserve full private map-query receipts byte-exactly in verified ZIP and retire unneeded callback-lock debug timeline. Keep all anomalies, D3/D4/emitter inputs, binaries and weights. Inactive-runtime ownership check and explicit per-file ledger.',
 'attribute_window.py':'Record an explicit analyst-chosen cause from actual in-window planner/D4 evidence; no automatic cause selection or retries. Require safe finalized LOG, preserve anomalies, replay paper inputs before authorized normal retirement.',
 'paper_tables.py':'Retained-input paper accuracy/VQ/statistical tables only; no model/ray/timing experiment. Explicit historical latency aggregate limitation and108-window statistics gate. Run only between windows under exclusive lease.',
 'review_prearm_stop.py':'Independent raw producer/contact and actual saved prearm pose/map geometry review. Clearly labels empty post-arm interval; never invents a60s result.',
 'stop_archive.py':'Resolve and move only independently reviewed diagnostic markers byte-identically with before/after SHA; never touch safety markers. Preserve old evidence hashes after moves and disclose late initial archiving.',
 'check_start_gate.py':'Pure missing/complete/failed dependency fixtures plus EtP formal denial. Does not launch ROS, clear stops or modify real controller receipts.',
 'etp_records.py':'Validate actual EtP candidate/score/native-signoff journals; explicit natural60s right censoring preserves unfinished stage identity, actor exceptions fail. No invented gain or permission to move.',
 'check_vector_supervisor.py':'Offline synthetic interval equivalence,unchanged safety predicates and actual-record component timing; no new Gazebo trial.',
 'facility_exclusion.py':'One hash-bound independently safe early observer-abort replacement under inherited rules; original formal quota remains charged, raw retained. Cannot exclude a valid finalized outcome.',
 'partial_window_review.py':'Independent1ms causal-map/emitter review of an actually armed interval, including optional all-retained cleanup extent for failed rehearsal. Never qualifies an arrival or decision journal; actual safety violations create retained global stop.',
 'vector_command_history.py':'Conservative array implementation of publication intervals; no command output or safety threshold changes. Earliest negative persists; overlapping and late records are checked.',
 'statistics26.py':'Registered Wilson/within-task bootstrap/exact signed-rank/window-cluster statistics. Refuses comparative output before all108 repeated inputs; records input hashes.',
 'guard_owner_observation.py':'One failure-only result-field assignment in the private launcher; captures original now/guard values before cleanup. Removing that assignment yields the identical original AST, including1s stop condition.',
 'etp_policy.py':'Preregistered32/64 gain-ranking,goal-first,four-signoff,10s decision kernel only. Native adapter and EtP build/rehearsal remain unqualified; never authorizes motion from a geometric preview.',
 'admission.py':'Read-only fixed next-window preflight; no valid outcome retries; one evidence-bound early facility exclusion remains charged; pending attribution/retention or GEN priority stops batch.',
 'batch26.sh':'Serial frozen relative order, no retries; fail on launcher/qualification/attribution failure, stop for GEN priority. Explicit0..600s between-window GEN computation slice(default60); unchanged search budgets/RNG/actor settings and no offline numerical worker during a window.',
 'audit_runtime.py':'Explicit per-file inherited/diff/new-helper classification and immutable production SHA checks; unknown files invalidate runtime qualification.',
 'round26_common.py':'Round26 paths, atomic receipts and host-ownership interface; no job starts on import.',
 'round25_common.py':'Explicit compatibility namespace pointing inherited observers exclusively at Round26.',
 'initialize.py':'Immutable user authority,81 relative repetitions, statistical definitions and EtP parameters before any formal window.',
 'tb_closeout.py':'Stopped-only original-checkpoint/table/raw-source audit and verified temporary duplicate retirement. No model or trial execution.',
 'host_control.py':'Explicit SIGSTOP/SIGCONT of identity-bound GEN groups; original coordinator retains lock; Round26 host lease requires all stopped. Revision A can lend an explicitly opted-in pause only to its live identity-matched owner/descendants; loans send no signals. Checkpoint mismatch blocks resume. No RRT restart or arbitrary process kill.',
 'host_metrics.py':'Recorded clock1s-bin RTF and original registered-interval overlap; disclose unavailable tail ticks and unknown historical unregistered work.',
 'host_monitor.py':'External host census, stopped-GEN verification and diagnostic abort on unexpected computation. No decision input modification.',
 'run26.py':'Install only the SHA-qualified finite prearm node-list stream adapter, recording its invocation; no native source/binary/predicate/timer changes. One fixed window under stopped GEN, producer-based accounting, no valid result retries; a single evidence-bound early facility abort can be replaced once, charged. Require SHA-bound successful scene04 R-GEN before generated development tasks; preserve RH_F0L. Paper retention after verified result.',
 'register_windows.py':'Frozen relative repetition order, fresh F0L batch, exact certified GEN development10 only; SHA-bound load receipt for original40 or the user revision A exact frozen39. No test window or additional repeat. EtP not yet eligible.',
 'paper_bundle.py':'<=50MB paper sufficient inputs; exact replay before explicit irreversible retirement, including unneeded inactive private ROS logs. Backfill log-only retirement requires an existing verified packet and preserved original replay source; protect all anomalies and active runtimes. No raw-stream reconstruction claim.',
 'verify_gen.py':'Exact native50 artifact/loading binding: original40 or user revision A immutable39 missing only test15; preserve design/splits and require freeze/source/scene SHA. Reject arbitrary partial sets or stale loading receipts.',
 'gen_prior_check.py':'Inherited native50 prior overlap geometry; no scenario generation or new acceptance rule.',
 'check_scene_loading.py':'Paused Gazebo scene-only loading without robot/planner/motion; only original40 or user-authorized immutable39. Separate SHA-bound loading receipt; never rewrite the frozen manifest. No added task window.',
}

def run():
    base=WORKTREE/'experiments/viscdf_round27';rows=[];unknown=[]
    for record in json.loads((OUT/'runtime_copy_identity.json').read_text()):
        old=WORKTREE/record['source'];new=WORKTREE/record['destination'];rel=str(new.relative_to(base))
        a=old.read_text();b=new.read_text();ast.parse(b)
        rule='Inherited byte-identical observer, using explicit Round26 compatibility authority'if a==b else CHANGED.get(rel)
        if rule is None:unknown.append(rel)
        rows.append(dict(file=record['destination'],sha256=sha(new),source_sha256=sha(old),classification=rule,
            hunks=[dict(old=[i+1,j],new=[k+1,l])for op,i,j,k,l in difflib.SequenceMatcher(None,a.splitlines(),b.splitlines(),autojunk=False).get_opcodes()if op!='equal']))
    tracked={r['file']for r in rows};extra=[]
    for p in list(base.rglob('*.py'))+list(base.rglob('*.sh')):
        rel=str(p.relative_to(base));full=str(p.relative_to(WORKTREE))
        if full in tracked:continue
        rule=ADDED.get(rel)
        if rule is None:unknown.append(rel)
        if p.suffix=='.py':ast.parse(p.read_text())
        extra.append(dict(file=full,sha256=sha(p),classification=rule))
    production=[]
    for mode in('F0L','AV-R','AV-G','AV-RG'):
        p=OUT/'c'/('native_'+mode+'_scope2.json');old=R25/'c'/p.name
        if sha(p)!=sha(old):raise RuntimeError('Frozen mode manifest changed')
        d=json.loads(p.read_text())
        if Path(d['source_tree'])!=FROZEN_AVX:raise RuntimeError('Wrong production tree')
        for rel,h in d['changed_sources'].items():
            if sha(FROZEN_AVX/rel)!=h:raise RuntimeError('Frozen production source changed')
        for row in d['binaries'].values():
            if sha(row['file'])!=row['sha256']:raise RuntimeError('Frozen production binary changed')
        production.append(dict(mode=mode,manifest_sha256=sha(p),source_binary_mismatches=0))
    review=OUT/'DA/runtime_review.json';save(review,dict(qualified=not unknown,rows=rows,
        additional_helpers=extra,unclassified=unknown,production=production,
        native_safety_code_changed=False,stock_controller_unchanged=True,brake_layer_forbidden=True))
    save(OUT/'qualification/DA_RUNTIME.json',dict(qualified=not unknown,review_sha256=sha(review)))
    if unknown:raise RuntimeError('Unclassified runtime differences '+str(unknown))
    print('Round26 runtime audit PASS',len(rows),'inherited,',len(extra),'added, frozen actors unchanged',flush=True)

if __name__=='__main__':run()
