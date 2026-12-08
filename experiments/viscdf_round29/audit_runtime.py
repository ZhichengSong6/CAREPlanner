"""Audit Round29 auxiliary enrollment against the preserved Round28 parent."""
import ast,difflib
from round26_common import *
CHANGES={
 'qualify_records.py':'Offline exact contiguous AV-R ANY-target merge provenance: preserves original failed point flags, current real query predicates and explicit not-one-simultaneous-filter scope. Raw logs and all scientific outcomes unchanged; no all-target visibility claim.',
 'paper_bundle.py':'Round29-only ZIP deflate of NPZ serialized bytes instead of STORE; exact member SHA/readback/recomputed metrics unchanged; prevents EtP snapshot duplication inflating core size.',
 'etp_records.py':'Align offline evidence gate with Round29: R-EtP requires one full exploration; formal windows require it only if goal attempt was blocked; actual within-window completion required. Actor/replay code unchanged.',
 'disk_accounting.py':'Add current decision audit, verified core/minimum packets and compression ledger to quick-scan roots; numeric disk/freshness thresholds unchanged.',
 'finalize_window.py':'Offline decision snapshot export before retirement. R-EtP motion is not required per user§2.2; arm, full exploration, actual safety, logging and disk checks remain required. Other rehearsals still require motion.',
 'round26_common.py':'New independent Round29 authority and preserved Round28 pointer.',
 'harness/round11_runtime.py':'Enroll round29 in identical prior, guard and scene paths; no scientific constants changed.',
 'harness/round22_runtime.py':'Enroll round29 ready-only smoke branch; no motion or guard behavior changes.',
 'register_windows.py':'Round29 quotas and four single-use diagnostic levels; L1/L2 prohibit arm.',
 'harness/round22_prearm.py':'Passive RAM-only recording of actual original freshness guard locals after verdict; predicates unchanged.',
 'audit_runtime.py':'Round29 explicit source enrollment and immutable four-build verification.',
}
ADDED={
 'gradient29.py':'Preregister both real7-joint and full point3+joint7 gradient costs with correct metre/radian steps,14/20 O3 evaluations; offline only, no model/online/main-analysis changes.',
 'closeout29.py':'Retained-result eight-way test gate, per-round-only disk interval and separately labeled actual forward timings; no thresholds changed or full-search inference fabricated.',
 'native_filter_any_lineage29.py':'Bind exact original ANY-target predecessor to current same-pose/head contiguous target merge; retain negative point statuses and reject contradictory/ambiguous histories; no ray query or raw rewrite.',
 'hold_events29.py':'Read original retained native CSV, report last named hold and waiting separately, preserve exact timestamps and reasons; no new decision or rerun.',
 'historical_min29.py':'Only explicitly named Round26/27 failed captures after R-GEN/EtP eligibility; exact full1ms/event-stream ZIP byte verification, frozen paper/replay paths and all hardlinks preserved, static postcheck. No general cleanup.',
 'deps29.py':'Append-only parsing of preserved planning-node file/exec traces; actual partial coverage explicit, original Round28 whitelist untouched and no launch gate.',
 'package29.py':'One-command retained-input v2 replay, original historical writers redirected, new core replay and timing equality; no new experiment or original evidence mutation.',
 'etp_summary29.py':'Retained dev-only admission fairness, segmented timing and actual eligibility; rehearsal excluded, original1s timeout and conjunctive failure rule unchanged.',
 'historical_rebuild29.py':'Replay original historical algorithms with every writer redirected to new Round29 outputs; compare six tables and108-window statistics, no old evidence mutation.',
 'speed29.py':'Offline frozen-plan query timing; conditioned actual frustum and retained D3 targets; no simulation or planner changes.',
 'etp_metrics29.py':'Read-only retained EtP event duration, paired admission and timeout summaries; policy and actor unchanged.',
 'summary29.py':'Deterministic retained-core ten-scene summary, original thresholds and overlap explicit; no launch, parameter or excluded-result changes.',
 'minimum29.py':'Preserve exact full1ms stream via verified core plus original post-completion traceback/logs; requires error more than5s after physics and Gazebo, otherwise refuses retirement.',
 'completion29.py':'Post-collection recognition only for exact optional strict_success print KeyError, native COMPLETE/rc0/valid60s/clean shutdown required; original error retained and independent review remains mandatory.',
 'attribution29.py':'Offline measured FK progress, native hold/event evidence and explicit four-way cause; no experiment rerun or planner changes.',
 'pipeline29.py':'Serial fixed-order windows, offline scoring/compression between tasks; stop on any exception or unsuccessful outcome for attribution, no retries.',
 'map_codec29.py':'Lossless full-field byte shuffle and XOR map encoding; every original floating payload SHA checked by readback before replacing a new-round encoding.',
 'wall29.py':'Offline supplementary native-start/cleanup and actual arm/arrival clock timing; no extrapolation or primary timing change.',
 'planner_trace_observer29.py':'Passive procfs identities for planning-node-only traces; same procedure as original010 unarmed probe, no control or ROS inputs.',
 'retention29.py':'Only c639 new safe qualified windows, exact paper replay before raw compression, preserved audit attachment, subsequent static precheck and auxiliary-hash refresh between windows. Historical files excluded.',
 'file_probe29.py':'Separate original010 unarmed planning-node-only seccomp file/exec trace qualification; no whole-launch, Gazebo or supervisor tracing.',
 'decision_export29.py':'Offline exact published D3/D4 and causal map receipt exporter; unpublished search starts/candidate pools explicit unavailable,50MB cap.',
 'start29.py':'Round29146/15 limits, unchanged200ms readiness downstream, original stop preservation,16-smoke and immutable-source gates; DEPS not a gate.',
 'run_task29.py':'Single frozen registered serial task; host census, emitter-based counts and contact lockout; no retries.',
 'static29.py':'Read-only sixteen-profile file, registered controller, scene and exactmask checks; no simulator or file tracing.',
 'smoke29.py':'Untraced ready-only16-profile coverage using L1-proven path, no task starts; independent all1ms verification.',
 'freshness29.py':'Passive RAM-only actual guard-input capture and shutdown flush.',
 'ladder_observe.py':'External read-only one-second process, load and physics-log timing sampler.',
 'ladder29.py':'Single registered no-file-tracing diagnostic level; no automatic repair or retry.',
}
def run():
    base=Path(__file__).resolve().parent;rows=[];unknown=[];tracked=set()
    for record in json.loads((OUT/'bootstrap_sources.json').read_text()):
        old=WORKTREE/record['source'];new=WORKTREE/record['destination'];rel=str(new.relative_to(base));tracked.add(rel)
        assert sha(old)==record['source_sha256'],str(old)
        a=old.read_text();b=new.read_text()
        if new.suffix=='.py':ast.parse(b)
        normalized=a.replace('experiments/viscdf_round28','experiments/viscdf_round29').replace("STUDY/'viscdf_round28'","STUDY/'viscdf_round29'").replace("ROOT/'.runtime_tmp/viscdf_round28'","ROOT/'.runtime_tmp/viscdf_round29'")
        rule='Byte-identical inherited helper'if a==b else'Namespace-only enrollment'if normalized==b else CHANGES.get(rel)
        if not rule:unknown.append(rel)
        rows.append(dict(file=rel,classification=rule,parent_sha256=sha(old),sha256=sha(new),hunks=[dict(old=[i+1,j],new=[k+1,l])for op,i,j,k,l in difflib.SequenceMatcher(None,a.splitlines(),b.splitlines(),autojunk=False).get_opcodes()if op!='equal']))
    for p in base.rglob('*'):
        if p.suffix not in('.py','.sh','.cpp')or str(p.relative_to(base))in tracked:continue
        rel=str(p.relative_to(base));rule=ADDED.get(rel)
        if p.suffix=='.py':ast.parse(p.read_text())
        if not rule:unknown.append(rel)
        rows.append(dict(file=rel,classification=rule,sha256=sha(p)))
    def function(path):return next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='assert_can_arm')
    old=function(WORKTREE/'experiments/viscdf_round28/harness/round22_prearm.py');new=function(base/'harness/round22_prearm.py')
    assert ast.dump(ast.Module(body=old.body,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=new.body[1].body[:-1],type_ignores=[]),include_attributes=False)
    production=[]
    for mode in('F0L','AV-R','AV-G','AV-RG'):
        p=OUT/'c'/('native_'+mode+'_scope2.json');assert sha(p)==sha(R25/'c'/p.name)
        m=json.loads(p.read_text())
        for rel,h in m['changed_sources'].items():assert sha(Path(m['source_tree'])/rel)==h,rel
        for r in m['binaries'].values():assert sha(r['file'])==r['sha256'],r['file']
        production.append(dict(mode=mode,manifest_sha256=sha(p),mismatches=0))
    report=OUT/'DA/runtime_review.json';save(report,dict(qualified=not unknown,rows=rows,unclassified=unknown,production=production,original_guard_AST_unchanged=True,native_safety_code_changed=False))
    save(OUT/'qualification/DA_RUNTIME.json',dict(qualified=not unknown,review_sha256=sha(report)))
    if unknown:raise RuntimeError('Unclassified changes: '+str(unknown))
    print('Round29 auxiliary audit PASS',len(rows),'files; four production builds unchanged; original guard AST unchanged',flush=True)
if __name__=='__main__':run()
