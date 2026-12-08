"""Explicit Round28 auxiliary delta audit; unknown changes fail closed."""
import ast,difflib
from round26_common import *

CHANGES={
 'check_start_gate.py':'Retain dependency rejection fixtures; replace obsolete Round26 blanketEtP denial with Round28 deployment-stop and contact-stop predicates. Pure temporary fixtures, no actual marker or launch changes.',
 'window_supervisor.py':'Refresh clock after file read; if a clock callback advances during command processing with unread evidence, immediately drain once before applying unchanged200ms threshold. Same every-frame geometry/contact/producer checks.',
 'review_prearm_stop.py':'Independent no-arm review checks every actual 1ms pre/post physical pose against the saved bootstrap map, rather than a single initial pose; no task or safety changes.',
 'round26_common.py':'Round28 authority and historical R26/R27 pointers only; no actor or numeric decision changes.',
 'harness/round11_runtime.py':'Enroll round28 in the existing 1227 prior, historical scene and private guard-observer paths. Same values and predicates.',
 'harness/round22_runtime.py':'Default-off ready-before-arm smoke return before task-window or benchmark-arm publication; passive stock audit uses enrolled path. Frozen actor sources untouched.',
 'harness/round25_windows.py':'Round28146/10 quotas and qualified stage gates; immutable production manifests and observer checks retained.',
 'bootstrap_template.py':'Read an identical retained legacy protocol copy from permanent Round28 inputs; no dependency on a soon-compacted failed runtime.',
 'register_windows.py':'Fixed16 smoke combinations, development10, R-GEN/R-EtP/AV rehearsals, and gated immutable116 test order only; no repeated old task experiments.',
 'start_gate.py':'Round28 preregistration, smoke, line/counter/contact gates; unchanged disk14GB reserve and native/source/controller identity checks.',
 'run26.py':'Legacy runner not used by Round28; kept only as a historical source reference.',
 'audit_runtime.py':'Explicit inherited/namespace/source classification and four immutable production manifest/source/binary checks.',
}
ADDED={
 'closeout28.py':'Administrative summary from finished receipts, scoped disk history and package hashes; refuses missing independent smoke evidence and never starts windows. Missing tasks and failed gates remain explicit.',
 'dependencies28.py':'Offline reanalysis of actual launch traces includingexec; preserve original post-shutdown hashes and git-backed old helper bytes; append actual paths to retention whitelist. Partial16-profile coverage never qualified.',
 'input_geometry28.py':'Descriptive pure FK/FOV check of frozen speed inputs, identifying exact outside-frustum fast-path proportion; no new timed experiment, ray call or inference.',
 'failure_rebuild28.py':'Pure vector FK and original packet/csv recompute F0L failure progress, final/best error and hold events; verifies every number against accepted original; no rays, model or simulator.',
 'package28.py':'One-command retained-input historical six-table reconstruction plus81-window census/RTF,39 task overlaps, exact timing-array percentiles andEtP replay input/build verification. Missing online experiments remain explicit.',
 'speed28.py':'Preregister and measure identical causal saved map/q/UNKNOWN inputs using actual V1, AV-A and auditedEtP O3 APIs; retain every timing and explicitly mark unavailable whole-decision measurements.',
 'check_supervisor_clock.py':'Bounded clock-race fixture includes the actual23.018 to23.279s jump, no-data, no-jump, second-retry and caught-up cases; no Gazebo or native changes.',
 'check_smoke_mode.py':'Actual private observer patch fixture proves successful/failed smoke hooks cannot reach arm after environment sanitization; ordinary task observer has no smoke hook.',
 'check_open_dependencies.py':'Offline syscall fixtures cover resolved relative opens, openat2 flags, resumed opens and failed search paths; no Gazebo or source mutation.',
 'preregister28.py':'Write immutable fixed29-scene116-row order and preregistered analysis contract, with unresolved user choices preventing actual windows.',
 'smoke_mode.py':'Before task-window/benchmark-arm publication, require real readiness/controller and actual22-mask geometry, V1/environment/mesh hashes; write deliberate no-task shutdown proof.',
 'deployment_identity.py':'Bind a mode/scene/current build and relevant deployed helper source hashes; any related deployment change invalidates smoke qualification.',
 'open_dependencies.py':'Actual successful file/process syscall dependency audit, immutable regular inputs SHA plus explicit mutable/output/virtual classifications; no deletions.',
 'smoke28.py':'Whole-launch strace of a private ready-before-arm smoke; never append task starts; classify real emitter motion0 and clean native shutdown; persist every attempt.',
 'run28.py':'Stage-gated single task runner and counters; no automatic result retry, no test before seven frozen prerequisites.',
}

def run():
    base=WORKTREE/'experiments/viscdf_round28';rows=[];unknown=[]
    for record in json.loads((OUT/'runtime_copy_identity.json').read_text()):
        old=WORKTREE/record['source'];new=WORKTREE/record['destination'];rel=str(new.relative_to(base));a=old.read_text();b=new.read_text()
        if new.suffix=='.py':ast.parse(b)
        normalized=a.replace('experiments/viscdf_round27','experiments/viscdf_round28').replace("STUDY/'viscdf_round27'","STUDY/'viscdf_round28'").replace("ROOT/'.runtime_tmp/viscdf_round27'","ROOT/'.runtime_tmp/viscdf_round28'")
        rule='Byte-identical inherited helper'if a==b else'Namespace-only inherited helper; production algorithm unchanged'if normalized==b else CHANGES.get(rel)
        if rule is None:unknown.append(rel)
        rows.append(dict(file=record['destination'],sha256=sha(new),source_sha256=sha(old),classification=rule,
            hunks=[dict(old=[i+1,j],new=[k+1,l])for op,i,j,k,l in difflib.SequenceMatcher(None,a.splitlines(),b.splitlines(),autojunk=False).get_opcodes()if op!='equal']))
    tracked={r['file']for r in rows};extra=[]
    for p in list(base.rglob('*.py'))+list(base.rglob('*.sh')):
        full=str(p.relative_to(WORKTREE));rel=str(p.relative_to(base))
        if full in tracked:continue
        rule=ADDED.get(rel)
        if not rule:unknown.append(rel)
        if p.suffix=='.py':ast.parse(p.read_text())
        extra.append(dict(file=full,sha256=sha(p),classification=rule))
    production=[]
    for mode in['F0L','AV-R','AV-G','AV-RG']:
        path=OUT/'c'/('native_'+mode+'_scope2.json');assert sha(path)==sha(R25/'c'/path.name)
        m=json.loads(path.read_text())
        for rel,h in m['changed_sources'].items():assert sha(Path(m['source_tree'])/rel)==h,rel
        for row in m['binaries'].values():assert sha(row['file'])==row['sha256'],row['file']
        production.append(dict(mode=mode,manifest_sha256=sha(path),mismatches=0))
    review=OUT/'DA/runtime_review.json';save(review,dict(qualified=not unknown,rows=rows,additional_helpers=extra,unclassified=unknown,production=production,native_safety_code_changed=False))
    save(OUT/'qualification/DA_RUNTIME.json',dict(qualified=not unknown,review_sha256=sha(review)))
    if unknown:raise RuntimeError('Unclassified changes: '+str(unknown))
    print('Round28 runtime audit PASS',len(rows),'inherited,',len(extra),'new; four actors unchanged',flush=True)

if __name__=='__main__':run()
