"""Audit Round29 auxiliary enrollment against the preserved Round28 parent."""
import ast,difflib
from round26_common import *
CHANGES={
 'round26_common.py':'New independent Round29 authority and preserved Round28 pointer.',
 'harness/round11_runtime.py':'Enroll round29 in identical prior, guard and scene paths; no scientific constants changed.',
 'harness/round22_runtime.py':'Enroll round29 ready-only smoke branch; no motion or guard behavior changes.',
 'register_windows.py':'Round29 quotas and four single-use diagnostic levels; L1/L2 prohibit arm.',
 'harness/round22_prearm.py':'Passive RAM-only recording of actual original freshness guard locals after verdict; predicates unchanged.',
 'audit_runtime.py':'Round29 explicit source enrollment and immutable four-build verification.',
}
ADDED={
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
