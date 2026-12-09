"""Offline replay of real old/new receipt schemas; never a launch permission."""
import ast
from common31 import *

def run():
    base=WORKTREE/'experiments/viscdf_round31';model=sha(OUT/'c/native_F0L_scope2.json')
    rows=[json.loads(p.read_text())for p in(OUT/'F1/checks/full_chain').glob('*.json')]
    latest=max((r for r in rows if r.get('auxiliary_sources')and r.get('native_manifest_sha256')==model),key=lambda r:r['wall_ns'])
    context=latest['auxiliary_sources'];legacy=sum('auxiliary_sources'not in r for r in rows);assert legacy>0
    cases=rows+[dict(qualified=True),dict(latest,qualified=False),dict(latest,auxiliary_sources={})];results=[]
    def expected_hash(path):
        assert Path(path)==OUT/'c/native_F0L_scope2.json'
        return model
    for name in('dedup_followup31.py','p0_driver31.py'):
        path=base/name;tree=ast.parse(path.read_text())
        clauses=[n for n in ast.walk(tree)if isinstance(n,ast.ListComp)and isinstance(n.elt,ast.Name)and n.elt.id=='p'and n.generators[0].ifs and any(isinstance(k,ast.Constant)and k.value=='auxiliary_sources'for k in ast.walk(n.generators[0].ifs[0]))]
        assert len(clauses)==1
        expression=ast.fix_missing_locations(ast.Expression(clauses[0]))
        got=eval(compile(expression,str(path),'eval'),dict(proofs=cases,reviewed=context,sha=expected_hash,OUT=OUT))
        assert got and{str(ROOT),str(WORKTREE)}.issubset({r['cwd']for r in got})
        assert all(r.get('auxiliary_sources')==context and r.get('qualified')is True and r.get('native_manifest_sha256')==model for r in got)
        results.append(dict(file=str(path),sha256=sha(path),accepted_actual_records=len(got),excluded_legacy_records=legacy,negative_cases=3))
    assert(OUT/'P0/line_stop.json').exists(),'Regression must not reopen the capped stage'
    label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE))
    save(OUT/'AUX/mixed_receipt_checks'/(label+'.json'),dict(qualified=True,cwd=os.getcwd(),rows=results,source_sha256=sha(__file__),actual_predicates_compiled_from_source=True,historical_source_context_only=True,no_current_live_qualification_inferred=True,no_raw_receipt_changed=True,no_stage_reopened=True,wall_ns=time.time_ns()))
    print('MIXED_RECEIPT_OFFLINE_REPLAY_PASS',os.getcwd(),legacy,flush=True)
if __name__=='__main__':run()
