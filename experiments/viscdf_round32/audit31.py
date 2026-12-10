"""Complete auxiliary classification and immutable five-build verification."""
import ast,difflib
from common31 import *
def frozen():
    rows=[]
    for mode in('F0L','AV-R','AV-G','AV-RG','EtP_v13'):
        name='native_'+mode+('_scope2'if mode!='EtP_v13'else'')+'.json';p=OUT/'c'/name
        assert sha(p)==sha(R30/'c'/name),'Frozen manifest changed '+name
        m=json.loads(p.read_text())
        for rel,h in m['changed_sources'].items():assert sha(Path(m['source_tree'])/rel)==h,rel
        for r in m['binaries'].values():assert sha(r['file'])==r['sha256'],r['file']
        rows.append(dict(mode=mode,manifest_sha256=sha(p),mismatches=0))
    return rows
def run():
    base=Path(__file__).resolve().parent;labels=json.loads((OUT/'DA/classifications.json').read_text());old=json.loads((OUT/'bootstrap31.json').read_text())['records'];enrolled={(WORKTREE/Path(r['destination'])).resolve().relative_to(base).as_posix():r for r in old};rows=[];unknown=[]
    for p in sorted(base.rglob('*')):
        if not p.is_file()or'__pycache__'in p.parts or p.suffix not in('.py','.sh','.cpp','.hpp','.inc'):continue
        rel=p.relative_to(base).as_posix();text=p.read_text();parent=enrolled.get(rel);hunks=[]
        if p.suffix=='.py':ast.parse(text)
        if parent:
            source=Path(parent['source']);assert sha(source)==parent['parent_sha256'];previous=source.read_text().replace('viscdf_round31','viscdf_round32')
            label='Namespace-only inherited helper'if previous==text else labels.get(rel)
            hunks=[dict(old=[i+1,j],new=[k+1,l])for op,i,j,k,l in difflib.SequenceMatcher(None,previous.splitlines(),text.splitlines(),autojunk=False).get_opcodes()if op!='equal']
        else:label=labels.get(rel)
        if not label:unknown.append(rel)
        rows.append(dict(file=rel,classification=label,sha256=sha(p),hunks=hunks))
    result=dict(wall_ns=time.time_ns(),qualified=not unknown,rows=rows,unclassified=unknown,production=frozen(),classification_sha256=sha(OUT/'DA/classifications.json'))
    save(OUT/'DA/runtime_review.json',result);save(OUT/'qualification/DA_RUNTIME.json',dict(qualified=not unknown,review_sha256=sha(OUT/'DA/runtime_review.json')))
    if unknown:raise RuntimeError('Unclassified auxiliary files '+str(unknown))
    print('ROUND31_AUDIT_PASS',len(rows),flush=True);return result
if __name__=='__main__':run()
