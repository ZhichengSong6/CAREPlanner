"""Classify every Round30 helper difference against the proven Round29 copy."""
import ast,difflib
from common30 import *
CHANGES={
 'round26_common.py':'Round30 namespace and explicit historical R29 alias only.',
 'register_windows.py':'Round30 quotas; only16 no-arm prechecks and one post-cleanup rehearsal enrolled; tests always rejected, no baseline repetitions.',
 'start29.py':'Round30 70/25 quotas, unconditional test prohibition, post-cleanup verification gate; original200ms downstream guard unchanged.',
 'harness/round25_windows.py':'Only install proved optional terminal print correction in this new private launcher.',
 'audit_runtime.py':'Delegate auxiliary classification to this Round30-specific audit; no production/runtime policy.',
 'retention29.py':'Only new c640 windows and round30 packet roots; original byte-verification, caps, replay and static checks unchanged.',
 'paper_bundle.py':'Continue proven Round29 exact-byte NPZ deflate for Round30 core packets; no input sampling, loss or metric changes.',
}
ADDED={
 'common30.py':'Round30 independent paths and atomic evidence serialization.',
 'enroll30.py':'Copy proven helpers and immutable build/config identities; no process launch.',
 'disk30.py':'Read-only protected inventory and cleanup budget preregistration; no deletion.',
 'postprint30.py':'Private optional-print null lookup; AST proof that non-print statements are unchanged.',
 'audit30.py':'Complete auxiliary diff/source audit and immutable production SHA verification.',
 'cleanup30.py':'P0 only inventoried cache retirement and byte-exact native-ZIP duplicate removal in named anomalies; protected paths and science streams retained.',
 'recheck_v2_30.py':'Run original v2 algorithms with all writers redirected; compare every23 output SHA and all1361 original inputs, no simulation or old evidence rewrite.',
 'finish_cleanup30.py':'P0 c/d only: reference-audited unused ELF builds and pre26 non-paper raw, protected paths/aliases retained; immutable per-file retirement ledger, stop at target.',
 'p0_validate30.py':'Exactly16 no-arm smokes, static check, original-v2 redirected recomputation, then one cleanup rehearsal; any failure prohibits further launches and deletion.',
 'd1_geometry30.cpp':'Offline frozen GCDF primitive FK and center-distance ABI, exact21-shape ignored-link contract, no ROS initialization or model changes.',
 'build_d1_30.py':'Build isolated offline geometry ABI against the SHA-bound immutable production risk library; no production artifact overwritten.',
 'diagnostic_geometry30.py':'Offline pure frozen primitive/learned-CDF and exact-FCL comparisons, known-map cells and exact22-mask; no online authority.',
 'd1_endpoints30.py':'Registered geometry-only endpoint checks; developer details public, test scene details sealed and not used for design.',
 'd1_paths30.py':'Registered original-generator geometry-only path witness search; exact continuous metric/FCL and explicit discrete learned-sign scope, sealed test results.',
 'core_evidence30.py':'Read-only immutable historical core CSV/JSON/physics evidence without rewriting old files.',
 'd2_records30.py':'Unique terminal rejection identities and actual native gates; absent exact audited path/batch retained as unresolved, no guessed causes.',
 'd3_d4_30.py':'Read-only source/record evidence for fixed-start20mm gate, replacement-exhaustion and UNKNOWN-only observation triggers.',
 'd5_etp30.py':'Preregistered disjoint1ms simulation-time partition of historical EtP journals and physics; overlaps and counterfactual limits explicit.',
 'amendment30.py':'Non-effective user-review-only test amendment draft; original frozen order/protocol never written or executed; category-only sealed geometry counts.',
 'check_offline30.py':'Regression checks reproduce absolute-entrypoint/cwd P0 bug, exact voxel-union mask holes and terminal-print-only AST; no deployment retry.',
 'package30.py':'One-command original-v2 redirected recomputation and historical D2-D5 derivation; retained geometry certificate aggregation, test details sealed, missing online work explicit.',
 'closeout30.py':'Final evidence/retention/SHA audit and round-scoped resident-monitor timeline; no launches, no cleanup and no test release.',
 'd1_reuse30.py':'Compose supplied immutable native50 physical certificate with exact voxel-union subset and fresh nativeGCDF/floor proofs; no new path search, preserve independent attempts, test details sealed.',
}
def run():
    base=Path(__file__).resolve().parent;rows=[];unknown=[];tracked=set()
    for r in json.loads((OUT/'bootstrap30.json').read_text())['records']:
        p=Path(r['source']).resolve();q=(WORKTREE/Path(r['destination'])).resolve();rel=str(q.relative_to(base));tracked.add(rel)
        assert sha(p)==r['parent_sha256']
        a=p.read_text().replace('viscdf_round29','viscdf_round31');b=q.read_text()
        category='Namespace-only inherited helper'if a==b else CHANGES.get(rel)
        if category is None:unknown.append(rel)
        if q.suffix=='.py':ast.parse(b)
        rows.append(dict(file=rel,classification=category,parent_sha256=sha(p),sha256=sha(q),hunks=[dict(old=[i+1,j],new=[k+1,l])for op,i,j,k,l in difflib.SequenceMatcher(None,a.splitlines(),b.splitlines(),autojunk=False).get_opcodes()if op!='equal']))
    for p in base.rglob('*'):
        rel=str(p.relative_to(base))
        if p.suffix not in('.py','.sh','.cpp')or rel in tracked or '__pycache__'in p.parts:continue
        category=ADDED.get(rel)
        if not category:unknown.append(rel)
        if p.suffix=='.py':ast.parse(p.read_text())
        rows.append(dict(file=rel,classification=category,sha256=sha(p)))
    prod=[]
    for mode in('F0L','AV-R','AV-G','AV-RG','EtP_v13'):
        p=OUT/'c'/('native_'+mode+('_scope2'if mode!='EtP_v13'else'')+'.json')
        original=R29/'c'/p.name;assert sha(p)==sha(original)
        m=json.loads(p.read_text())
        for name,h in m['changed_sources'].items():assert sha(Path(m['source_tree'])/name)==h,name
        for r in m['binaries'].values():assert sha(r['file'])==r['sha256'],r['file']
        prod.append(dict(mode=mode,manifest_sha256=sha(p),mismatches=0))
    r=dict(wall_ns=time.time_ns(),qualified=not unknown,rows=rows,unclassified=unknown,production=prod,native_safety_code_changed=False)
    save(OUT/'DA/runtime_review.json',r);save(OUT/'qualification/DA_RUNTIME.json',dict(qualified=not unknown,review_sha256=sha(OUT/'DA/runtime_review.json')))
    if unknown:raise RuntimeError('Unclassified Round30 differences '+str(unknown))
    print('ROUND30_AUDIT_PASS',len(rows),flush=True)
if __name__=='__main__':run()
