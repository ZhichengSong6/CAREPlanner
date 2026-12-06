"""Identical coarse proposal Boolean, using existing global motion proofs.

If d(anchor)-R|dq|>1mm, the original query must pass: mesh gaps are exact
near55mm and otherwise have AABB lower bounds already >55mm. Ground AABB
support has the same material-motion bound. Uncertain points use the original
query. Proof-only values are NEVER inserted into exact distance caches, so the
original continuous final certificate still computes its original values.
"""
import copy,inspect,sys
import numpy as np
from round25_common import *
import generate_v1_equivalent as base
import generate_v1_pairing as original

def proposed_points(g,points,boxes):
    stats=getattr(g,'_proposal_bound_stats',None)
    if stats is None:stats=g._proposal_bound_stats=dict(exact=0,proved=0)
    anchor=None;values=None;levers=np.vstack((np.repeat(g.body_levers,len(boxes),axis=0),g.internal_levers))
    for q in points:
        if not np.isfinite(q).all()or np.any(q<g.oracle.limits[:,0])or np.any(q>g.oracle.limits[:,1]):return False
        if anchor is not None:
            lower=np.nextafter(values-levers@abs(q-anchor),-np.inf)-1e-10
            if np.all(lower>.001):stats['proved']+=1;continue
        stats['exact']+=1
        # Also applies the unchanged per-layout prior exclusion at the first
        # point, before proof reuse. That condition is constant over this edge.
        if not np.min(g.clearance(q,boxes))>.001:return False
        anchor=q.copy();values=g.constraint_values(q,boxes).copy()
    return True

def test():
    import generate_v1 as initial
    initial.prepare();g=initial.MODULE.Geometry();a=copy.copy(g);b=copy.copy(g)
    a.internal_cache={};a.environment_cache={};b.internal_cache={};b.environment_cache={}
    rng=np.random.RandomState(2026120659);rows=[]
    progress=[p for p in(initial.BASE).rglob('generation_progress.json')if p.parent.name=='18'and 'boxes'in json.loads(p.read_text())]
    box=np.asarray(json.loads(max(progress,key=lambda p:p.stat().st_mtime_ns).read_text())['boxes'])
    for i in range(32):
        q0=rng.uniform(-.15,.15,7)if i<16 else rng.uniform(g.oracle.limits[:,0],g.oracle.limits[:,1])
        q1=np.clip(q0+rng.uniform(-.08,.08,7),g.oracle.limits[:,0],g.oracle.limits[:,1]);points=np.linspace(q0,q1,8);boxes=np.empty((0,6))if i%2 else box
        got=proposed_points(a,points,boxes);expected=all(np.min(b.clearance(q,boxes))>.001 for q in points)
        rows.append(dict(index=i,old=expected,new=got))
        if got!=expected:raise RuntimeError('Proposal Boolean equivalence failed')
    if not a._proposal_bound_stats['proved']:raise RuntimeError('Test never exercised a proof skip')
    source=WORKTREE/'experiments/viscdf_round24/scene_geometry.cpp'
    if 'if(lower>.055'not in source.read_text():raise RuntimeError('Original mesh query cutoff changed')
    value=dict(passed=True,seed=2026120659,segments=32,rows=rows,proof_counts=a._proposal_bound_stats,
        geometry_binary_sha256=sha(g.binary),geometry_source_sha256=sha(source),source_sha256=sha(__file__),
        proof='Use the generator existing configuration-independent per-constraint material levers, common ancestor cancellation, and outward1e-10m rounding. At proof-success points every true mesh gap exceeds1mm, so original near-mesh query or farAABB query also passes. Ground bounding-box support obeys its existing material lever. First point applies original prior/limit guards. Uncertain points query exactly. Exact caches are untouched by proof-only points.',
        original_continuous_certificate_unchanged=True,selection_or_iteration_budget_changed=False)
    save(OUT/'GEN/proposal_skip_equivalence.json',value);print('Proof skip checks',a._proposal_bound_stats,'all32 identical',flush=True)
    return value

def prepare():
    base.old_prepare();module=original.MODULE;source=inspect.getsource(module.plan)
    old="valid=[i for i in range(len(nodes))if usable(trees[side],i)];opposite=[i for i in range(len(other))if usable(trees[1-side],i)]"
    new="valid=_round25_valid_indices(trees[side],certificates);opposite=_round25_valid_indices(trees[1-side],certificates)"
    point="return all(np.min(g.clearance(q,boxes))>.001 for q in np.linspace(a,b,steps+1))"
    if source.count(old)!=1 or source.count(point)!=1:raise RuntimeError('Canonical RRT changed')
    module.__dict__.update(_round25_valid_indices=base.valid_indices,_round25_proposed_points=proposed_points)
    exec(compile(source.replace(old,new).replace(point,'return _round25_proposed_points(g,np.linspace(a,b,steps+1),boxes)'),str(module.__file__)+'[certified-query-skips]','exec'),module.__dict__)

old_one=base.one
def one(row):
    file=original.BASE/'accepted/GEN'/('%02d'%row['index'])/'result.json';existed=file.exists();result=old_one(row)
    if not existed:
        result.update(proposal_proof_skip_source_sha256=sha(__file__),proposal_skip_equivalence_sha256=sha(OUT/'GEN/proposal_skip_equivalence.json'))
        save(file,result)
    return result

def run():
    proof=json.loads((OUT/'GEN/proposal_skip_equivalence.json').read_text())
    if not proof['passed']or proof['source_sha256']!=sha(__file__):raise RuntimeError('Run current-source equivalence checks first')
    file=OUT/'GEN/proposal_skip_registration.json';value=dict(source_sha256=sha(__file__),proof_sha256=sha(OUT/'GEN/proposal_skip_equivalence.json'),
        base_equivalent_source_sha256=sha(base.__file__),canonical_generator_sha256=sha(WORKTREE/'experiments/viscdf_round24/generate_scenes.py'),
        geometry_binary_sha256=proof['geometry_binary_sha256'],final_continuous_certificate_unchanged=True,
        seeds_categories_splits_RRT_iterations_unchanged=True,expected_coarse_proposal_booleans_identical=True,
        geometry_queries='Some positive coarse proposal queries are skipped using original motion proof; none of their bounds enter the exact final-certificate cache.',before_any_round25_task_window=True)
    if file.exists():
        if json.loads(file.read_text())!=value:raise RuntimeError('Proof skip registration changed')
    else:save(file,value)
    base.prepare=prepare;base.one=one;base.run()

if __name__=='__main__':
    if '--test-only'in sys.argv:test()
    else:run()
