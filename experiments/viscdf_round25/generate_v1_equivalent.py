"""Same seeded generator; evaluate unchanged tree-validity predicate once/node.

No geometry query, RNG draw, candidate, iteration or certificate changes. A
parent precedes its child in the append-only RRT. Thus validity(child) equals
validity(parent) AND its existing directed edge is not a cached rejection.
"""
import inspect
import numpy as np
from round25_common import *
import generate_v1_pairing as original

def valid_indices(tree,certificates):
    nodes,parents=tree;valid=[];flags=[]
    for i,parent in enumerate(parents):
        if parent>=i:raise RuntimeError('RRT parent must precede child')
        good=parent<0 or(flags[parent]and not((nodes[parent].tobytes(),nodes[i].tobytes())in certificates and certificates[(nodes[parent].tobytes(),nodes[i].tobytes())]is None))
        flags.append(good)
        if good:valid.append(i)
    return valid

def test_equivalence():
    rng=np.random.RandomState(2026120658);comparisons=0
    for case in range(2000):
        n=int(rng.randint(1,250));nodes=list(rng.normal(size=(n,7)));parents=[-1]+[int(rng.randint(i))for i in range(1,n)];cert={}
        for i,p in enumerate(parents):
            if p<0:continue
            k=(nodes[p].tobytes(),nodes[i].tobytes());pick=rng.rand()
            if pick<.25:cert[k]=None
            elif pick<.5:cert[k]=np.empty((0,7))
            if rng.rand()<.2:cert[(k[1],k[0])]=None
        def usable(index):
            while parents[index]>=0:
                p=parents[index];k=(nodes[p].tobytes(),nodes[index].tobytes())
                if k in cert and cert[k]is None:return False
                index=p
            return True
        old=[i for i in range(n)if usable(i)];new=valid_indices((nodes,parents),cert)
        if old!=new:raise RuntimeError('Exact RRT validity-list equivalence failed')
        comparisons+=n
    proof=dict(passed=True,seed=2026120658,trees=2000,node_predicates=comparisons,
        invariant='Append-only trees have parent index < child index. Induction: both return exactly those nodes with no rejected directed ancestor edge; original index order retained.',
        numerical_geometry_or_RNG_operations_changed=False,scope='Exact Boolean predicate simplification, not a new path or sampled-collision certificate.',source_sha256=sha(__file__))
    save(OUT/'GEN/validity_equivalence.json',proof)
    return proof

old_prepare=original.prepare
old_one=original.one

def prepare():
    old_prepare();module=original.MODULE;source=inspect.getsource(module.plan)
    a="valid=[i for i in range(len(nodes))if usable(trees[side],i)];opposite=[i for i in range(len(other))if usable(trees[1-side],i)]"
    b="valid=_round25_valid_indices(trees[side],certificates);opposite=_round25_valid_indices(trees[1-side],certificates)"
    if source.count(a)!=1:raise RuntimeError('Original planner predicate changed')
    module.__dict__['_round25_valid_indices']=valid_indices
    exec(compile(source.replace(a,b),str(module.__file__)+'[equivalent-validity]', 'exec'),module.__dict__)

def one(row):
    target=original.BASE/'accepted/GEN'/('%02d'%row['index'])/'result.json';existed=target.exists()
    result=old_one(row)
    if not existed:
        result['equivalent_validity_patch_sha256']=sha(__file__)
        result['validity_equivalence_proof_sha256']=sha(OUT/'GEN/validity_equivalence.json')
        save(target,result)
    return result

def run():
    proof=test_equivalence();path=OUT/'GEN/equivalent_execution_registration.json'
    receipt=dict(wrapper_sha256=sha(__file__),canonical_pairing_source_sha256=sha(original.__file__),proof_sha256=sha(OUT/'GEN/validity_equivalence.json'),
        unchanged=['Every RNG draw','Every geometry query and its order','Candidate cases/layouts','RRT iteration count and sampling','Continuous certificate budgets and bounds','Scene seed/category/split'],
        changed='Ancestor-chain validity recursion replaced by identical parent-before-child Boolean dynamic programming.',
        already_accepted_scenes_reused_unchanged=True,before_any_round25_task_window=True)
    if path.exists():
        if json.loads(path.read_text())!=receipt:raise RuntimeError('Execution equivalence registration changed')
    else:save(path,receipt)
    original.prepare=prepare;original.one=one
    with allocation('Round25 v1 identical seeded RRT with equivalent validity evaluation'):original.run()

if __name__=='__main__':
    import sys
    if '--test-only'in sys.argv:print(test_equivalence(),flush=True)
    else:run()
