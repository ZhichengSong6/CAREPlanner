"""Actual-scene point-label equivalence for the EtP frustum batching change."""
import importlib.util,time
import numpy as np
from round26_common import *

def run(version):
    manifest=json.loads((OUT/'c'/('native_EtP_'+version+'.json')).read_text())
    from a1_oracle import Oracle
    from oracle_gain import OracleGain
    oracle=Oracle();rng=np.random.RandomState(2026112620)
    grid=np.indices((38,38,23)).reshape(3,-1).T*.05+[-.95,-.95,0.]
    poses=[np.zeros(7),*rng.uniform(oracle.limits[:,0],oracle.limits[:,1],size=(2,7))]
    scenes=json.loads((OUT/'GEN/final_manifest.json').read_text())['scenes']
    rows=[]
    for scene in [next(s for s in scenes if s['index']==4),next(s for s in scenes if s['index']==6)]:
        gain=OracleGain(oracle,scene['world_file'])
        for index,q in enumerate(poses):
            began=time.perf_counter();a=gain._reference_labels(q,grid);old_s=time.perf_counter()-began
            began=time.perf_counter();b=gain.labels(q,grid);new_s=time.perf_counter()-began
            assert np.array_equal(a,b),'O3 labels changed'
            rows.append(dict(scene=scene['index'],pose=index,points=len(grid),head_labels=int(a.size),differences=0,reference_wall_s=old_s,optimized_wall_s=new_s))
    receipt=dict(passed=True,box_cases=True,rows=rows,optimization_scope='Same frustum/mesh/ground/box predicates, skip all-frustum-negative points; no gain approximation',
        source_sha256=sha(WORKTREE/'experiments/etp_round27/oracle_gain.py'),manifest_sha256=sha(OUT/'c'/('native_EtP_'+version+'.json')))
    save(OUT/'ETP/oracle_equivalence.json',receipt);print('EtP O3 equivalence PASS',sum(r['head_labels']for r in rows),'head labels',flush=True)

if __name__=='__main__':
    import sys
    run(sys.argv[1])
