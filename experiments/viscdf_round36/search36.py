"""Single-thread, bounded development-only joint-space search."""
import math
import os
import time

import numpy as np

from common36 import OUT, SEED, freeze, read, save, sha
from map_resolution import FrozenGeometry, Roadmap, occupied_lattice, prepare_lattice
from maps36 import historical_windows, snapshots
from routes36 import layouts

DEADLINES = (.5, 2., 10.)
STEP = .18
RADIUS = .05*math.sqrt(3)/2


class DeadlineReached(Exception):
    pass


class LatticeCheck(Roadmap):
    def __init__(self, geometry, xyz, deadline):
        self.geom, self.xyz, self.deadline = geometry, xyz, deadline
        self.radius, self.cache, self.edges = RADIUS, {}, {}

    def metric(self, q):
        if time.perf_counter() >= self.deadline:
            raise DeadlineReached
        return super().metric(q)


class Tree:
    def __init__(self, root):
        self.nodes, self.parent, self.margins = [root], [-1], [math.inf]

    def add(self, sample, guard):
        i=int(np.argmin(np.linalg.norm(np.asarray(self.nodes)-sample, axis=1)))
        parent=self.nodes[i]
        delta=sample-parent
        distance=np.linalg.norm(delta)
        if distance<=1e-10:
            return i, True
        q=sample if distance<=STEP else parent+delta*(STEP/distance)
        margin=guard.edge(parent,q)
        if margin is None:
            return None, False
        self.nodes.append(q)
        self.parent.append(i)
        self.margins.append(min(self.margins[i],margin))
        return len(self.nodes)-1,distance<=STEP


def search(geometry, xyz, start, goal, limit, seed):
    begin=time.perf_counter()
    guard=LatticeCheck(geometry,xyz,begin+limit)
    rng=np.random.default_rng(seed)
    result=dict(success=False,reason='budget',margin_m=None)
    try:
        for name,q in [('start',start),('goal',goal)]:
            clearance, learned, *_=guard.metric(q)
            result[name+'_geometry_margin_m']=clearance
            result[name+'_learned']=learned
            if clearance<0 or (learned is not None and learned<.01):
                result['reason']=f'{name}_guard_rejected'
                break
        if result['reason']=='budget':
            margin=guard.edge(start,goal)
            if margin is not None:
                result.update(success=True,reason='certified_direct',margin_m=margin)
            else:
                a,b=Tree(start),Tree(goal)
                while time.perf_counter()<guard.deadline:
                    sample=b.nodes[0] if rng.random()<.15 else rng.uniform(geometry.limits[:,0],geometry.limits[:,1])
                    i,_=a.add(sample,guard)
                    if i is not None:
                        while True:
                            j,reached=b.add(a.nodes[i],guard)
                            if j is None or reached:
                                break
                        if reached:
                            result.update(success=True,reason='certified_connect',
                                          margin_m=min(a.margins[i],b.margins[j]))
                            break
                    a,b=b,a
    except DeadlineReached:
        pass
    elapsed=time.perf_counter()-begin
    if elapsed>limit and result['success']:
        result.update(success=False,reason='completed_after_limit',margin_m=None)
    return dict(result, wall_s=elapsed,limit_s=limit,queries=len(guard.cache),seed=seed)


def run():
    if os.environ.get('OMP_NUM_THREADS')!='1' or os.environ.get('OPENBLAS_NUM_THREADS')!='1':
        raise RuntimeError('Set single-thread environment before importing NumPy')
    protocol=OUT/'F3/protocol.json'
    freeze(protocol,dict(budgets_s=list(DEADLINES), seed_base=SEED, step_rad=STEP,goal_bias=.15,
                         method='bidirectional RRT-Connect; independent deterministic trial at each budget',
                         guard='5 cm native-aligned cell centers, occupied and UNKNOWN as solid, remove exactly 22 mask cells;'
                               ' frozen sampled learned guard and continuous circumsphere clearance',
                         start='registered development task start for all map snapshots',
                         hints='endpoints only, no certificate interior',
                         program_sha256=sha(__file__)))
    geometry=FrozenGeometry()
    _,_,grid,mask=prepare_lattice(1)
    cases=layouts()
    records=[]

    def trial(layout, kind, xyz, evidence):
        idx=layout['index']
        filename=OUT/'F3/rows'/f'{idx}_{kind}.json'
        if filename.exists():
            row=read(filename)
        else:
            route=read(OUT/'H2/routes'/f'{idx}.json')
            start,goal=np.asarray(route['route']['route_q'])[[0,-1]]
            tests=[] if xyz is None else [search(geometry,xyz,start,goal,t,SEED+idx) for t in DEADLINES]
            row=dict(layout=idx, kind=kind, map=evidence, trials=tests)
            save(filename,row)
        records.append(row)
        print('F3',idx,kind,[r['reason'] for r in row['trials']],flush=True)

    for item in cases:
        xyz,*_=occupied_lattice(item['obstacles'],1)
        trial(item,'known',xyz,dict(world_sha256=item['world_sha256']))
    items={r['index']:r for r in cases}
    for index,root,tag in historical_windows():
        for elapsed, labels, evidence in snapshots(root,tag):
            xyz=None if labels is None else np.ascontiguousarray(grid[(labels!=1)&~mask])
            trial(items[index],f'{elapsed}s',xyz,evidence)
    rollups=[]
    for known in (True,False):
        for budget in DEADLINES:
            group=[row for row in records if (row['kind']=='known')==known]
            values=[x for row in group for x in row['trials'] if x['limit_s']==budget]
            rollups.append(dict(known=known, budget_s=budget, available=len(values), expected=len(group),
                                found=sum(r['success'] for r in values),
                                p50_p99_wall_s=np.percentile([r['wall_s'] for r in values],[50,99]).tolist() if values else None))
    save(OUT/'F3/results.json',dict(rows=records, rollups=rollups, program_sha256=sha(__file__)))


if __name__=='__main__':
    run()
