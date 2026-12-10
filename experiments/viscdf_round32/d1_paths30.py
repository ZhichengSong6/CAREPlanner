"""Geometry-only witness search, never an online/native planner run.

The original generator proposes routes. Metric geometry is certified between
samples; the learned sign is checked on the explicit refined knots, matching
the discrete character of the native learned check. No continuous neural
certificate is claimed.
"""
import time,zipfile
from diagnostic_geometry30 import *
class BudgetExceeded(Exception):pass
class Check:
    def __init__(self,g,xyz,voxel,deadline):
        self.g=g;self.xyz=xyz;self.voxel=voxel;self.deadline=deadline;self.cache={};self.fcache={};self.oracle=g.mesh.oracle;self.calls=0
    def metric(self,q):
        if time.monotonic()>self.deadline:raise BudgetExceeded()
        q=np.asarray(q,float);k=q.tobytes()
        if k not in self.cache:self.cache[k]=self.g.gcdf(q,self.xyz);self.calls+=1
        return self.cache[k]
    def clearance(self,q,unused):
        if np.any(q<self.oracle.limits[:,0])or np.any(q>self.oracle.limits[:,1]):return np.zeros(3)
        r=self.metric(q);return np.array([r['occupied_volume_clearance_m'],1. if r['learned_min']is None else r['learned_min'],1.])
    def full(self,q):
        r=self.metric(q);k=np.asarray(q).tobytes()
        if k not in self.fcache:self.fcache[k]=self.g.mesh_clearance(q,self.voxel)
        f=self.fcache[k];return np.array([r['occupied_volume_clearance_m'],f['environment_m']if f['environment_m']is not None else 1e6,f['self_m'],f['ground_m']])
    def edge(self,a,b,unused):
        points={};mesh=self.g.mesh;budget=[20000]
        def add(t,q):
            metric=self.metric(q)
            if not metric['accepted']:return False
            points[t]=(q,self.full(q));return bool(np.all(points[t][1]>np.array([0.,0.,.001,.001])))
        if not add(0.,a)or not add(1.,b):return None
        def refine(lo,hi,depth):
            qa,da=points[lo];qb,db=points[hi];delta=np.ascontiguousarray(abs(qb-qa))
            displacement=self.g.lib.d1_displacement(delta)
            moving=mesh.body_levers[mesh.owners>0]@delta;internal=mesh.internal_levers@delta
            p=np.array([displacement,float(moving.max()),float(internal[:len(mesh.pairs)].max()),float(internal[len(mesh.pairs):].max())])
            if delta.sum()<=.025 and np.all(np.minimum(da,db)>np.array([1e-5,0.,.001,.001])+p/2):return True
            if depth>=24 or budget[0]<=0:return False
            mid=(lo+hi)/2;budget[0]-=1
            if not add(mid,(qa+qb)/2):return False
            return refine(lo,mid,depth+1)and refine(mid,hi,depth+1)
        if not refine(0.,1.,0):return None
        return np.asarray([points[t][0]for t in sorted(points)])
def run():
    out=OUT/'P1/D1';reg=json.loads((out/'registration.json').read_text());g=Geometry()
    generator=load_file('_r30_path_proposals',WORKTREE/'experiments/viscdf_round24/generate_scenes.py')
    scenes=json.loads((R29/'GEN/final_manifest.json').read_text())['scenes'];rows=[]
    save(out/'path_scope.json',dict(wall_ns=time.time_ns(),source_sha256=sha(__file__),reg_sha256=sha(out/'registration.json'),original_generator_sha256=sha(WORKTREE/'experiments/viscdf_round24/generate_scenes.py'),method='Retained witness first, original bidirectional RRT proposal algorithm second',continuous_metric_and_exact_mesh_certificate=True,learned_sign_scope='Explicit refined knots only; not a proof of continuous learned-CDF sign',test_geometry_only=True,no_test_detail_for_design=True))
    for s in sorted(scenes,key=lambda s:(s['split']!='development',s['index'])):
        folder=out/('development'if s['split']=='development'else'sealed_test');target=folder/('%02d_path.json'%s['index'])
        if target.exists():rows.append(json.loads(target.read_text()));continue
        endpoint=json.loads((folder/('%02d_endpoints.json'%s['index'])).read_text());start=time.monotonic();r={k:s[k]for k in('index','case','category','split')};r.update(status=endpoint['status'],path_min_metric_m=None,path_min_exact_m=None,learned_min=None)
        if endpoint['status']not in('起点不合法','终点不合法'):
            with np.load(s['native50_path_file'])as z:path=z['q'];q0=z['q0'];qg=z['qgoal']
            boxes=np.array([[*b['center_m'],*b['size_m']]for b in s['obstacles']],float).reshape(-1,6);idx,xyz=g.cells(boxes);check=Check(g,xyz,merged_cubes(idx),start+reg['path_search_active_wall_budget_s']);witness=None;method='retained_witness';reason=None
            try:
                pieces=[]
                for a,b in zip(path[:-1],path[1:]):
                    p=check.edge(a,b,boxes)
                    if p is None:break
                    pieces.extend(p[:-1])
                else:witness=np.asarray(pieces+[path[-1]])
                if witness is None:
                    witness,method=generator.plan(check,q0,qg,boxes,np.random.RandomState(reg['seed_base']+s['index']),budget=reg['path_search_max_iterations'])
                    if witness is None:reason='Registered2500 proposal budget exhausted; no impossibility claim'
            except BudgetExceeded:reason='Registered600 active-wall-second budget exhausted; no impossibility claim'
            r.update(status='可行'if witness is not None else'预算内未找到（未定）',method=method,reason=reason,unique_metric_evaluations=check.calls)
            if witness is not None:
                path_file=folder/('%02d_witness.npz'%s['index']);np.savez_compressed(path_file,q=witness)
                vals=[check.metric(q)for q in witness];full=[check.full(q)for q in witness]
                r.update(path_sha256=sha(path_file),knots=len(witness),path_min_metric_m=min(x['occupied_volume_clearance_m']for x in vals),path_min_exact_m=np.min(full,axis=0).tolist()[1:],learned_min=min((x['learned_min']for x in vals if x['learned_min']is not None),default=None))
        r['wall_s']=time.monotonic()-start;save(target,r);rows.append(r)
        if s['split']=='development':print('D1_DEV_PATH',s['index'],r['status'],round(r['wall_s'],2),flush=True)
        else:print('D1_TEST_GEOMETRY_PATH_COMPLETED',flush=True)
    save(out/'development_paths.json',dict(rows=[r for r in rows if r['split']=='development']))
    counts={}
    for r in rows:
        if r['split']=='development':continue
        counts.setdefault(r['category'],{});counts[r['category']][r['status']]=counts[r['category']].get(r['status'],0)+1
    sealed=out/'test_geometry_sealed.zip'
    with zipfile.ZipFile(sealed,'w',zipfile.ZIP_DEFLATED)as z:
        for p in sorted((out/'sealed_test').iterdir()):z.write(p,p.name)
    save(out/'test_counts.json',dict(counts=counts,sealed_sha256=sha(sealed),sealed_details_not_used_for_design=True))
    print('D1_ALL39_COMPLETE',flush=True)
if __name__=='__main__':run()
