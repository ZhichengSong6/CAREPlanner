"""All40 v0 scenes: exact full-knowledge25mm occupied-cube feasibility.

Boxes aligned to occupied-cell unions remain boxes, so no point cloud or coarse
mesh approximation replaces a voxel. The environment margin is the actual F0
GCDF0mm. Original1mm self/ground geometry requirements are retained.
"""
import importlib.util,multiprocessing,sys
import numpy as np
from round25_common import *
from gen_prior_check import voxel_boxes
sys.path.extend([str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])

def geometry_module():
    spec=importlib.util.spec_from_file_location('_round25_generation_geometry',WORKTREE/'experiments/viscdf_round24/generate_scenes.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.TMP=TMP/'GEN_native';module.TMP.mkdir(exist_ok=True);return module

def voxel_edge(self,a,b,boxes):
    levers=np.vstack((np.repeat(self.body_levers,len(boxes),axis=0),self.internal_levers));n=len(self.parts)*len(boxes)
    threshold=np.r_[np.zeros(n),np.full(len(self.internal_levers),.001)]
    points={0.:(a,self.constraint_values(a,boxes)),1.:(b,self.constraint_values(b,boxes))};budget=[20000]
    def refine(lo,hi,depth=0):
        qa,da=points[lo];qb,db=points[hi]
        if np.any(da<=threshold)or np.any(db<=threshold):return False
        delta=abs(qb-qa);pad=levers@delta
        if delta.sum()<=.025 and np.all(np.minimum(da,db)>threshold+pad/2):return True
        if depth>=24 or budget[0]<=0:return False
        mid=(lo+hi)/2;q=(qa+qb)/2;points[mid]=(q,self.constraint_values(q,boxes));budget[0]-=1
        return refine(lo,mid,depth+1)and refine(mid,hi,depth+1)
    if not refine(0.,1.):return None
    return np.asarray([points[t][0]for t in sorted(points)])

G=None;MODULE=None
def one(scene):
    folder=OUT/'GEN/v0_voxel'/('%02d'%scene['index']);folder.mkdir(parents=True,exist_ok=True);target=folder/'result.json'
    if target.exists():return json.loads(target.read_text())
    old=R24/'GEN'/('%02d'%scene['index'])/'feasible_path.npz'
    if sha(old)!=scene['path_sha256']:raise RuntimeError('Original feasibility path changed')
    with np.load(old)as z:q0=z['q0'].copy();goal=z['qgoal'].copy();path=z['q'].copy();boxes=voxel_boxes(z['boxes'])
    G.environment_cache.clear();started=time.monotonic_ns();valid=True
    for a,b in zip(path[:-1],path[1:]):
        if G.edge(a,b,boxes)is None:valid=False;break
    method='retained_path_recertified_at_voxel_GCDF0'
    if not valid:path,method=MODULE.plan(G,q0,goal,boxes,np.random.RandomState(2026120654+scene['index']))
    if path is not None:np.savez_compressed(folder/'path.npz',q=path,q0=q0,qgoal=goal,voxel_boxes=boxes)
    result=dict(index=scene['index'],case=scene['case'],seed=scene['seed'],category=scene['category'],split=scene['split'],
                feasible=path is not None,planner=method,retained_path_passed=valid,wall_s=(time.monotonic_ns()-started)/1e9,
                source_scene_sha256=scene['scene_sha256'],source_path_sha256=scene['path_sha256'],voxel_boxes=boxes.tolist(),
                voxel_width_m=.025,environment_GCDF_margin_m=0.,self_ground_margin_m=.001,
                path_sha256=None if path is None else sha(folder/'path.npz'),
                negative_scope=None if path is not None else 'No certified path found within registered2500 RRT iterations; not an impossibility proof.')
    save(target,result);print('Voxel v0',scene['index'],result['feasible'],method,flush=True);return result

def run():
    global G,MODULE
    import types
    MODULE=geometry_module();G=MODULE.Geometry();G.edge=types.MethodType(voxel_edge,G)
    scenes=json.loads((R24/'GEN/manifest.json').read_text())['scenes'];registration=OUT/'GEN/voxel_check_registration.json'
    if not registration.exists():save(registration,dict(seed_base=2026120654,RRT_budget=2500,workers=4,source_sha256=sha(__file__),environment_margin_m=0.,voxel_width_m=.025,prior_checks_sha256=sha(OUT/'GEN/v0_prior_checks.json'),before_any_voxel_result=True))
    elif json.loads(registration.read_text())['source_sha256']!=sha(__file__):raise RuntimeError('Voxel check source changed')
    with multiprocessing.get_context('fork').Pool(4)as pool:rows=pool.map(one,scenes)
    save(OUT/'GEN/v0_voxel_checks.json',dict(rows=rows,passed=sum(r['feasible']for r in rows),total=40,environment_margin_m=0.,voxel_width_m=.025,source_sha256=sha(__file__)))

if __name__=='__main__':
    with allocation('Round25 v0 all40 voxel-feasibility checks'):run()
