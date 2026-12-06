"""V0 seeded generator with prior exclusion and exact voxel feasibility added.

Keep original design, RNG, attempts, category definitions, collision model and
task endpoints. No task-window results enter this offline construction.
"""
import importlib.util, multiprocessing, shutil, types
import numpy as np
from round25_common import *
from gen_prior_check import prior_ids, overlap, voxel_boxes
from gen_voxel_check import geometry_module, voxel_edge

BASE=OUT/'GEN_versions/v1'; MODULE=None; IDS=None

def prepare():
    global MODULE,IDS
    MODULE=geometry_module(); IDS=prior_ids()['1227']; original=MODULE.Geometry
    MODULE.OUT=BASE; MODULE.TMP=TMP/'GEN_v1_native'; MODULE.TMP.mkdir(exist_ok=True)
    class Geometry(original):
        def clearance(self,q,boxes):
            value=super().clearance(q,boxes)
            if len(boxes) and overlap(boxes,IDS,.05)['overlap_cells']:
                value[0]=-1.
            return value
        def edge(self,a,b,boxes):
            if len(boxes)and overlap(boxes,IDS,.05)['overlap_cells']:return None
            raw=super().edge(a,b,boxes)
            if raw is None:return None
            if not len(boxes):return raw
            voxel=voxel_edge(self,a,b,voxel_boxes(boxes))
            return None if voxel is None else raw
    MODULE.Geometry=Geometry

def one(index):
    MODULE.run(index)
    result=BASE/'GEN'/('%02d'%index)/'result.json'
    r=json.loads(result.read_text());boxes=np.array([b['center_m']+b['size_m']for b in r['obstacles']])
    checks={str(width):overlap(boxes,IDS,width)for width in(.025,.05)}
    if any(v['overlap_cells']for v in checks.values()):raise RuntimeError('Prior exclusion failed')
    r.update(version='v1',round25_constraint_wrapper_sha256=sha(__file__),prior_checks=checks,
             voxel_feasible=True,voxel_width_m=.025,voxel_GCDF_margin_m=0.,raw_mesh_margin_m=.001,
             same_total_seed_category_case_split=True,loaded=False)
    save(result,r);print('V1 completed',index,r['category'],'attempt',r['attempt'],flush=True)
    return r

def run():
    registration=OUT/'GEN/v1_registration.json'
    record=dict(wrapper_sha256=sha(__file__),original_generator_sha256=sha(WORKTREE/'experiments/viscdf_round24/generate_scenes.py'),
                voxel_certificate_sha256=sha(WORKTREE/'experiments/viscdf_round25/gen_voxel_check.py'),
                original_design_sha256=sha(R24/'GEN/design.json'),total_seed=202612052440,
                constraints=['No box intersects requested25mm or actual50mm prior volume','Exact occupied25mm cube-union path certificate'],
                preserved=['40 case assignments','10 development /30 test split','10 scenes per category','scene seeds','RNG and proposal budgets','raw mesh1mm certificate'],
                before_any_v1_task_window=True)
    if registration.exists():
        if json.loads(registration.read_text())!=record:raise RuntimeError('Cannot change v1 construction registration')
    else:save(registration,record)
    (BASE/'GEN').mkdir(parents=True,exist_ok=True)
    prepare();rows=MODULE.design()
    if sha(BASE/'GEN/design.json')!=sha(R24/'GEN/design.json'):raise RuntimeError('Original fixed assignments changed')
    # Empty-scene reference paths are immutable geometry proofs, independent of
    # the new layout constraints. Reuse only byte-identical original files.
    ref=BASE/'GEN/reference_paths';ref.mkdir(exist_ok=True)
    for source in(R24/'GEN/reference_paths').glob('*'):
        if source.suffix not in('.npz','.json'):continue
        target=ref/source.name
        if not target.exists():shutil.copyfile(source,target)
        if sha(target)!=sha(source):raise RuntimeError('Reference path copy changed')
    save(BASE/'GEN/source_assignment.json',dict(source_sha256=record['original_generator_sha256'],completed_scene_indices=[]))
    with multiprocessing.get_context('fork').Pool(4)as pool:results=pool.map(one,[r['index']for r in rows])
    manifest=dict(version='v1',v0_status='invalidated_by_prior_intersections',scenes=results,
                  design_sha256=sha(BASE/'GEN/design.json'),registration_sha256=sha(registration),
                  development=10,test=30,loading_complete=False,test_used_for_online_tuning=False,
                  wrapper_sha256=sha(__file__),source_generator_sha256=record['original_generator_sha256'])
    save(BASE/'GEN/manifest.json',manifest);save(OUT/'GEN/final_manifest.json',manifest)
    print('V1 all40 feasibility complete; loading still required',flush=True)

if __name__=='__main__':
    with allocation('Round25 v1 prior-excluded voxel-feasible generation'):run()
