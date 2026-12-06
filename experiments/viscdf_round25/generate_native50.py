"""User continuation: preserve design/checkpoints, add actual50mm feasibility.

The prior25mm witnesses stay immutable. Accepted layouts first receive a new
50mm continuous certificate; only failures/pending layouts are reconstructed
under the additional50mm condition using the registered RNG checkpoints.
"""
import copy,multiprocessing,shutil,types
import numpy as np
from round25_common import *
from gen_prior_check import prior_ids,overlap,voxel_boxes
from gen_voxel_check import geometry_module,voxel_edge

OLD_BASE=OUT/'GEN_versions/v1'
BASE=OUT/'GEN_versions/v1_native50'
G=None

def prepare_native50():
    import generate_v1_pairing as pairing
    import generate_v1_proof_skip as fast
    fast.prepare();module=pairing.MODULE;original=module.Geometry
    fixed_prior=prior_ids()['1227']
    class Native50(original):
        def clearance(self,q,boxes):
            # The inherited wrapper computes FCL/self/ground first and then
            # overwrites environment clearance with -1 for a prior-overlap
            # layout. Every caller rejects that layout using this first
            # component. Skip only those unused expensive values; successful
            # layouts retain their original exact clearance vector.
            key=np.asarray(boxes).tobytes()
            if getattr(self,'_native50_prior_key',None)!=key:
                self._native50_prior_key=key;self._native50_prior_bad=bool(len(boxes)and overlap(boxes,fixed_prior,.05)['overlap_cells'])
            if self._native50_prior_bad:return np.asarray([-1.,np.inf,np.inf])
            return super().clearance(q,boxes)
        def edge(self,a,b,boxes):
            edge=super().edge(a,b,boxes)
            if edge is None or not len(boxes):return edge
            return edge if voxel_edge(self,a,b,voxel_boxes(boxes,.05))is not None else None
    module.Geometry=Native50

def one_native50(row):
    import generate_v1_pairing as pairing
    path=BASE/'accepted/GEN'/('%02d'%row['index'])/'result.json'
    existed=path.exists();result=pairing.one(row)
    if not existed:
        result.update(native50_feasible=True,native_voxel_width_m=.05,
            native50_certificate_source_sha256=sha(__file__),reused_old_layout_after_native50_certificate=False,
            native50_path_file=result['path_file'],native50_path_sha256=result['path_sha256'])
        save(path,result)
    return result

def certify(row):
    source=OLD_BASE/'accepted/GEN'/('%02d'%row['index'])/'result.json'
    target=BASE/'recertification'/('%02d.json'%row['index'])
    if target.exists():return json.loads(target.read_text())
    if not source.exists():return dict(index=row['index'],pending_old_construction=True)
    scene=json.loads(source.read_text());original=Path(scene['path_file'])
    if sha(original)!=scene['path_sha256']:raise RuntimeError('Old path changed')
    with np.load(original)as z:path=z['q'].copy();raw=z['boxes'].copy();q0=z['q0'].copy();qgoal=z['qgoal'].copy()
    boxes=voxel_boxes(raw,.05);G.environment_cache.clear();G.internal_cache.clear();full=[];passed=True;began=time.monotonic_ns()
    for a,b in zip(path[:-1],path[1:]):
        edge=voxel_edge(G,a,b,boxes)
        if edge is None:passed=False;break
        full.extend(edge[:-1])
    native_path=None
    if passed:
        full.append(path[-1]);dest=BASE/'accepted/GEN'/('%02d'%row['index']);dest.mkdir(parents=True,exist_ok=True)
        for name,key in [('scene.world','world_file'),('feasible_path.npz','path_file')]:
            old=Path(scene[key]);new=dest/name
            if not new.exists():shutil.copyfile(old,new)
            if sha(old)!=sha(new):raise RuntimeError('Reused scene witness differs')
        native_path=dest/'native50_path.npz';np.savez_compressed(native_path,q=np.asarray(full),q0=q0,qgoal=qgoal,voxel_boxes=boxes)
        scene.update(native50_feasible=True,native50_path_file=str(native_path),native50_path_sha256=sha(native_path),
            native_voxel_width_m=.05,native50_certificate_source_sha256=sha(__file__),
            world_file=str(dest/'scene.world'),path_file=str(dest/'feasible_path.npz'),
            reused_old_layout_after_native50_certificate=True,loaded=False)
        save(dest/'result.json',scene)
    result=dict(index=row['index'],old_scene_sha256=scene['scene_sha256'],old_path_sha256=scene['path_sha256'],
        feasible=passed,wall_s=(time.monotonic_ns()-began)/1e9,native_voxel_width_m=.05,
        native50_path_sha256=None if native_path is None else sha(native_path),source_sha256=sha(__file__),
        rejection_scope=None if passed else 'Retained path failed continuous50mm occupied-cube certificate; scene is sent to registered seeded reconstruction, not declared physically impossible.')
    save(target,result);print('Native50 recert',row['index'],passed,flush=True);return result

def reconstruct():
    import generate_v1 as initial
    import generate_v1_pairing as pairing
    import generate_v1_proof_skip as fast
    initial.BASE=BASE;pairing.BASE=BASE
    # Copy exact pre-attempt RNG checkpoints. Existing accepted50mm layouts
    # are never changed. These checkpoints retain prior rejected attempts.
    for source in OLD_BASE.rglob('generation_progress.json'):
        target=BASE/source.relative_to(OLD_BASE)
        if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    for source in OLD_BASE.rglob('design.json'):
        target=BASE/source.relative_to(OLD_BASE)
        if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    for relative in('pairing_reference_paths','GEN/reference_paths'):
        shared=BASE/relative;shared.mkdir(parents=True,exist_ok=True)
        for source in(OLD_BASE/relative).glob('*'):
            if source.suffix not in('.npz','.json'):continue
            target=shared/source.name
            if not target.exists():shutil.copyfile(source,target)
            if sha(source)!=sha(target):raise RuntimeError('Reference geometry proof changed')
    # Do not use the old run wrapper, which owns the old25mm registration and
    # host lease. Only its unchanged pairing/RNG/continuous-proof routines.
    prepare_native50();rows=pairing.DESIGN['rows']
    with multiprocessing.get_context('fork').Pool(4)as pool:results=pool.map(one_native50,rows)
    return results

def run():
    global G
    design=json.loads((R24/'GEN/design.json').read_text());registration=OUT/'GEN/native50_registration.json'
    value=dict(source_sha256=sha(__file__),authority_sha256=sha(OUT/'authorization_updates/round25_continuation.json'),
        seed=202612052440,design_sha256=sha(R24/'GEN/design.json'),native_voxel_width_m=.05,reference_voxel_width_m=.025,
        environment_GCDF_margin_m=0.,self_ground_margin_m=.001,prior_volume_m=.05,
        preserve=['scene seeds','category counts','development10/test30 assignment','registered task-pair order','RRT2500 and layout300 budgets'],
        continuation='Reuse accepted layouts only after exact50mm certificate. Reconstruct failures/pending scenes from frozen pre-attempt RNG checkpoints; do not use any AV outcome.',
        supported_proposal_optimization_sha256=sha(WORKTREE/'experiments/viscdf_round25/generate_v1_proof_skip.py'),
        prior_overlap_shortcut='An intersecting layout already has inherited environment clearance -1, so all endpoint/proposal predicates reject it regardless of unused self/ground values. No exact distance cache, RNG draw, accepted-layout value or search budget changes.',
        before_any_GEN_task=True)
    if registration.exists():
        if json.loads(registration.read_text())!=value:raise RuntimeError('Native50 registration changed')
    else:save(registration,value)
    BASE.mkdir(exist_ok=True);module=geometry_module();G=module.Geometry()
    with multiprocessing.get_context('fork').Pool(4)as pool:checked=pool.map(certify,design['rows'])
    save(OUT/'GEN/native50_recertification.json',dict(rows=checked,registration_sha256=sha(registration)))
    del G;G=None
    results=reconstruct()
    if len(results)!=40 or not all(r.get('native50_feasible')for r in results):raise RuntimeError('Need40 native50 certificates')
    ids=prior_ids();rows=[]
    for original,scene in zip(design['rows'],results):
        if any(scene[k]!=original[k]for k in('index','seed','category','split')):raise RuntimeError('Fixed design changed')
        boxes=np.asarray([r['center_m']+r['size_m']for r in scene['obstacles']]);scene['prior_all']={str(w):{k:overlap(boxes,v,w)for k,v in ids.items()}for w in(.05,.025)}
        if scene['prior_all']['0.05']['1227']['overlap_cells']:raise RuntimeError('Native prior overlap')
        rows.append(scene)
    manifest=dict(version='v1_native50',total_seed=202612052440,scenes=rows,development=10,test=30,
        native_voxel_width_m=.05,reference_voxel_width_m=.025,loading_complete=False,test_used_for_online_tuning=False,
        native50_registration_sha256=sha(registration),original_design_sha256=sha(R24/'GEN/design.json'))
    save(BASE/'final_manifest.json',manifest);save(OUT/'GEN/final_manifest.json',manifest)
    print('GEN all40 native50 artifacts fixed; load-only verification still required',flush=True)

if __name__=='__main__':
    with allocation('Round25 continuation native50 scene certification'):run()
