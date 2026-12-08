"""Validate the frozen40 artifact bindings before any scene/task loading."""
from collections import Counter
from xml.etree import ElementTree as ET
import numpy as np
from round25_common import *
from gen_prior_check import overlap,prior_ids

def loading_matches(data,receipt,manifest_sha256):
    if receipt.get('manifest_sha256')!=manifest_sha256 or receipt.get('frozen_manifest_unchanged')is not True:return False
    if not receipt.get('qualified')or not receipt.get('no_robot_or_motion_controller_created'):return False
    rows=receipt.get('rows',[]);scenes=data['scenes']
    if len(rows)!=40 or len(scenes)!=40 or len({r['index']for r in rows})!=40:return False
    by={r['index']:r for r in rows}
    for scene in scenes:
        r=by.get(scene['index'])
        if r is None or any(r.get(k)!=scene[k]for k in('seed','scene_sha256')):return False
        if not r.get('loaded')or not r.get('paused')or r.get('benchmark_arm_messages')!=0 or r.get('planner_motion_commands')!=0:return False
    return True

def run():
    save(OUT/'qualification/GEN_C.json',dict(qualified=False,reason='Current40-scene artifact/loading verification in progress'))
    path=OUT/'GEN/final_manifest.json';data=json.loads(path.read_text());old=json.loads((R24/'GEN/design.json').read_text())['rows'];rows=[]
    if len(data['scenes'])!=40:raise RuntimeError('Need all40 before any task')
    if data.get('native_voxel_width_m')!=.05:raise RuntimeError('Continuation requires native50mm feasibility')
    for scene,original in zip(data['scenes'],old):
        if any(scene[k]!=original[k]for k in('index','seed','category','split')):raise RuntimeError('Fixed design changed')
        world=Path(scene['world_file']);trajectory=Path(scene['path_file'])
        if sha(world)!=scene['scene_sha256']or sha(trajectory)!=scene['path_sha256']:raise RuntimeError('Scene/path byte identity changed')
        boxes=np.asarray([r['center_m']+r['size_m']for r in scene['obstacles']]);checks={str(w):{k:overlap(boxes,ids,w)for k,ids in prior_ids().items()}for w in(.025,.05)}
        if any(checks[str(w)]['1227']['overlap_cells']for w in(.025,.05)):raise RuntimeError('Prior overlap in final scene')
        models=ET.parse(world).findall('world/model')
        if len(models)!=len(boxes):raise RuntimeError('SDF obstacle count differs')
        for i,(model,box)in enumerate(zip(models,boxes)):
            pose=np.fromstring(model.findtext('pose'),sep=' ');size=np.fromstring(model.findtext('link/collision/geometry/box/size'),sep=' ')
            if model.get('name')!='generated_box_%02d'%i or not np.array_equal(np.r_[pose[:3],size],box)or np.any(pose[3:])or model.findtext('static')!='true':raise RuntimeError('Exact static box binding differs')
        with np.load(trajectory)as z:
            if not np.isfinite(z['q']).all()or not np.array_equal(z['boxes'],boxes)or not np.array_equal(z['q'][0],z['q0'])or not np.array_equal(z['q'][-1],z['qgoal']):raise RuntimeError('Path input/endpoint differs')
        if min(scene['whole_arm_endpoint_clearance_lower_bound_m'])<.05 or not scene['voxel_feasible']or not scene['feasible']:raise RuntimeError('Feasibility/endpoint condition not passed')
        native=Path(scene['native50_path_file'])
        if not scene.get('native50_feasible')or sha(native)!=scene['native50_path_sha256']:raise RuntimeError('Native50 witness missing or changed')
        with np.load(native)as z:
            if not np.isfinite(z['q']).all():raise RuntimeError('Invalid native50 path')
        rows.append(dict(index=scene['index'],case=scene['case'],category=scene['category'],split=scene['split'],scene_sha256=sha(world),path_sha256=sha(trajectory),native50_path_sha256=sha(native),prior=checks,voxel_feasible=True,native50_feasible=True,raw_mesh_feasible=True,endpoint_clearance_m=scene['whole_arm_endpoint_clearance_lower_bound_m']))
    if Counter(r['category']for r in rows)!=Counter(r['category']for r in old)or Counter(r['split']for r in rows)!={'development':10,'test':30}:raise RuntimeError('Counts changed')
    save(OUT/'GEN/final_checks.json',dict(qualified=True,manifest_sha256=sha(path),rows=rows,
        continuous_path_certificate='Registered raw-mesh1mm / exact50mm occupied-cube-union0mm continuous edge proofs;25mm witness retained as reference. This artifact check verifies bindings; does not substitute a sampled endpoint test for its continuous edge proof.',
        mapper_native_resolution_m=.05,diagnostic_voxel_width_m=.025,test_runtime_results_used=False))
    loading=OUT/'GEN/loading.json';loaded=False
    if loading.exists():
        loaded=loading_matches(data,json.loads(loading.read_text()),sha(path))
        if not loaded:raise RuntimeError('Load-only receipts do not bind all40 current scene identities')
    save(OUT/'qualification/GEN_C.json',dict(qualified=True,artifact_check_sha256=sha(OUT/'GEN/final_checks.json'),
        original_design_sha256=sha(R24/'GEN/design.json'),scene_count=40,prior_overlap_count=0,voxel_feasible=40,native50_feasible=40,load_only_check_still_required=True))
    if loaded:
        q=json.loads((OUT/'qualification/GEN_C.json').read_text());q.update(load_only_check_still_required=False,loading_sha256=sha(loading));save(OUT/'qualification/GEN_C.json',q)
    print('Final GEN40 artifact and prior bindings verified',flush=True)

if __name__=='__main__':run()
