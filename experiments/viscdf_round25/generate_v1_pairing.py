"""Finish v1 by feasible task/layout pairing under the unchanged fixed design.

The plan fixes total seed, category counts and split, not the original case
assignments. Preserve an original pair when its construction succeeds; on
exhaustion, visit the other30-task pool members in a seeded fixed order.
No task result or learned-model metric enters acceptance.
"""
import multiprocessing,shutil
import numpy as np
from round25_common import *
import generate_v1 as initial
from gen_prior_check import prior_ids,overlap

BASE=initial.BASE; MODULE=None; DESIGN=None; SHARED=None

def prepare():
    global MODULE,DESIGN,SHARED
    initial.prepare();MODULE=initial.MODULE
    DESIGN=json.loads((R24/'GEN/design.json').read_text())
    SHARED=BASE/'pairing_reference_paths';SHARED.mkdir(exist_ok=True)
    for source in(R24/'GEN/reference_paths').glob('*'):
        if source.suffix not in('.json','.npz'):continue
        target=SHARED/source.name
        if not target.exists():shutil.copyfile(source,target)
        if sha(target)!=sha(source):raise RuntimeError('Original reference copy changed')

def one(row):
    target=BASE/'accepted/GEN'/('%02d'%row['index']);resultfile=target/'result.json'
    if resultfile.exists():return json.loads(resultfile.read_text())
    g=MODULE.Geometry();MODULE.Geometry=lambda:g
    original_design=MODULE.design;failures=[]
    order=[int(row['case'])]+[int(c)for c in np.random.RandomState(row['seed']).permutation(30)if int(c)!=int(row['case'])]
    for ordinal,case in enumerate(order):
        if ordinal==0:
            MODULE.OUT=BASE;MODULE.design=original_design
        else:
            variant=BASE/'pairings'/('%02d_case%03d'%(row['index'],case));(variant/'GEN').mkdir(parents=True,exist_ok=True)
            design=json.loads(json.dumps(DESIGN));design['rows'][row['index']]['case']='%03d'%case
            file=variant/'GEN/design.json'
            if file.exists():
                if json.loads(file.read_text())!=design:raise RuntimeError('Case-pair design changed')
            else:save(file,design)
            reference=variant/'GEN/reference_paths'
            if not reference.exists():reference.symlink_to(SHARED,target_is_directory=True)
            MODULE.OUT=variant;MODULE.design=lambda:design['rows']
        g.environment_cache.clear();g.internal_cache.clear()
        try:MODULE.run(row['index'])
        except RuntimeError as error:
            message=str(error)
            if not any(message.startswith(s)for s in('Fixed scene seed exhausted feasibility generation','Fixed task empty-scene reference search exhausted:','Task endpoint has no1mm actual-mesh self/ground clearance:')):raise
            checkpoint=MODULE.OUT/'GEN'/('%02d'%row['index'])/'generation_progress.json'
            failures.append(dict(case='%03d'%case,message=message,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint)if checkpoint.exists()else None))
            print('V1 pair construction exhausted',row['index'],case,flush=True);continue
        source=MODULE.OUT/'GEN'/('%02d'%row['index']);result=json.loads((source/'result.json').read_text())
        if result['case']!='%03d'%case:raise RuntimeError('Accepted case differs from construction')
        boxes=np.asarray([b['center_m']+b['size_m']for b in result['obstacles']]);checks={str(w):overlap(boxes,initial.IDS,w)for w in(.025,.05)}
        if any(r['overlap_cells']for r in checks.values()):raise RuntimeError('Prior constraint violated')
        target.mkdir(parents=True,exist_ok=True)
        for name in('scene.world','feasible_path.npz'):
            dest=target/name
            if not dest.exists():shutil.copyfile(source/name,dest)
            if sha(dest)!=sha(source/name):raise RuntimeError('Accepted witness copy differs')
        result.update(version='v1',original_case=row['case'],case_pairing_ordinal=ordinal,case_pairing_failures=failures,
            source_construction_directory=str(source),pairing_generator_sha256=sha(__file__),initial_constraint_wrapper_sha256=sha(initial.__file__),
            prior_checks=checks,voxel_feasible=True,voxel_width_m=.025,voxel_GCDF_margin_m=0.,raw_mesh_margin_m=.001,
            world_file=str(target/'scene.world'),path_file=str(target/'feasible_path.npz'),loaded=False,
            total_seed_category_seed_split_preserved=True)
        save(resultfile,result);print('V1 accepted',row['index'],result['category'],'case',result['case'],'pairing',ordinal,flush=True);return result
    save(OUT/'GEN/pairing_exhausted'/('%02d.json'%row['index']),dict(row=row,order=order,failures=failures))
    raise RuntimeError('All30 seeded task pairs exhausted for scene '+str(row['index']))

def run():
    registration=OUT/'GEN/v1_task_pairing_registration.json'
    value=dict(source_sha256=sha(__file__),initial_registration_sha256=sha(OUT/'GEN/v1_registration.json'),
        original_design_sha256=sha(R24/'GEN/design.json'),total_seed=202612052440,scene_seeds_preserved=True,
        category_counts_preserved=True,development_test_split_preserved=True,
        case_order='Original case first; then other task indices in RandomState(original scene seed).permutation(30) order.',
        per_pair_layout_budget=300,per_path_RRT_budget=2500,
        reason='Original fixed-case construction exhausted layouts under added prior constraint; case assignment is not one of the plan-fixed invariants.',
        no_task_windows_used=True,all_test_checks_geometry_only=True)
    if registration.exists():
        if json.loads(registration.read_text())!=value:raise RuntimeError('Pairing registration changed')
    else:save(registration,value)
    prepare()
    with multiprocessing.get_context('fork').Pool(4)as pool:results=pool.map(one,DESIGN['rows'])
    if len(results)!=40:raise RuntimeError('Need40 accepted scenes')
    for before,after in zip(DESIGN['rows'],results):
        if any(before[k]!=after[k]for k in('index','seed','category','split')):raise RuntimeError('Plan-fixed design invariant changed')
    manifest=dict(version='v1',v0_status='invalidated_by_prior_intersections',scenes=results,total_seed=202612052440,
        original_design_sha256=sha(R24/'GEN/design.json'),pairing_registration_sha256=sha(registration),
        development=10,test=30,loading_complete=False,test_used_for_online_tuning=False,
        cases_changed=[dict(index=r['index'],old=r['original_case'],new=r['case'])for r in results if r['case']!=r['original_case']])
    save(BASE/'accepted/GEN/manifest.json',manifest);save(OUT/'GEN/final_manifest.json',manifest)
    print('V1 all40 fixed, case pairings changed',len(manifest['cases_changed']),flush=True)

if __name__=='__main__':
    with allocation('Round25 v1 seeded feasible task-layout pairing'):run()
