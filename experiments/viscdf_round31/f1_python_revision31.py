"""Preserve the unqualified first F1 build, register a Python-only queue fix."""
import copy,shutil
from common31 import *
HERE=Path(__file__).resolve().parent

def run():
    old_path=OUT/'c/native_F1_scope2.json';old=json.loads(old_path.read_text());source=Path(old['source_tree']);destination=TMP/'F1pyfix/tree'
    allowed={'src/care_visibility_cdf/scripts/f1_obstacle_observation.py','src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py'}
    revised={}
    for p in(HERE/'F1_source').rglob('*'):
        if p.is_file()and'__pycache__'not in p.parts:
            rel=p.relative_to(HERE/'F1_source').as_posix()
            if sha(p)!=sha(source/rel):revised[rel]=sha(p)
    assert set(revised)==allowed,'Only the diagnosed pending-queue fix may enter this revision'
    if not destination.exists():shutil.copytree(source,destination,ignore=shutil.ignore_patterns('__pycache__'))
    for rel in allowed:shutil.copyfile(HERE/'F1_source'/rel,destination/rel)
    native=TMP/'F1pyfix/native';native.mkdir(parents=True,exist_ok=True)
    current=copy.deepcopy(old);current['source_tree']=str(destination)
    for rel in current['changed_sources']:current['changed_sources'][rel]=sha(destination/rel)
    for r in current['binaries'].values():
        if Path(r['file']).name=='local_sparse_scp_planner_node':
            target=native/'local_sparse_scp_planner_node'
            if not target.exists():shutil.copy2(r['file'],target)
            assert sha(target)==r['sha256'];r['file']=str(target)
    current.update(round31_variant='F1_python_queue_fix',F1_previous_manifest_sha256=sha(old_path),F1_python_only_fix=True)
    manifest=OUT/'c/native_F1_pyfix_scope2.json'
    if manifest.exists():assert json.loads(manifest.read_text())==current
    else:save(manifest,current)
    for cohort in('F1_SMOKE','F1_REHEARSAL','F1_DEV'):
        original=OUT/'windows'/('preregistration_'+cohort+'.json');rows=copy.deepcopy(json.loads(original.read_text()))
        for row in rows['rows']:row.update(runtime_build_dir=str(TMP/'F1pyfix'),native_record=manifest.name)
        target=OUT/'enrollments'/(cohort+'_python_fix.json')
        if target.exists():assert json.loads(target.read_text())==rows
        else:save(target,rows)
        save(OUT/'windows'/('active_deployment_'+cohort+'.json'),dict(file=str(target),sha256=sha(target),reason='Pre-formal Python queue race fix; scenario/configuration unchanged'))
    identity=OUT/'F1/scientific_identity.json';prior=OUT/'F1/scientific_identity_initial.json'
    if not prior.exists():shutil.copyfile(identity,prior)
    value=json.loads(prior.read_text());value.update(native_manifest_sha256=sha(manifest),native_manifest=str(manifest),previous_scientific_identity_sha256=sha(prior),python_queue_fix=True)
    save(identity,value);save(OUT/'F1/active_build.json',dict(manifest=str(manifest),sha256=sha(manifest),runtime_build_dir=str(TMP/'F1pyfix')))
    proof=dict(qualified_offline_only=True,wall_ns=time.time_ns(),previous_manifest=str(old_path),previous_manifest_sha256=sha(old_path),new_manifest=str(manifest),new_manifest_sha256=sha(manifest),changed_python_files=revised,all_CXX_binary_bytes_unchanged=True,old_source_tree_preserved=True,no_formal_F1_window_has_run=True,reason='Advisory must not overwrite an already pending native UNKNOWN observation; atomic admission under the original callback lock')
    save(OUT/'DR/F1_python_queue_revision.json',proof);print('F1_PYTHON_ONLY_REVISION_REGISTERED',sha(manifest),flush=True)
if __name__=='__main__':run()
