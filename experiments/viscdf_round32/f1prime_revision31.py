"""One authorized F1-prime iteration, bound exclusively to dev-A feedback."""
import copy,difflib,shutil
from common31 import *
HERE=Path(__file__).resolve().parent
REL='src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py'

def run():
    previous=OUT/'c/native_F1_pyfix_scope2.json';old=json.loads(previous.read_text());source=Path(old['source_tree'])
    overlay=HERE/'F1_source';changed={str(p.relative_to(overlay)):sha(p)for p in overlay.rglob('*')if p.is_file()and'__pycache__'not in p.parts and sha(p)!=sha(source/p.relative_to(overlay))}
    assert set(changed)=={REL},changed
    before=(source/REL).read_text();after=(overlay/REL).read_text()
    old_clause="fields.get('event')=='repair_candidate_replacement_exhausted_hold'"
    new_clause="fields.get('event')in('repair_candidate_replacement_exhausted_hold',\n                    'repair_qp_candidate_exhausted_hold')"
    assert before.count(old_clause)==1 and before.replace(old_clause,new_clause)==after
    proofs=[json.loads((OUT/'F1prime/checks'/('feedback_replay_'+label+'.json')).read_text())for label in('project','worktree')]
    assert {p['cwd']for p in proofs}=={str(ROOT),str(WORKTREE)}
    assert all(p['qualified']and p['candidate_sha256']==sha(overlay/REL)and p['negative_cases']==25 for p in proofs)
    destination=TMP/'F1prime/tree';native=TMP/'F1prime/native';manifest=OUT/'c/native_F1prime_scope2.json'
    assert not manifest.exists(),'The single iteration is immutable once enrolled'
    shutil.copytree(source,destination,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(overlay/REL,destination/REL)
    current=copy.deepcopy(old);current['source_tree']=str(destination)
    for rel,h in current['changed_sources'].items():
        assert sha(source/rel)==h
        current['changed_sources'][rel]=sha(destination/rel)
        assert rel==REL or current['changed_sources'][rel]==h
    native.mkdir(parents=True,exist_ok=True)
    for row in current['binaries'].values():
        assert sha(row['file'])==row['sha256']
        if Path(row['file']).name=='local_sparse_scp_planner_node':
            target=native/'local_sparse_scp_planner_node';shutil.copy2(row['file'],target);assert sha(target)==row['sha256'];row['file']=str(target)
    current.update(round31_variant='F1prime',F1_previous_manifest_sha256=sha(previous),F1prime_iteration=1,F1prime_only_devA=True)
    save(manifest,current)
    for original,new in [('F1_SMOKE','F1_PRIME_SMOKE'),('F1_REHEARSAL','F1_PRIME_REHEARSAL'),('F1_DEV','F1_PRIME_DEV')]:
        plans=copy.deepcopy(json.loads((OUT/'enrollments'/(original+'.json')).read_text())['plans'])
        for p in plans:
            assert p['user_stack']=='F1'and p['f1_features']
            p.update(group='p'+p['group'],native_record=manifest.name,runtime_build_dir=str(TMP/'F1prime'),f1_generation='F1prime')
        save(OUT/'enrollments'/(new+'.json'),dict(round=31,tests_forbidden=True,model='V1',plans=plans))
        from register_windows import register
        register(new)
    archive=OUT/'F1prime/original_F1_gate_archive';archive.mkdir(parents=True,exist_ok=True)
    kept=[]
    for path in [OUT/'F1/active_build.json',OUT/'F1/scientific_identity.json',OUT/'F1/deployment_qualified.json',OUT/'qualification/RH_F1.json',*sorted((OUT/'F1/SMOKE').glob('*.json'))]:
        target=archive/path.relative_to(OUT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target);assert sha(path)==sha(target)
        kept.append(dict(original=str(path),preserved=str(target),sha256=sha(target)))
    save(archive/'manifest.json',dict(files=kept,wall_ns=time.time_ns()))
    save(OUT/'F1prime/source_delta.json',dict(previous_manifest_sha256=sha(previous),new_manifest_sha256=sha(manifest),changed_files=changed,diff=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True))),all_CXX_bytes_unchanged=True,only_devA_evidence=True,devB_or_test_details_used=False,evidence=str(OUT/'F1prime/diagnostic_devA.json'),frozen_before_devB_evaluation=True,wall_ns=time.time_ns()))
    save(OUT/'F1/active_build.json',dict(manifest=str(manifest),sha256=sha(manifest),runtime_build_dir=str(TMP/'F1prime'),generation='F1prime'))
    identity=json.loads((archive/'F1/scientific_identity.json').read_text());identity.update(native_manifest_sha256=sha(manifest),native_manifest=str(manifest),iteration='F1prime',one_authorized_devA_iteration=True)
    save(OUT/'F1/scientific_identity.json',identity)
    append(OUT/'DR/decisions.jsonl',dict(wall_ns=time.time_ns(),decision='Freeze sole F1prime before any devB result inspection',native_manifest_sha256=sha(manifest),category='e: bounded recovery event binding',no_other_planning_change=True,all_F1_final_guards_preserved=True))
    print('F1PRIME_FROZEN',sha(manifest),flush=True)
if __name__=='__main__':run()
