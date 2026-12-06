"""One immutable production build for the three independent AV ablations."""
import copy,shutil,subprocess
from runtime_common import *

def run():
    basefile=OUT/'c/native_F0L_round25.json';base=json.loads(basefile.read_text())
    auditfile=OUT/'DA/round25_supplement.json';audit=json.loads(auditfile.read_text())
    smoke=OUT/'checks/AVX_scope.json';test=json.loads(smoke.read_text());vc=OUT/'VC/inventory.json'
    if not audit['qualified']or not test['passed']or not vc.exists():raise RuntimeError('Complete VC/DA/scope test first')
    tree=TMP/'AVX_final/tree'
    if tree.exists():raise RuntimeError('Never mutate enrolled AVX tree')
    tree.parent.mkdir();subprocess.run(['cp','-al',base['source_tree'],str(tree)],check=True)
    value=copy.deepcopy(base);value.update(source_tree=str(tree),round25_stack='AVX_independent_selection_guidance',
        parent_F0L_manifest_sha256=sha(basefile),AVX_audit_sha256=sha(auditfile),AVX_smoke_sha256=sha(smoke),VC_sha256=sha(vc),revision='continuation_scope_v2')
    for r in audit['files']:
        rel=r['file'];src=WORKTREE/rel;dst=tree/rel
        if sha(src)!=r['sha256']:raise RuntimeError('Science source changed after audit')
        old=subprocess.run(['git','show',audit['base_commit']+':'+rel],cwd=WORKTREE,capture_output=True).stdout
        if dst.exists()and hashlib.sha256(old).hexdigest()!=sha(dst):raise RuntimeError('Inherited source differs from audited baseline '+rel)
        temp=dst.with_name(dst.name+'.new');shutil.copyfile(src,temp);os.replace(temp,dst)
        value['changed_sources'][rel]=sha(src)
    for rel,wanted in value['changed_sources'].items():
        if sha(tree/rel)!=wanted:raise RuntimeError('Enrolled source differs '+rel)
    native=tree.parent/'native';native.mkdir();planner=Path(value['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file']);(native/planner.name).symlink_to(planner)
    logging_only=copy.deepcopy(value);logging_only['mode']='F0L';logging_only['ablation_switches']='All off; passive caller-role logs only'
    save(OUT/'c/native_F0L_scope2.json',logging_only)
    from register_windows import register,registration_file
    for cohort,mode in [('AVR_A','AV-R'),('AVG','AV-G'),('AVRG','AV-RG')]:
        path=OUT/'c'/('native_'+mode+'_scope2.json');enrolled=copy.deepcopy(value);enrolled['mode']=mode;save(path,enrolled)
        rows=register(cohort);reg=json.loads(registration_file(cohort).read_text());deploy=copy.deepcopy(reg)
        for row in deploy['rows']:row.update(runtime_build_dir=str(tree.parent),native_record=path.name)
        file=OUT/'windows'/('deployment_'+cohort+'_scope2.json');save(file,deploy)
        save(OUT/'windows'/('active_deployment_'+cohort+'.json'),dict(file=str(file),sha256=sha(file),scope='Same immutable tasks, explicit user-authorized scope2 source build'))
    save(OUT/'qualification/AVX_SEMANTICS.json',dict(qualified=True,audit_sha256=sha(auditfile),smoke_sha256=sha(smoke),VC_sha256=sha(vc),
        shared_V1_for_unchanged_consumers=True,random_selection_zero_VisCDF_queries=True,geometry_uses_existing_F0_fallback=True,
        safety_signoff_native_sources_unchanged=True,no_component_release=True))
    print('Shared final AVX build enrolled for AV-R, AV-G, AV-RG',flush=True)

if __name__=='__main__':run()
