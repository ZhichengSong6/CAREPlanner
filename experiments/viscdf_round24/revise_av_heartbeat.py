"""Preserve first rehearsal evidence; revise only AV-N/AV-A source deployment.

Frozen task identities/order/seeds remain exactly as preregistered. The only
science delta is the explicit AV-N branch retaining original empty-state updates.
No successful window is overwritten, no observation completion is fabricated.
"""
import copy,json,shutil
from round24_common import *

def run():
    failed=OUT/'windows/c634rhn010e1';classification=json.loads((failed/'launch_classification.json').read_text())
    if classification['arm_count'] or classification['planner_motion_commands_after_arm']:raise RuntimeError('Cannot classify the failed rehearsal as prearm-only')
    original_manifest=OUT/'c/native_AV-N_round24.json';base=json.loads(original_manifest.read_text());oldtree=Path(base['source_tree']);newtree=TMP/'AV_heartbeat_c3/tree';rel='src/care_visibility_cdf/scripts/vbc_visibility_acquisition_impl.py'
    old=(oldtree/rel).read_text();new=(WORKTREE/rel).read_text()
    before='''        if no_search():
            return
        if not self._c47_ready:
'''
    current=(WORKTREE/rel).read_text();begin=current.index('        if no_search():',current.index('    def _maybe_generate('));finish=current.index('        if not self._c47_ready:',begin)
    after=current[begin:finish]+'        if not self._c47_ready:\n'
    if old.count(before)!=1 or old.replace(before,after)!=new:raise RuntimeError('Unexpected extra science change')
    if not newtree.exists():shutil.copytree(oldtree,newtree,symlinks=True)
    target=newtree/rel
    if target.read_text()!=new:
        if target.read_text()!=old:raise RuntimeError('Existing revision differs')
        shutil.copy2(WORKTREE/rel,target)
    manifest=copy.deepcopy(base);manifest['source_tree']=str(newtree);manifest['changed_sources'][rel]=sha(target);manifest['round24_stack']='AV_native_status_c3'
    for mode in ('AV-N','AV-A'):
        name='native_'+mode+'_heartbeat_c3.json';p=OUT/'c'/name
        if p.exists() and json.loads(p.read_text())!=manifest:raise RuntimeError('Immutable AV revision differs')
        if not p.exists():save(p,manifest)
        deploy=TMP/(mode+'_heartbeat_c3_deploy');deploy.mkdir(exist_ok=True)
        if not (deploy/'tree').exists():(deploy/'tree').symlink_to(newtree,target_is_directory=True)
        (deploy/'native').mkdir(exist_ok=True);planner=Path(manifest['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file'])
        if not (deploy/'native'/planner.name).exists():(deploy/'native'/planner.name).symlink_to(planner)
    registration=json.loads((OUT/'windows/preregistration_c2.json').read_text());revision=copy.deepcopy(registration)
    for row in revision['rows']:
        mode=row['report_stack']
        if mode not in ('AV-N','AV-A'):continue
        row['native_record']='native_'+mode+'_heartbeat_c3.json';row['runtime_build_dir']=str(TMP/(mode+'_heartbeat_c3_deploy'))
    path=OUT/'windows/deployment_registration_heartbeat_c3.json'
    if path.exists() and json.loads(path.read_text())!=revision:raise RuntimeError('Frozen deployment revision changed')
    if not path.exists():save(path,revision)
    save(OUT/'windows/active_deployment_registration.json',dict(file=str(path),sha256=sha(path),original_registration_sha256=sha(OUT/'windows/preregistration_c2.json'),only_changed_fields=['runtime_build_dir','native_record'],all_task_identities_unchanged=True))
    save(OUT/'DA/AVN_heartbeat_c3.json',dict(qualified=True,file=rel,before_sha256=sha(oldtree/rel),after_sha256=sha(newtree/rel),control='CARE_AV_NO_VIEW_SEARCH',change='Retain original publishers and visibility-check rate, empty schedule; no search and acquisition_complete remains false even when a raw blocker starts an episode.',off_branch_byte_identical=True,completion='Explicitly false in AV-N; no unknown region is falsely declared seen, including after raw blocker callbacks.',observation_target_publications='Empty original schedule has no q target publication',failed_rehearsal=classification['tag'],failed_arm_count=0,failed_motion_count=0))
    print('AV heartbeat revision enrolled; original task list/build/failed rehearsal preserved')

if __name__=='__main__':run()
