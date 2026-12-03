"""Isolated native R19 build; historical L and calibration executables stay immutable."""
import argparse,copy,os,shutil
from pathlib import Path
from round21_protocol import stage,W
from round11_sources import copy_tree
from run_round8_regression import STUDY,load,save,digest
import round11_build as b
b.TARGETS['cpp_forbidden_voxel_gpu_shadow_node']='care_collision_cdf'
FILES=['src/care_confidence_map/include/care_confidence_map/anti_trap.hpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/numerical_box_recovery.hpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/kinematic_feasible_bounds.hpp',
 'src/care_visibility_cdf/scripts/global_view_search.py',
 'src/egocentric_arm_planner/scripts/unified_margin.py',
 'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py',
 'src/care_confidence_map/config/brake_start_envelope_r1.json',
 'src/care_confidence_map/include/care_confidence_map/unified_margin.hpp',
 'src/care_confidence_map/include/care_confidence_map/unified_reference_audit.hpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp',
 'src/egocentric_arm_planner/src/primitive_observation_guard.cpp',
 'scripts/ray_prediction.py',
 'src/care_visibility_cdf/scripts/lv2_repair.py',
 'src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py',
 'src/care_visibility_cdf/scripts/vbc_deadline_waypoint_rolling_impl.py',
 'src/care_visibility_cdf/scripts/vbc_multi_deadline_obligation_impl.py',
 'src/care_visibility_cdf/scripts/vbc_visibility_acquisition_impl.py',
 'src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py',
 'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/liveness_task_policy.hpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/monitor_start_refusal.hpp',
 'src/care_confidence_map/include/care_confidence_map/tracking_evidence_grid.hpp',
 'src/care_confidence_map/include/care_confidence_map/snapshot_version.hpp',
 'src/care_confidence_map/src/confidence_map_node.cpp',
 'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp',
 'src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp',
 'src/egocentric_arm_planner/src/trajectory_execution_manager.cpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/trajectory_execution_manager.hpp']
TARGETS=[b.PLANNER,b.MAP,b.VBC,b.TRACK,'cpp_forbidden_voxel_gpu_shadow_node']

def atomic_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);tmp=Path(str(dst)+'.r20copy');shutil.copy2(src,tmp);os.replace(tmp,dst)

def prepare(root):
    out=stage(root);folder=root/'.runtime_tmp/c631_build/LV4';base=root/'.runtime_tmp/c630_build/LV3_safe';tree=folder/'tree'
    hashes={p:digest(W/p) for p in FILES}
    receipt=folder/'registration.json'
    if receipt.exists() and load(receipt)['files']==hashes:return folder
    if any(r.get('armed') and not r.get('registered',{}).get('smoke_sim_s') and r.get('registered',{}).get('pipeline')=='LV2' for p in out.glob('*/attempts/*.json') for r in load(p)):
        raise ValueError('Native R21 cohort frozen after its first armed exposure')
    folder.mkdir(parents=True,exist_ok=True)
    if not tree.exists():copy_tree(base/'tree',tree)
    if not (folder/'compile_headers').exists():shutil.copytree(root/'.runtime_tmp/c630_build/LV3/compile_headers',folder/'compile_headers',symlinks=True)
    for p in FILES:atomic_copy(W/p,tree/p)
    atomic_copy(W/'src/egocentric_arm_planner/include/egocentric_arm_planner/monitor_start_refusal.hpp',folder/'compile_headers/egocentric_arm_planner/monitor_start_refusal.hpp')
    atomic_copy(W/'src/egocentric_arm_planner/include/egocentric_arm_planner/trajectory_execution_manager.hpp',folder/'compile_headers/egocentric_arm_planner/trajectory_execution_manager.hpp')
    atomic_copy(W/'src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp',folder/'compile_headers/egocentric_arm_planner/primitive_observation_guard.hpp')
    atomic_copy(W/'src/egocentric_arm_planner/include/egocentric_arm_planner/numerical_box_recovery.hpp',folder/'compile_headers/egocentric_arm_planner/numerical_box_recovery.hpp')
    atomic_copy(W/'src/egocentric_arm_planner/include/egocentric_arm_planner/kinematic_feasible_bounds.hpp',folder/'compile_headers/egocentric_arm_planner/kinematic_feasible_bounds.hpp')
    previous=load(receipt)['files'] if receipt.exists() else {}
    native_changed=any(previous.get(p)!=h and Path(p).suffix in ('.cpp','.h','.hpp','.inc') for p,h in hashes.items())
    if native_changed:
        changed_native={p for p,h in hashes.items() if previous.get(p)!=h and Path(p).suffix in ('.cpp','.h','.hpp','.inc')}
        planner_only={'src/egocentric_arm_planner/include/egocentric_arm_planner/numerical_box_recovery.hpp','src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
          'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
          'src/egocentric_arm_planner/include/egocentric_arm_planner/liveness_task_policy.hpp',
          'src/egocentric_arm_planner/include/egocentric_arm_planner/monitor_start_refusal.hpp'}
        # Frozen cohorts reuse map/fusion objects. Never overwrite an unrelated
        # registered executable when only planner-private code changed.
        affected=[b.PLANNER] if changed_native<=planner_only else TARGETS
        for name in affected:
            meta=folder/'native'/(name+'.json')
            if meta.exists():meta.unlink()
    save(receipt,dict(baseline='e850a4e',files=hashes,source_tree=str(tree)))
    return folder

def run(root,target):
    folder=prepare(root);meta=b.compile_target(root,folder,target);out=stage(root)
    print(target,meta['sha256'],flush=True)
    if not all((folder/'native'/(n+'.json')).exists() for n in TARGETS):return
    native=copy.deepcopy(load(root/STUDY/'612_round20/c/native_safe.json'))
    native.update(pipeline='LV2',source_tree=str(folder/'tree'),tracking_base_tree=str(folder/'tree'))
    native['changed_sources'].update(load(folder/'registration.json')['files'])
    native['round16_f_sources']=list(dict.fromkeys(native['round16_f_sources']+FILES))
    for n in TARGETS:
        item=load(folder/'native'/(n+'.json'));native['binaries']['devel/lib/'+b.TARGETS[n]+'/'+n]=dict(file=str(folder/'native'/n),sha256=item['sha256'])
    if not (folder/'tree/round3_sources.json').exists():atomic_copy(root/'.runtime_tmp/c629_build/LV2/tree/round3_sources.json',folder/'tree/round3_sources.json')
    manifest=load(folder/'tree/round3_sources.json');manifest['files'].update(native['changed_sources']);manifest['native_sha256']=digest(folder/'native'/b.PLANNER);save(folder/'tree/round3_sources.json',manifest)
    safety=folder/'safety';safety.mkdir(exist_ok=True);old=load(root/'.runtime_tmp/c629_build/LV2/safety/build.json');old['sources'].update(native['changed_sources'])
    for n in old['binaries']:
        file=safety/n
        if file.exists() or file.is_symlink():file.unlink()
        file.symlink_to(folder/'native'/n);old['binaries'][n]=digest(folder/'native'/n)
    save(safety/'build.json',old);native['C4_compiler_header_overrides']={}
    save(out/'c/native.json',native)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--target',choices=TARGETS);a=p.parse_args()
    for target in ([a.target] if a.target else TARGETS):run(a.workspace,target)
