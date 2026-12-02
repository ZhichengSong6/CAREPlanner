"""One frozen executable deployment for all Round17 cohorts, before any task window."""
import argparse
import copy
import shutil
import subprocess
from pathlib import Path
import round11_build as build
from round11_sources import copy_tree
from round16_resume_build import ALL
from round17_protocol import W, stage, enroll, sha
from run_round8_regression import STUDY, load, save
from project_storage_budget import record

CHANGED = ['src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
           'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp']
ADDED = ['src/egocentric_arm_planner/include/egocentric_arm_planner/hold_reentry.hpp',
         'src/care_visibility_cdf/scripts/route_provenance.py',
         'src/care_visibility_cdf/scripts/measured_task_route.py']


def run(root, targets):
    out = enroll(root)
    folder = root / '.runtime_tmp/c627_build/F17'
    tree = folder / 'tree'
    base_folder = root / '.runtime_tmp/c626_resume/G2_Round16_F_resume'
    base = load(root / STUDY / '612_round16/c/native_resume.json')
    record(root, reserve=2_000_000_000, label='round17_native_build')
    patch = subprocess.check_output(['git','diff','f151f35','--',*CHANGED],cwd=W)
    patchsha=__import__('hashlib').sha256(patch).hexdigest()
    registered=load(folder/'source_registration.json') if (folder/'source_registration.json').exists() else {}
    refresh=registered.get('patch_sha256')!=patchsha
    if refresh and (out/'windows/preregistration.json').exists():
        raise ValueError('Code cannot change after window enrollment; start a new declared build cohort')
    if not tree.exists() or refresh:
        if not tree.exists():copy_tree(base_folder / 'tree', tree)
        if (base_folder / 'compile_headers').exists() and not (folder/'compile_headers').exists():
            shutil.copytree(base_folder / 'compile_headers', folder / 'compile_headers')
        for rel in CHANGED:
            dst=tree/rel
            if dst.is_symlink():dst.unlink()
            shutil.copy2(base_folder/'tree'/rel,dst)
        if refresh:
            # No task exposure yet. Invalidate the superseded compiler receipt,
            # not a calibration/raw-data file or the shared tracker executable.
            (folder/'native'/(build.PLANNER+'.json')).unlink(missing_ok=True)
        subprocess.run(['patch','--batch','--fuzz=0','-p1'],input=patch,cwd=tree,check=True)
        for rel in ADDED:
            dst=tree/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.is_symlink():dst.unlink()
            shutil.copy2(W/rel,dst)
        save(folder/'source_registration.json',dict(baseline='f151f35',
             patch_sha256=patchsha,
             changed={r:sha(tree/r) for r in CHANGED+ADDED}))
    if not (tree/'round3_sources.json').exists():
        shutil.copy2(base_folder/'tree/round3_sources.json',tree/'round3_sources.json')
    build.TARGETS['tof_fusion_self_filter_node']=build.CMAP
    build.TARGETS['cpp_forbidden_voxel_gpu_shadow_node']='care_collision_cdf'
    native=copy.deepcopy(load(out/'build/native.json') if (out/'build/native.json').exists() else base)
    native.update(pipeline='F17',source_tree=str(tree),tracking_base_tree=str(tree))
    native['round16_f_sources']=list(dict.fromkeys([*native['round16_f_sources'],*CHANGED,*ADDED]))
    for name in targets:
        if name==build.TRACK:
            # Calibration and task execution must use the *same executable*,
            # not two newly linked copies of equal source with different IDs.
            source=base_folder/'native'/name;dst=folder/'native'/name
            for rel in ('src/egocentric_arm_planner/src/trajectory_execution_manager.cpp',):
                if sha(tree/rel)!=sha(base_folder/'tree'/rel):raise ValueError('Tracker source differs')
            include='compile_headers/egocentric_arm_planner/trajectory_execution_manager.hpp'
            if sha(folder/include)!=sha(base_folder/include):raise ValueError('Tracker compiler header differs')
            if dst.is_file() and sha(dst)!=sha(source):dst.unlink()
            if not dst.exists():shutil.copy2(source,dst)
            meta=dict(load(base_folder/'native'/(name+'.json')),sha256=sha(source),
                      reused_calibration_executable=True,source_executable=str(source))
            save(folder/'native'/(name+'.json'),meta)
        else:
            meta=build.compile_target(root,folder,name)
        rel='devel/lib/'+build.TARGETS[name]+'/'+name
        native['binaries'][rel]=dict(file=str(folder/'native'/name),sha256=meta['sha256'])
        print(name,meta['sha256'],flush=True)
    native['changed_sources'].update({r:sha(tree/r) for r in CHANGED+ADDED})
    save(out/'build/native.json',native)
    if all((folder/'native'/n).is_file() for n in ALL):
        safety=folder/'safety';safety.mkdir(exist_ok=True)
        for name in (build.MAP,build.VBC,build.TRACK):
            p=safety/name
            if not p.exists():p.symlink_to(folder/'native'/name)
        save(safety/'build.json',dict(binaries={n:sha(folder/'native'/n) for n in (build.MAP,build.VBC,build.TRACK)},
             sources={r:sha(tree/r) for r in native['changed_sources']},scope='Single R17 build, all sources frozen before tasks'))
        manifest=load(tree/'round3_sources.json');manifest['files'].update(native['changed_sources'])
        manifest['native_sha256']=sha(folder/'native'/build.PLANNER);save(tree/'round3_sources.json',manifest)
        save(out/'build/freeze.json',dict(binaries={n:sha(folder/'native'/n) for n in ALL},
             sources={r:sha(tree/r) for r in manifest['files'] if (tree/r).is_file()},
             git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=W,text=True).strip(),
             mutable_during_tasks=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path)
    p.add_argument('--target',choices=ALL,action='append');a=p.parse_args();run(a.workspace,a.target or ALL)
