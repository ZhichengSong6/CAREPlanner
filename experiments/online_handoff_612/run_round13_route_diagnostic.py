"""One empty-world diagnostic for all-free hints and acknowledged demand recovery."""
import fcntl,json
from pathlib import Path
import shutil
from run_round11_b import run
from run_round8_regression import STUDY,load,save,immutable,digest


def ensure_native(record,root):
    folder=Path(record['source_tree']).parent/'native'
    if folder.is_symlink():folder.unlink()
    folder.mkdir(exist_ok=True)
    for rel,item in record['binaries'].items():
        target=folder/Path(rel).name
        source=Path(item['file'])
        if target.is_symlink():
            if target.resolve()==source.resolve():continue
            target.unlink()
        if not target.exists():target.symlink_to(source)
        if digest(target)!=item['sha256']:raise ValueError('Native staging mismatch '+rel)


def prepare(root,checkout):
    directory=root/STUDY/'612_round13'
    record=directory/'c/native_route_diagnostic.json'
    if record.exists():
        ensure_native(load(record),root)
        return
    baseline=load(directory/'c/native.json')
    name='G2_H1_cap_Cr_route_diagnostic'
    folder=root/'.runtime_tmp/c623_build'/name
    tree=folder/'tree'
    shutil.copytree(baseline['source_tree'],tree,symlinks=True)
    for side in ('native','safety'):
        (folder/side).symlink_to(Path(baseline['source_tree']).parent/side,target_is_directory=True)
    files=('src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
           'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
           'src/egocentric_arm_planner/include/egocentric_arm_planner/qp_primal_feasibility.hpp',
           'src/egocentric_arm_planner/include/egocentric_arm_planner/oracle_step.hpp',
           'src/egocentric_arm_planner/scripts/request_invariant_node.py',
           'src/care_visibility_cdf/scripts/live_tof_route.py','scripts/ray_evidence.py')
    changes={}
    for rel in files:
        target=tree/rel
        if target.is_symlink():target.unlink()
        shutil.copy2(checkout/rel,target);changes[rel]=digest(target)
    meta=load(root/'.runtime_tmp/c623_guard_final/native/local_sparse_scp_planner_node.json')
    if any(digest(checkout/rel)!=sha for rel,sha in meta['sources'].items()):
        raise ValueError('Planner source differs from production compile')
    binaries=dict(baseline['binaries'])
    key='devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node'
    binary=root/'.runtime_tmp/c623_guard_final/native/local_sparse_scp_planner_node'
    if digest(binary)!=meta['sha256']:raise ValueError('Planner executable differs')
    binaries[key]=dict(file=str(binary),sha256=meta['sha256'])
    manifest=load(tree/'round3_sources.json')
    save(tree/'round3_sources.json',dict(manifest,files={**manifest['files'],**changes},
         additional_files=sorted(set(manifest['additional_files'])|set(changes)),native_sha256=meta['sha256']))
    immutable(record,dict(baseline,pipeline=name,source_tree=str(tree),binaries=binaries,
              changed_sources={**baseline['changed_sources'],**changes},
              round12_perception_sources=sorted(set(baseline['round12_perception_sources'])|set(changes))))
    first=next(r for r in load(directory/'c/preregistration.json')['rows'] if r['group']=='M0L' and r['repeat']==1)
    row=dict(first,series='route_diagnostic',group='Cdiag',pipeline=name,
             all_free_hints=True,request_recovery=True,native_record=record.name)
    immutable(directory/'route_diagnostic/preregistration.json',dict(rows=[row],scope='empty-world diagnostic only; G disabled, ineligible for H2 release'))
    ensure_native(load(record),root)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path)
    a=p.parse_args();prepare(a.workspace,Path(__file__).resolve().parents[2])
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        row=run(a.workspace,('route_diagnostic','Cdiag','014','baseline',1),study_number=13)
        print(json.dumps({k:row.get(k) for k in ('tag','valid','reason','rtf','strict_success','final_position_error_m')}),flush=True)
