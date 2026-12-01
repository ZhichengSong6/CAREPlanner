"""Register and run matched-prior diagnostics without changing the 291-cell mainline."""
import argparse,fcntl,json
from pathlib import Path
from run_round8_regression import STUDY,load,save,immutable,digest
from run_round11_b import run


def prepare(root):
    out=root/STUDY/'612_round14';folder=root/'.runtime_tmp/c624_build/native_v2'
    source=load(folder/'overlay.json');old=source['old'];tree=folder/'tree'
    binaries=dict(old['binaries'])
    for name,pkg in [('confidence_map_node','care_confidence_map'),('local_sparse_scp_planner_node','egocentric_arm_planner')]:
        binary=folder/'native'/name
        binaries[f'devel/lib/{pkg}/{name}']=dict(file=str(binary),sha256=digest(binary))
    entry=dict(old,source_tree=str(tree),changed_sources={**old['changed_sources'],**source['changed']},binaries=binaries,
        c1_source_sha256=digest(tree/'src/egocentric_arm_planner/src/c1_hold_probe.hpp'))
    immutable(out/'c/native.json',entry)
    pipeline=root/'.runtime_tmp/c624_build'/old['pipeline'];pipeline.mkdir(exist_ok=True,parents=True)
    for name,target in [('tree',tree),('native',folder/'native'),('safety',Path(old['source_tree']).parent/'safety')]:
        if not (pipeline/name).exists():(pipeline/name).symlink_to(target,target_is_directory=True)
    old_rows=load(root/STUDY/'612_round13/c/preregistration.json')['rows'];rows=[]
    for repeat in (1,2,3):
        old_row=next(x for x in old_rows if x['group']=='M1' and x['repeat']==repeat)
        rows.append(dict(old_row,round=14,group='M1',series='c',diagnostic=True,
            matched_prior_file=str(out/'matched_prior_1227.json'),all_free_hints=False,request_recovery=False,
            kinematic_bounds=False,near_guard=False))
    immutable(out/'c/preregistration.json',dict(rows=rows,scope='diagnostic matched native 1227 cells; no release eligibility',
        ordered_gate='First M1 must satisfy complete hold accounting before later configurations'))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--repeat',type=int,default=1);a=p.parse_args()
    prepare(a.workspace)
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=run(a.workspace,('c','M1','014','baseline',a.repeat),study_number=14)
        print(json.dumps(result),flush=True)
