"""Run registered Round 13 diagnostic inputs with the existing audited runner."""
import fcntl
import json
from pathlib import Path
import shutil

from run_round11_b import run
from run_round8_regression import STUDY,load,save,digest,immutable


def prepare(workspace,checkout):
    old=load(workspace/STUDY/'612_round12/c/native.json')
    folder=workspace/'.runtime_tmp/c623_build'/old['pipeline']
    tree=folder/'tree'
    out=workspace/STUDY/'612_round13/c'
    out.mkdir(exist_ok=True,parents=True)
    if (out/'native.json').exists():return
    shutil.copytree(old['source_tree'],tree,symlinks=True)
    for kind in ('native','safety'):
        (folder/kind).symlink_to(Path(old['source_tree']).parent/kind,target_is_directory=True)
    changes={}
    for rel in ('src/care_visibility_cdf/scripts/live_tof_route.py','src/care_visibility_cdf/scripts/measured_task_route.py',
                'src/care_visibility_cdf/scripts/paired_view.py','src/care_visibility_cdf/scripts/route_diagnostics.py',
                'scripts/ray_evidence.py'):
        target=tree/rel
        if target.is_symlink():target.unlink()
        shutil.copy2(checkout/rel,target)
        changes[rel]=digest(target)
    manifest=load(tree/'round3_sources.json')
    save(tree/'round3_sources.json',dict(manifest,files={**manifest['files'],**changes},
        additional_files=sorted(set(manifest['additional_files'])|set(changes))))
    immutable(out/'native.json',dict(old,source_tree=str(tree),changed_sources={**old['changed_sources'],**changes},
        round12_perception_sources=sorted(set(old['round12_perception_sources'])|set(changes))))
    prior=load(workspace/STUDY/'612_round12/c/preregistration.json')['rows']
    rows=[]
    for group in ('M0L','M1'):
        for repeat in (1,2,3):
            base=next(r for r in prior if r['group']==('M0' if group=='M0L' else 'M1') and r['repeat']==repeat)
            rows.append(dict(base,round=13,group=group))
    immutable(out/'preregistration.json',dict(rows=rows,minimum_rtf=.9,scope='diagnostic_only'))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('workspace',type=Path)
    cli.add_argument('--group',choices=('M0L','M1'),default='M0L')
    cli.add_argument('--wait-for-host',action='store_true')
    args=cli.parse_args()
    prepare(args.workspace,Path(__file__).resolve().parents[2])
    lock=args.workspace/STUDY/'612_round11/gazebo_series.lock'
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX if args.wait_for_host else fcntl.LOCK_EX|fcntl.LOCK_NB)
        for repeat in (1,2,3):
            result=run(args.workspace,('c',args.group,'014','baseline',repeat),study_number=13)
            print(json.dumps({k:result.get(k) for k in ('tag','valid','reason','rtf','strict_success')}),flush=True)
