"""Run the scheduled empty-scene candidate diagnostics with guarded optics and E3."""
import argparse,fcntl,json,shutil
from pathlib import Path
from round11_sources import copy_tree,write
from run_round8_regression import STUDY,load,save,immutable,digest
from run_round11_b import run


def prepare(root,checkout):
    out=root/STUDY/'612_round14';previous=load(out/'c/native.json');f=root/'.runtime_tmp/c624_build/guarded_candidate';tree=f/'tree'
    if not (out/'c/native_g.json').exists():
        if not tree.exists():copy_tree(Path(previous['source_tree']),tree)
        changes={}
        selected=['src/care_confidence_map/src/tof_fusion_self_filter_node.cpp',
            'src/arm_description/launch/gazebo_velocity_control.launch','src/arm_description/launch/load_robot_description.launch',
            'src/arm_description/scripts/render_sensor_urdf.py']
        for rel in selected:
            source=checkout/rel;write(tree,rel,source.read_bytes(),source.stat().st_mode);changes[rel]=digest(tree/rel)
        manifest=load(Path(previous['source_tree'])/'round3_sources.json')
        save(tree/'round3_sources.json',dict(manifest,files={**manifest['files'],**changes},additional_files=sorted(set(manifest['additional_files'])|set(changes))))
        fusion=root/'.runtime_tmp/c624_build/fusion_trace/native/tof_fusion_self_filter_node'
        entry=dict(previous,source_tree=str(tree),pipeline=previous['pipeline']+'_G14',
            changed_sources={**previous['changed_sources'],**changes},
            round12_perception_sources=sorted(set(previous['round12_perception_sources'])|set(changes)),
            binaries={**previous['binaries'],'devel/lib/care_confidence_map/tof_fusion_self_filter_node':dict(file=str(fusion),sha256=digest(fusion))})
        immutable(out/'c/native_g.json',entry)
        destination=root/'.runtime_tmp/c624_build'/entry['pipeline'];destination.mkdir(exist_ok=True)
        for name,target in [('tree',tree),('native',root/'.runtime_tmp/c624_build/native_v2/native'),('safety',Path(previous['source_tree']).parent/'safety')]:
            if not (destination/name).exists():(destination/name).symlink_to(target,target_is_directory=True)
    native=load(out/'c/native_g.json');rows=[]
    safety=root/'.runtime_tmp/c624_build'/previous['pipeline']/'safety'
    link=root/'.runtime_tmp/c624_build'/native['pipeline']/'safety'
    if link.is_symlink() and not link.exists():link.unlink()
    if not link.exists():link.symlink_to(safety.resolve(strict=True),target_is_directory=True)
    base=load(out/'c/preregistration.json')['rows']
    for group in ['M1plus','Hempty']:
        for repeat in (1,2,3):
            row=dict(next(r for r in base if r['repeat']==repeat),group=group,series='g',pipeline=native['pipeline'],
                native_record='native_g.json',all_free_hints=True,request_recovery=True,kinematic_bounds=True,near_guard=True,pipeline_trace=True,
                diagnostic=True,diagnostic_prior=group=='M1plus',scope='empty-scene diagnostic; G release still gated')
            if group=='Hempty':row.pop('matched_prior_file',None)
            rows.append(row)
    immutable(out/'g/preregistration.json',dict(rows=rows,scope='No obstacle mainline until G fully qualifies; empty-scene research measurements'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['M1plus','Hempty'],required=True);p.add_argument('--repeat',type=int,required=True);a=p.parse_args()
    prepare(a.workspace,Path(__file__).resolve().parents[2])
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=run(a.workspace,('g',a.group,'014','baseline',a.repeat),study_number=14);print(json.dumps(result),flush=True)
