"""Stage an independent read-only grid publisher; never enable safety to record data."""
import copy
from pathlib import Path
from round11_sources import copy_tree
from round11_build import compile_target, MAP
from run_round8_regression import STUDY, load, immutable, digest

MAIN='/care_planner/diagnostics/tracking_evidence'
STRICT='/care_planner/diagnostics/tracking_strict_shadow'
FLAG='CARE_TRACKING_GRID_DIAGNOSTICS'


def instrument(source):
    changes=[
      ('    const char* pipeline_trace=std::getenv("CARE_MAP_PIPELINE_DIAGNOSTICS");',
       '    const char* diagnostic_grid=std::getenv("CARE_TRACKING_GRID_DIAGNOSTICS");\n'
       '    const char* safety_grid=std::getenv("CARE_TRACKING_SAFETY_MARGIN");\n'
       '    tracking_diagnostic_only_ = diagnostic_grid && std::string(diagnostic_grid)=="true" &&\n'
       '        !(safety_grid && std::string(safety_grid)=="true");\n'
       '    ROS_INFO_STREAM("[TRACKING_GRID_DIAGNOSTICS] independent="<<tracking_diagnostic_only_);\n'
       '    const char* pipeline_trace=std::getenv("CARE_MAP_PIPELINE_DIAGNOSTICS");'),
      ('          "/care_planner/confidence_map/tracking_strict_shadow", 1, false);',
       '          tracking_diagnostic_only_ ? "'+STRICT+'" : "/care_planner/confidence_map/tracking_strict_shadow", 1, false);'),
      ('    if (tracking && std::string(tracking)=="true") {',
       '    if ((tracking && std::string(tracking)=="true") || tracking_diagnostic_only_) {'),
      ('      tracking_pub_=nh_.advertise<sensor_msgs::PointCloud2>(care_confidence_map::tracking_grid_topic,1);',
       '      tracking_pub_=nh_.advertise<sensor_msgs::PointCloud2>(tracking_diagnostic_only_ ? "'+MAIN+'" : care_confidence_map::tracking_grid_topic,1);'),
      ('    const ros::Time now=ros::Time::now();\n    observeSnapshotClock(now);',
       '    const ros::Time now=ros::Time::now();\n    if (!tracking_diagnostic_only_) observeSnapshotClock(now);'),
      ('  sensor_msgs::PointCloud2 tracking_grid_;',
       '  bool tracking_diagnostic_only_ = false;\n  sensor_msgs::PointCloud2 tracking_grid_;')]
    for a,b in changes:
        if source.count(a)!=1:raise ValueError('Unrecognized native grid publisher: '+a)
        source=source.replace(a,b,1)
    return source


def prepare(root):
    out=root/STUDY/'612_round15';result={}
    for key,original in [('s','native.json'),('p','native_bp.json')]:
        destination=out/'c'/('native_grid_'+key+'.json')
        if destination.exists():
            native=load(destination);folder=Path(native['source_tree']).parent
            for rel,info in native['binaries'].items():
                target=folder/'native'/Path(rel).name
                if not target.exists():target.symlink_to(Path(info['file']).resolve(strict=True))
            result[key]=native;continue
        base=load(out/'c'/original) if (out/'c'/original).exists() else load(root/STUDY/'612_round14/c'/original)
        folder=root/'.runtime_tmp/c625_build'/('G2_BGrid_'+key);tree=folder/'tree'
        if not tree.exists():copy_tree(Path(base['source_tree']),tree)
        rel='src/care_confidence_map/src/confidence_map_node.cpp';p=tree/rel
        original_source=Path(base['source_tree'])/rel
        if p.is_symlink():p.unlink()
        p.write_text(instrument(original_source.read_text()))
        manifest=load(Path(base['source_tree'])/'round3_sources.json');manifest['files'][rel]=digest(p)
        immutable(tree/'round3_sources.json',manifest) if not (tree/'round3_sources.json').exists() else (tree/'round3_sources.json').write_text(__import__('json').dumps(manifest,indent=2)+'\n')
        meta=compile_target(root,folder,MAP)
        native=copy.deepcopy(base);native.update(pipeline='G2_BGrid_'+key,source_tree=str(tree))
        native['changed_sources'][rel]=digest(p)
        native['binaries']['devel/lib/care_confidence_map/confidence_map_node']=dict(file=str(folder/'native'/MAP),sha256=meta['sha256'])
        for rel,info in native['binaries'].items():
            target=folder/'native'/Path(rel).name
            if not target.exists():target.symlink_to(Path(info['file']).resolve(strict=True))
        immutable(destination,native);result[key]=native
        # Runtime preparation expects the inherited audited executables here.
        old=root/'.runtime_tmp/c624_build'/load(root/STUDY/'612_round14/c/native.json')['pipeline']
        safety=folder/'safety'
        if not safety.exists():safety.symlink_to((old/'safety').resolve(strict=True),target_is_directory=True)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();prepare(a.workspace)
