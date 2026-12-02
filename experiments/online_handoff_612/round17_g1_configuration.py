"""G1 launch-only configuration with the same native/Python bytes as F17."""
import os,shutil,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
from round17_protocol import stage,sha,W
from round11_sources import copy_tree
from run_round8_regression import load,save


def prepare(root):
    out=stage(root);base=root/'.runtime_tmp/c627_build/F17';build=root/'.runtime_tmp/c627_build/F17G';tree=build/'tree'
    if not tree.exists():copy_tree(base/'tree',tree)
    entry='src/arm_description/launch/gazebo_velocity_control.launch';loader='src/arm_description/launch/load_robot_description.launch'
    xml=(base/'tree'/entry).read_text();marker='<arg name="robot_urdf" default="$(find arm_description)/urdf/Arm.urdf" />';child='<arg name="robot_urdf" value="$(arg robot_urdf)" />'
    if xml.count(marker)!=1 or xml.count(child)!=1:raise ValueError('Unexpected native Gazebo launcher')
    xml=xml.replace(marker,marker+'\n  <arg name="enable_rgb" default="$(optenv CARE_ENABLE_RGB true)" />').replace(child,child+'\n    <arg name="enable_rgb" value="$(arg enable_rgb)" />')
    loader_xml=(base/'tree'/loader).read_text();marker2='<param name="robot_description"'
    if loader_xml.count(marker2)!=1:raise ValueError('Unexpected robot loader')
    loader_xml=loader_xml.replace(marker2,'<arg name="enable_rgb" default="true" />\n  <param if="$(arg enable_rgb)" name="robot_description"')
    loader_xml=loader_xml.replace('</launch>','<param unless="$(arg enable_rgb)" name="robot_description" command="/usr/bin/python3 $(find arm_description)/scripts/render_sensor_urdf.py --without-rgb --tof-render-near $(optenv CARE_TOF_RENDER_NEAR 0.15) $(arg robot_urdf)" />\n</launch>')
    changed={entry:xml,loader:loader_xml}
    for rel,data in changed.items():
        p=tree/rel;tmp=p.with_suffix('.g1.tmp');tmp.write_text(data);os.replace(tmp,p);ET.fromstring(data)
    rendered=subprocess.check_output(['/usr/bin/python3',str(tree/'src/arm_description/scripts/render_sensor_urdf.py'),'--without-rgb','--tof-render-near','0.02',str(tree/'src/arm_description/urdf/Arm.urdf')])
    import hashlib
    receipt=load(root/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round14/g/near_fixture/optics_receipt.json')
    actual=hashlib.sha256(rendered).hexdigest()
    if actual!=receipt['robot_sha256']:raise ValueError('G1 rendered URDF differs from measured optics receipt')
    # The former F deployment deliberately carried its older fusion executable.
    # Build the declared G-capable source once; never overwrite F17 binaries.
    from round11_build import compile_target,TARGETS,CMAP
    fusion='tof_fusion_self_filter_node';TARGETS[fusion]=CMAP
    source='src/care_confidence_map/src/tof_fusion_self_filter_node.cpp'
    header='src/care_confidence_map/include/care_confidence_map/gazebo_ray_intrinsics.hpp'
    for rel in (source,header):
        target=tree/rel;tmp=target.with_suffix('.g1.source.tmp');shutil.copy2(W/rel,tmp);os.replace(tmp,target)
    if (build/'native').is_symlink():(build/'native').unlink()
    (build/'native').mkdir(exist_ok=True)
    meta=compile_target(root,build,fusion)
    if b'CARE_TOF_NEAR_GUARD' not in (build/'native'/fusion).read_bytes():raise ValueError('Fusion binary lacks G1')
    native=load(out/'build/native.json');native['binaries']['devel/lib/care_confidence_map/'+fusion]=dict(file=str(build/'native'/fusion),sha256=meta['sha256'])
    changed.update({source:(tree/source).read_text(),header:(tree/header).read_text()})
    native.update(pipeline='F17G',source_tree=str(tree),tracking_base_tree=str(tree))
    for rel,record in native['binaries'].items():
        name=Path(record['file']).name
        if name!=fusion and not (build/'native'/name).exists():(build/'native'/name).symlink_to(Path(record['file']))
    native['changed_sources'].update({rel:sha(tree/rel) for rel in changed});native['round16_f_sources'].extend(changed)
    if not (tree/'round3_sources.json').exists():shutil.copy2(base/'tree/round3_sources.json',tree/'round3_sources.json')
    manifest=load(tree/'round3_sources.json');manifest['files'].update(native['changed_sources']);save(tree/'round3_sources.json',manifest)
    safety=build/'safety'
    if safety.is_symlink():safety.unlink()
    safety.mkdir(exist_ok=True)
    safety_meta=load(base/'safety/build.json')
    safety_meta['sources'].update(native['changed_sources'])
    for name in safety_meta['binaries']:
        if not (safety/name).exists():(safety/name).symlink_to(base/'native'/name)
    save(safety/'build.json',safety_meta)
    save(out/'c/native_g1.json',native)
    save(out/'build/g1_launch_configuration.json',dict(native_python_bytes_unchanged=False,python_bytes_unchanged=True,new_fusion_sha256=meta['sha256'],other_native_bytes_unchanged=True,changed_launch_files={rel:sha(tree/rel) for rel in changed},rendered_urdf_sha256=actual,optics_receipt_matches=True))
    return build
