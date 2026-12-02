"""G1 launch-only configuration with the same native/Python bytes as F17."""
import os,shutil,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
from round17_protocol import stage,sha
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
    native=load(out/'build/native.json');native.update(pipeline='F17G',source_tree=str(tree),tracking_base_tree=str(tree))
    native['changed_sources'].update({rel:sha(tree/rel) for rel in changed});native['round16_f_sources'].extend(changed)
    if not (tree/'round3_sources.json').exists():shutil.copy2(base/'tree/round3_sources.json',tree/'round3_sources.json')
    manifest=load(tree/'round3_sources.json');manifest['files'].update(native['changed_sources']);save(tree/'round3_sources.json',manifest)
    for name in ('native','safety'):
        if not (build/name).exists():(build/name).symlink_to(base/name,target_is_directory=True)
    save(out/'c/native_g1.json',native)
    save(out/'build/g1_launch_configuration.json',dict(native_python_bytes_unchanged=True,changed_launch_files={rel:sha(tree/rel) for rel in changed},rendered_urdf_sha256=actual,optics_receipt_matches=True))
    return build
