"""Fold paired real clocks, renderer receipts and frozen robot geometry into the A report."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from round11_host import save,sha
from round11_layer_probe import NAMES,REL,ROOT,STUDY,default_runtime


def read(p):return json.loads(p.read_text())


def topology(tree):
    return (tree.tag,tuple(sorted(tree.attrib.items())),(tree.text or "").strip(),tuple(topology(c) for c in tree))


def invariant_geometry(origin,selected,mask,old_clearance):
    before=ET.fromstring(origin.read_bytes());after=ET.fromstring(selected.read_bytes())
    removed=[]
    for block in before.findall("gazebo"):
        for s in block.findall("sensor"):
            if s.get("type")=="camera" and s.get("name","").endswith("_rgb_sensor"):
                removed.append(s.get("name"));block.remove(s)
    eq=topology(before)==topology(after)
    clearance=read(old_clearance)
    return dict(original_urdf_sha256=sha(origin),spawned_without_rgb_sha256=sha(selected),unchanged_links_joints_collisions_inertias_optics=eq,
                removed_rgb_names=removed,retained_tof_heads=[s.get("name") for s in after.findall("./gazebo/sensor")],
                audited_collision_urdf_sha256=read(mask)["urdf_sha256"],fixed_mask_sha256=sha(mask),
                fixed_mask_voxels=len(read(mask)["voxels"]),fixed_clearance_source_sha256=sha(old_clearance),
                link1_to_whole_four_flange_cells_minimum_m=min(min(r["min_gap_to_whole_cell_m"]) for r in clearance["windows"].values()))


def fold(root):
    d=root/REL;layers=d/"layers";rows=[]
    for mode in ("hardware","software"):
        for i in range(5):
            p=layers/("layer"+str(i)+"_"+mode)
            if i<4:
                if not (p/"window.json").exists():continue
                raw=read(p/"window.json");context=read(p/"ogre.json");ins=read(p/"inputs.json")
                rows.append(dict(layer=i,mode=mode,requested_rgb=i>=2,renderer=context["renderer"],renderer_matches=context["mode_matches"],
                             sim_s=raw["duration_ros_s"],wall_s=raw["duration_wall_s"],rtf=raw["rtf"],
                             rgb_clients_before=sum(map(len,raw["rgb_subscribers_before"].values())),
                             rgb_clients_after=sum(map(len,raw["rgb_subscribers_after"].values())),physics_joint_frames=raw["physics_joint_samples"],
                             source_urdf_sha256=ins["original_robot_sha256"],actual_urdf_sha256=ins["spawned_robot_sha256"],source=str(p)))
    for p in sorted(layers.glob("layer4_*")):
        if not (p/"task_clock.json").exists():continue
        time=read(p/"task_clock.json");start=read(p/"ros_topics_before.json");end=read(p/"ros_topics_after.json")
        run=read(p/"runtime_install.json");rgb_names=["/"+h+"/rgb/"+topic for h in NAMES[:6] for topic in ("image_raw","camera_info")]
        rows.append(dict(layer=4,mode=run["requested_renderer"],requested_rgb=run["requested_rgb"],renderer=time["gzserver_renderer"],
            renderer_matches=time["renderer_matches"],sim_s=time["elapsed_sim_s"],wall_s=time["elapsed_wall_s"],rtf=time["rtf"],
            rgb_clients_before=sum(len(start["subscribers"].get(k,[])) for k in rgb_names),
            rgb_clients_after=sum(len(end["subscribers"].get(k,[])) for k in rgb_names),physics_joint_frames=None,
            source_urdf_sha256=run["source_robot_sha256"],actual_urdf_sha256=start.get("spawned_description_sha256"),source=str(p)))
    rows.sort(key=lambda row:(row["layer"],row["mode"]!="hardware",-int(row["requested_rgb"])))
    if rows:
        with (d/"load_layers.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    study=root/STUDY/"task_sweep_handoff/612_round2"
    baseline=default_runtime(root)/"src/arm_description/urdf"
    if (layers/"layer1_hardware/spawn.urdf").exists():
        g=invariant_geometry(baseline/"Arm.urdf",layers/"layer1_hardware/spawn.urdf",study/"fixed_mount_voxels.json",study/"link1_clearance_by_window.json")
        g["collision_urdf_bytes_match_fixed_mask"]=(g["audited_collision_urdf_sha256"]==sha(baseline/"Arm_with_self_filter_collision.urdf"))
        save(d/"geometry_identity.json",g)
    save(d/"load_layers.json",dict(rows=rows,nominal_sensor_hz=30,ode_step_s=.001,formal_target_sim_s=60,formal_minimum_rtf=.9,
         rate_definition="Elapsed /clock nanoseconds divided by elapsed monotonic nanoseconds in the same window."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,default=ROOT)
    fold(p.parse_args().workspace.resolve())
