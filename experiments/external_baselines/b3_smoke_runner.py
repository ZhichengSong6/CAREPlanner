#!/usr/bin/env python3
"""Round 42 B3 Smoke Runner: 3 dev scenes (sc04 Easy, sc06 Hard detour, sc19 Hard narrow_channel)
x 2 external methods (renz_nbt, borelli_2024) = 6 live Gazebo 11 smoke windows.

Verifies ONLY: startup, perception, motion, clean stop, log integrity, and readability by
frozen safety forensics (physical_clearance.Geometry, cube_measure32, low_level_reference_state).
Does NOT touch FROZEN_TREE, Round 39 data, or test scenes. Does NOT compute/report arrival rate.
Uses default original choices for all controversial items. Keeps disk_v2 <= 92 GB.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
OUT_B3 = STUDY / "viscdf_round42/B3"
EXT_DIR = WT / "experiments/external_baselines"
P4_DEV = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
DEV_CAT = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
DISK_HARD_CAP_GB = 92.0
BJT = timezone(timedelta(hours=8))

# 3 dev scenes (1 Easy + 2 Hard), strictly development split
SMOKE_SCENES = [
    {"layout": 4,  "scene": "sc04", "difficulty": "easy", "category": "no_workspace_obstacle"},
    {"layout": 6,  "scene": "sc06", "difficulty": "hard", "category": "detour"},
    {"layout": 19, "scene": "sc19", "difficulty": "hard", "category": "narrow_channel"},
]
SMOKE_METHODS = ["borelli_2024", "renz_nbt"]


def disk_v2_gb() -> float:
    return int(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"]) / 1e9


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_dev_scene_spec(layout: int) -> Dict[str, Any]:
    cat = json.loads(DEV_CAT.read_text())["windows"]
    p4 = json.loads(P4_DEV.read_text())["layouts"]
    w = next(x for x in cat if int(x["layout"]) == layout)
    p = next(x for x in p4 if int(x["layout"]) == layout)
    return {
        "layout": layout,
        "case": w["case"],
        "world": str(w["world"]),
        "world_sha256": sha256_file(Path(w["world"])),
        "q_goal_eval": p["q_goal_eval"],
    }


def write_forensics_recorder_script(path: Path) -> None:
    code = r'''#!/usr/bin/env python3
"""Lightweight ROS forensics recorder writing frozen PHYSICS dtype physics.bin + map snapshots."""
import json, sys, threading, time
from pathlib import Path
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import JointState, PointCloud2

JOINT_NAMES = ["joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"]
PHYSICS = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])

def main():
    out_dir = Path(sys.argv[1])
    rospy.init_node("b3_forensics_recorder", anonymous=False)
    lock = threading.Lock()
    js_rows = []
    map_counts = []
    last_map_t = -1.0

    def js_cb(msg):
        nm = dict(zip(msg.name, msg.position))
        if not all(j in nm for j in JOINT_NAMES):
            return
        q = [float(nm[j]) for j in JOINT_NAMES]
        vm = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        qd = [float(vm.get(j, 0.0)) for j in JOINT_NAMES]
        ns = msg.header.stamp.to_nsec() or rospy.Time.now().to_nsec()
        with lock:
            js_rows.append((int(ns), q, qd))

    def map_cb(msg):
        nonlocal last_map_t
        t_s = rospy.Time.now().to_sec()
        if t_s - last_map_t < 1.0:
            return
        last_map_t = t_s
        fnames = [f.name for f in msg.fields]
        has_co = "confidence" in fnames and "occupancy" in fnames
        pts = list(pc2.read_points(msg, field_names=("x","y","z","confidence","occupancy") if has_co else ("x","y","z"), skip_nans=True))
        n_free = n_occ = 0
        if pts and has_co:
            a = np.asarray(pts, dtype=np.float64)
            n_free = int(np.sum((a[:,3] > 0.5) & (a[:,4] <= 0.5)))
            n_occ = int(np.sum((a[:,3] > 0.5) & (a[:,4] > 0.5)))
        with lock:
            map_counts.append({"sim_s": round(t_s, 3), "total": len(pts), "free": n_free, "occ": n_occ})

    rospy.Subscriber("/care_arm/joint_states", JointState, js_cb, queue_size=50, tcp_nodelay=True)
    rospy.Subscriber("/care_planner/confidence_map/points", PointCloud2, map_cb, queue_size=2)
    rospy.spin()

    with lock:
        rows = list(js_rows)
        maps = list(map_counts)
    arr = np.zeros(len(rows), dtype=PHYSICS)
    for i, (ns, q, qd) in enumerate(rows):
        arr[i]["ns"] = ns
        arr[i]["states"][:7] = q
        arr[i]["states"][7:14] = qd
        arr[i]["states"][14:21] = q
        arr[i]["states"][21:28] = qd
        arr[i]["contacts"] = 0
    arr.tofile(str(out_dir / "physics.bin"))
    (out_dir / "map_snapshots_summary.json").write_text(json.dumps({"snapshots": maps}, indent=2) + "\n")

if __name__ == "__main__":
    main()
'''
    path.write_text(code)


def kill_pgrp(p: subprocess.Popen | None) -> None:
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        p.wait(timeout=6.0)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass


def parse_world_info(world_path: Path) -> Dict[str, Any]:
    """Parse static boxes and ground_plane_z from a .world file matching cube_inputs32.source_world."""
    import xml.etree.ElementTree as ET
    root = ET.parse(world_path).getroot()
    boxes = []
    for model in root.findall("./world/model"):
        pose = np.fromstring(model.findtext("pose", "0 0 0 0 0 0"), sep=" ")
        for link in model.findall("link"):
            local = np.fromstring(link.findtext("pose", "0 0 0 0 0 0"), sep=" ")
            for col in link.findall("collision"):
                cp = np.fromstring(col.findtext("pose", "0 0 0 0 0 0"), sep=" ")
                sz = col.findtext("geometry/box/size")
                if sz is not None:
                    boxes.append({
                        "name": f"{model.get('name')}/{link.get('name')}",
                        "center": (pose[:3] + local[:3] + cp[:3]).tolist(),
                        "size": np.fromstring(sz, sep=" ").tolist(),
                    })
    includes = [i.findtext("uri") for i in root.findall("./world/include")]
    return {
        "path": world_path,
        "world": str(world_path),
        "sha256": sha256_file(world_path),
        "boxes": boxes,
        "ground_plane_z": 0.0 if "model://ground_plane" in includes else None,
    }


def synthesize_round12_prior_yaml(dst: Path) -> Path:
    """Synthesize exact Round 39 round12_diagnostic_prior.yaml (same formula as round12_runtime.install_diagnostic_prior)."""
    import yaml
    modern = ROOT / "outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml"
    frozen_static = FROZEN_TREE / "src/care_confidence_map/config/confidence_map_static_box_ray.yaml"
    settings = yaml.safe_load(modern.read_text())
    radii = yaml.safe_load(frozen_static.read_text())["current_body_prior"]["link_inflation_radius"]
    settings["current_body_prior"]["link_inflation_radius"] = radii
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(yaml.safe_dump(settings))
    return dst


FROZEN_BASELINE_RT = ROOT / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
FROZEN_GATE_SCRIPT = FROZEN_BASELINE_RT / "scripts/sensor_only_map_gate.py"
FROZEN_VALID_RAY_SCRIPT = FROZEN_TREE / "scripts/valid_ray_node.py"
F3AP_NATIVE_MANIFEST = STUDY / "viscdf_round39/c/native_F3ap_scope2.json"
MAINLINE_OPTICS_RECEIPT = STUDY / "612_round19/xf/exact_g1_optics/optics_receipt.json"
MAINLINE_LINK_CLEARANCE_JSON = (
    '{"base_link": 0.1, "link1": 0.1, "link2": 0.1, "link3": 0.1, '
    '"link4": 0.1421, "wrist_link1": 0.1806, "wrist_link2": 0.1812, "wrist_link3": 0.21}'
)


def prepare_isolated_frozen_env() -> tuple[str, Path]:
    """Create read-only symlinks in /tmp so frozen .launch files AND exact frozen F3a' binaries
    (confidence_map_node, tof_fusion_self_filter_node, shared libs) run directly via roslaunch
    with zero duplicate packages and 100% identical sensor->map pipeline to mainline F3a'-F."""
    frozen_link = Path("/tmp/b3_frozen_src")
    if frozen_link.is_symlink() or frozen_link.exists():
        frozen_link.unlink()
    frozen_link.symlink_to(FROZEN_TREE / "src")

    devel_only = Path("/tmp/b3_devel_only")
    devel_only.mkdir(parents=True, exist_ok=True)
    (devel_only / ".catkin").write_text("")
    lib_dir = devel_only / "lib"
    if lib_dir.is_symlink():
        lib_dir.unlink()
    elif lib_dir.is_dir():
        import shutil
        shutil.rmtree(lib_dir)
    lib_dir.mkdir(parents=True, exist_ok=True)

    # Mirror ROOT/devel/lib entries, then override with EXACT frozen F3a' binaries & .so libs
    base_lib = ROOT / "devel/lib"
    for child in base_lib.iterdir():
        dst = lib_dir / child.name
        if child.name == "care_confidence_map":
            dst.mkdir(parents=True, exist_ok=True)
            for sub in child.iterdir():
                (dst / sub.name).symlink_to(sub.resolve())
        else:
            dst.symlink_to(child.resolve())

    manifest = json.loads(F3AP_NATIVE_MANIFEST.read_text())
    for rel_key, entry in manifest["binaries"].items():
        if not rel_key.startswith("devel/lib/"):
            continue
        sub_rel = rel_key[len("devel/lib/"):]
        src_bin = Path(entry["file"])
        assert src_bin.is_file(), f"Missing frozen F3a' binary: {src_bin}"
        dst_bin = lib_dir / sub_rel
        dst_bin.parent.mkdir(parents=True, exist_ok=True)
        if dst_bin.is_symlink() or dst_bin.exists():
            dst_bin.unlink()
        dst_bin.symlink_to(src_bin)

    prior_yaml = synthesize_round12_prior_yaml(Path("/tmp/b3_round12_prior.yaml"))
    setup_cmd = (
        f"source /opt/ros/noetic/setup.bash && source '{ROOT}/devel/setup.bash' && "
        f"export CMAKE_PREFIX_PATH=/tmp/b3_devel_only:/opt/ros/noetic "
        f"ROS_PACKAGE_PATH=/tmp/b3_frozen_src:/opt/ros/noetic/share "
        f"LD_LIBRARY_PATH=/tmp/b3_devel_only/lib:${{LD_LIBRARY_PATH:-}} "
        f"CARE_DIAGNOSTIC_RUN=true "
        f"CARE_TRACKING_GRID_DIAGNOSTICS=true "
        f"CARE_DIAGNOSTIC_PREARM_RAYS=false "
        f"CARE_DIAGNOSTIC_PRIOR_CELL_FILTER='{STUDY}/612_round14/matched_prior_1227.json' "
        f"CARE_NO_RETURN_FREE=true "
        f"CARE_NO_RETURN_INTRINSICS=gazebo_square "
        f"CARE_NO_RETURN_FREE_MAX_DEPTH=0.75 "
        f"CARE_NO_RETURN_OPTICS_RECEIPT='{MAINLINE_OPTICS_RECEIPT}' "
        f"CARE_TOF_NEAR_GUARD=true CARE_TOF_RENDER_NEAR=0.02 "
        f"CARE_SENSOR_ONLY=true CARE_KNOWN_GROUND_ENABLED=false "
        f"CARE_ANALYTIC_GROUND_APPLY=false CARE_SELF_VOLUME_ONLY=true "
        f"CARE_INITIAL_LINK_CLEARANCE_M='{MAINLINE_LINK_CLEARANCE_JSON}'"
    )
    return setup_cmd, prior_yaml


def start_frozen_ray_bridge(
    setup_cmd: str,
    env: Dict[str, str],
    win_dir: Path,
    arm_token: str,
) -> List[subprocess.Popen]:
    """Launch unmodified frozen sensor_only_map_gate.py & valid_ray_node.py directly from
    frozen runtime trees (no copy/rewrite) and wait for initial prior lock + no_return_ready."""
    assert FROZEN_GATE_SCRIPT.is_file(), f"Missing frozen gate script: {FROZEN_GATE_SCRIPT}"
    assert FROZEN_VALID_RAY_SCRIPT.is_file(), f"Missing frozen valid_ray_node: {FROZEN_VALID_RAY_SCRIPT}"
    gate_trace = win_dir / "sensor_gate_trace.jsonl"
    valid_trace = win_dir / "valid_interval_rays.jsonl"
    gate_trace.unlink(missing_ok=True)
    valid_trace.unlink(missing_ok=True)

    env_bridge = dict(env)
    env_bridge["CARE_BENCHMARK_ARM_TOKEN"] = arm_token
    env_bridge["CARE_SENSOR_GATE_TRACE"] = str(gate_trace)
    env_bridge["CARE_NO_RETURN_FREE"] = "true"
    env_bridge["CARE_NO_RETURN_INTRINSICS"] = "gazebo_square"
    env_bridge["CARE_NO_RETURN_FREE_MAX_DEPTH"] = "0.75"
    env_bridge["CARE_SENSOR_ONLY"] = "true"
    env_bridge["CARE_KNOWN_GROUND_ENABLED"] = "false"
    env_bridge["CARE_ANALYTIC_GROUND_APPLY"] = "false"
    env_bridge["CARE_SELF_VOLUME_ONLY"] = "true"
    env_bridge["CARE_INITIAL_LINK_CLEARANCE_M"] = MAINLINE_LINK_CLEARANCE_JSON

    # Wait up to 20s for tof_fusion to load /tof_fusion_self_filter/ray_no_return_intrinsics=gazebo_square & /use_sim_time=true
    t_pre = time.monotonic()
    while time.monotonic() - t_pre < 20.0:
        ok_nr = subprocess.run(
            ["bash", "-lc", f"{setup_cmd} && rosparam get /tof_fusion_self_filter/ray_no_return_intrinsics 2>/dev/null | grep -qi gazebo_square"],
            env=env_bridge,
        ).returncode
        if ok_nr == 0:
            break
        time.sleep(0.3)

    p_gate = subprocess.Popen(
        ["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -B '{FROZEN_GATE_SCRIPT}'"],
        env=env_bridge, preexec_fn=os.setsid,
        stdout=(win_dir / "sensor_only_map_gate.log").open("w"), stderr=subprocess.STDOUT,
    )
    p_valid = subprocess.Popen(
        ["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -B '{FROZEN_VALID_RAY_SCRIPT}' _trace:='{valid_trace}'"],
        env=env_bridge, preexec_fn=os.setsid,
        stdout=(win_dir / "valid_interval_adapter.log").open("w"), stderr=subprocess.STDOUT,
    )

    # Wait up to 25s for initial body prior lock AND tof_fusion no_return_ready=true
    t0 = time.monotonic()
    while time.monotonic() - t0 < 25.0:
        conf_log = win_dir / "confidence_map.log"
        prior_ok = conf_log.is_file() and ("INITIAL TRUSTED-FREE REGION LOCKED" in conf_log.read_text(errors="ignore"))
        gate_ok = gate_trace.is_file() and gate_trace.stat().st_size > 10
        nr_rc = subprocess.run(
            ["bash", "-lc", f"{setup_cmd} && rosparam get /tof_fusion_self_filter/no_return_ready 2>/dev/null | grep -qi true"],
            env=env_bridge,
        ).returncode
        if prior_ok and gate_ok and nr_rc == 0:
            break
        time.sleep(0.5)
    # Allow sensor_only_map_gate to ingest >=2 post-prior-lock map samples before arm token fires
    time.sleep(1.5)
    return [p_gate, p_valid]


_GEOM_SINGLETON = None


def verify_forensics_readability(win_dir: Path, spec: Dict[str, Any], node_status: Dict[str, Any]) -> Dict[str, Any]:
    """Verify frozen safety forensics stack (physical_clearance.Geometry + cube_measure32 + reference CSV)
    cleanly reads this B3 window's outputs."""
    global _GEOM_SINGLETON
    for extra in (
        str(WT / "experiments/viscdf_round33"),
        str(WT / "experiments/viscdf_round32"),
        str(WT / "experiments/viscdf_round32/harness"),
        str(ROOT / ".worktrees/online-planner-612/scripts"),
        str(ROOT / ".worktrees/online-planner-612/experiments/online_handoff_612"),
    ):
        if extra not in sys.path:
            sys.path.insert(0, extra)

    from cube_measure32 import intersections
    from physical_clearance import PHYSICS, Geometry

    phys_p = win_dir / "physics.bin"
    ref_p = win_dir / "low_level_reference_state.csv"
    map_p = win_dir / "map_snapshots_summary.json"
    if not (phys_p.is_file() and ref_p.is_file() and map_p.is_file()):
        return {"readable": False, "error": "missing_required_forensics_files"}

    physics = np.fromfile(str(phys_p), dtype=PHYSICS)
    arm_ns = int(node_status.get("arm_clock_ns", 0))
    keep = physics["ns"] >= arm_ns
    sub = physics[keep] if np.any(keep) else physics
    if len(sub) < 10:
        return {"readable": False, "error": f"too_few_physics_samples({len(sub)})"}

    # Evaluate frozen FCL Geometry.distances on recorded q samples (subsampled to <= 400 for fast smoke check)
    q_all = np.ascontiguousarray(sub["states"][:, :7], dtype=np.float64)
    stride = max(1, len(q_all) // 400)
    q_eval = np.ascontiguousarray(q_all[::stride], dtype=np.float64)
    world_info = parse_world_info(Path(spec["world"]))
    if _GEOM_SINGLETON is None:
        _GEOM_SINGLETON = Geometry()
    geom = _GEOM_SINGLETON
    objects, values, links = geom.distances(q_eval, world_info)
    i, j = np.unravel_index(values.argmin(), values.shape)
    min_box_mm = round(float(values[i, j]) * 1000.0, 2)
    worst_link = str(geom.links[int(links[i, j])])
    worst_obj = str(objects[int(j)])

    # Verify cube_measure32 voxel intersection parser works on this world
    vox_hits = intersections(world_info)

    # Verify reference CSV parses cleanly and aligns with physics timestamps
    ref_rows = []
    with ref_p.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            ref_rows.append((int(row["sim_ns"]), [float(row[f"q_ref_{k}"]) for k in range(7)]))
    maps = json.loads(map_p.read_text()).get("snapshots", [])

    return {
        "readable": True,
        "physics_samples": int(len(sub)),
        "fcl_eval_samples": int(len(q_eval)),
        "fcl_min_obj_mm": min_box_mm,
        "fcl_worst_link": worst_link,
        "fcl_worst_obj": worst_obj,
        "cube_intersections_count": int(len(vox_hits)),
        "ref_csv_rows": int(len(ref_rows)),
        "map_snapshots_count": int(len(maps)),
    }


def run_one_smoke(scene_cfg: Dict[str, Any], method: str, window_s: float = 20.0) -> Dict[str, Any]:
    d_pre = disk_v2_gb()
    if d_pre + 0.25 > DISK_HARD_CAP_GB:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_pre:.3f}GB + 0.25GB > 92GB")

    spec = load_dev_scene_spec(scene_cfg["layout"])
    tag = f"b3_{scene_cfg['scene']}_{method}"
    win_dir = OUT_B3 / tag
    win_dir.mkdir(parents=True, exist_ok=True)
    rec_script = OUT_B3 / "_b3_forensics_recorder.py"
    write_forensics_recorder_script(rec_script)

    port_ros = 13142
    port_gz = 13242
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port_ros}"
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port_gz}"
    env["DISPLAY"] = env.get("DISPLAY") or ":1"
    env["ROS_LOG_DIR"] = f"/tmp/b3_ros_log_{tag}"

    setup_cmd, prior_yaml = prepare_isolated_frozen_env()
    procs: List[subprocess.Popen] = []
    blocker = None

    print(f"B3_START {tag} world={Path(spec['world']).name} disk_v2={d_pre:.3f}GB", flush=True)
    try:
        # 1. Start isolated roscore
        p_core = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roscore -p {port_ros}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "roscore.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_core)
        time.sleep(2.5)

        # 2. Start frozen Gazebo 11 + frozen CARE arm + frozen JointGroupVelocityController + 8 ToF sensors
        p_gz = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec roslaunch /tmp/b3_frozen_src/arm_description/launch/gazebo_velocity_control.launch "
             f"world_file:='{spec['world']}' gazebo_gui:=false use_rviz:=false "
             f"apply_initial_joint_overrides:=false enable_rgb:=false"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "gazebo.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_gz)

        # Wait for /care_arm/joint_states
        t_wait = time.monotonic()
        js_ready = False
        while time.monotonic() - t_wait < 45.0:
            rc = subprocess.run(
                ["bash", "-lc", f"{setup_cmd} && timeout 2 rostopic echo -n 1 /care_arm/joint_states >/dev/null 2>&1"],
                env=env,
            ).returncode
            if rc == 0:
                js_ready = True
                break
            time.sleep(1.0)
        if not js_ready:
            blocker = "gazebo_joint_states_timeout"
            raise RuntimeError(blocker)

        # 3. Launch frozen tof_fusion_self_filter.launch & confidence_map.launch identically to Round 39 F3a'
        p_tof = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec roslaunch care_confidence_map tof_fusion_self_filter.launch"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "tof_fusion.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_tof)

        p_map = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec roslaunch care_confidence_map confidence_map.launch "
             f"config_file:='{prior_yaml}' "
             f"body_prior_geometry_backend:=primitive "
             f"query_dedicated_queue:=true "
             f"initialize_body_prior_once:=true"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "confidence_map.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_map)

        p_lim = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && rosparam load /tmp/b3_frozen_src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml /joint_velocity_rate_limiter && "
             f"exec /usr/bin/python3 -Bu /tmp/b3_frozen_src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py "
             f"__name:=joint_velocity_rate_limiter "
             f"_rate:=100.0 "
             f"_input_topic:=/care_planner/execution/tracker_velocity_desired "
             f"_output_topic:=/care_arm/arm_group_velocity_controller/command "
             f"_input_timeout:=0.25"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "limiter.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_lim)

        # 3b. Launch frozen sensor_only_map_gate.py + valid_ray_node.py (exact mainline ray bridge)
        arm_token = f"b3_{tag}_{int(time.time_ns())}"
        env["CARE_BENCHMARK_ARM_TOKEN"] = arm_token
        procs.extend(start_frozen_ray_bridge(setup_cmd, env, win_dir, arm_token))

        # 4. Start forensics recorder
        p_rec = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -Bu '{rec_script}' '{win_dir}'"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "recorder.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_rec)
        time.sleep(1.0)

        # 5. Run external baseline node for window_s simulated seconds
        node_script = (
            EXT_DIR / "borelli_2024/b3_borelli_ros_node.py"
            if method == "borelli_2024"
            else EXT_DIR / "renz_nbt/b3_nbt_ros_node.py"
        )
        p_node = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec /usr/bin/python3 -Bu '{node_script}' "
             f"--q-goal '{json.dumps(spec['q_goal_eval'])}' --out-dir '{win_dir}' --window-s {window_s}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "baseline_node.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_node)
        try:
            p_node.wait(timeout=max(120.0, window_s * 12.0))
        except subprocess.TimeoutExpired:
            blocker = "baseline_node_wall_timeout"
            kill_pgrp(p_node)

        # Stop forensics recorder cleanly (SIGINT so it flushes physics.bin)
        try:
            os.killpg(os.getpgid(p_rec.pid), signal.SIGINT)
            p_rec.wait(timeout=8.0)
        except Exception:
            kill_pgrp(p_rec)
    except Exception as exc:
        if blocker is None:
            blocker = f"{type(exc).__name__}: {exc}"
    finally:
        for p in reversed(procs):
            kill_pgrp(p)
        # Ensure no stray gzserver/rosmaster remains
        subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
        subprocess.run(["rm", "-rf", f"/tmp/b3_ros_log_{tag}"])
        time.sleep(2.0)

    status_p = win_dir / "smoke_node_status.json"
    node_status = json.loads(status_p.read_text()) if status_p.is_file() else {}
    forensics = verify_forensics_readability(win_dir, spec, node_status) if node_status else {"readable": False, "error": "no_node_status"}

    # Measure raw window disk footprint before cleanup (for C1 comparison projection)
    raw_window_bytes = sum(f.stat().st_size for f in win_dir.rglob("*") if f.is_file())

    # Clean transient physics.bin & verbose logs to keep disk flat <= 92 GB (retain summary + forensics JSON)
    for fn in ("physics.bin", "low_level_reference_state.csv", "gazebo.log", "tof_fusion.log", "confidence_map.log", "roscore.log"):
        (win_dir / fn).unlink(missing_ok=True)

    time.sleep(2.0)
    d_post = disk_v2_gb()

    startup_ok = bool(node_status.get("js_msgs", 0) > 10)
    perception_ok = bool(node_status.get("perception_msgs", 0) > 0)
    motion_ok = bool(node_status.get("max_disp_rad", 0.0) > 0.05 and node_status.get("cmd_msgs", 0) > 10)
    stop_ok = bool(node_status.get("stopped_cleanly", False))
    forensics_ok = bool(forensics.get("readable", False))
    passed = bool(blocker is None and startup_ok and perception_ok and motion_ok and stop_ok and forensics_ok)

    if not passed and blocker is None:
        fails = [k for k, v in [("startup", startup_ok), ("perception", perception_ok), ("motion", motion_ok),
                                ("stop", stop_ok), ("forensics", forensics_ok)] if not v]
        blocker = "failed:" + ",".join(fails)

    rec = {
        "tag": tag,
        "scene": scene_cfg["scene"],
        "layout": scene_cfg["layout"],
        "difficulty": scene_cfg["difficulty"],
        "method": method,
        "window_s_budget": window_s,
        "passed": passed,
        "blocker": blocker or "无",
        "raw_window_mb": round(raw_window_bytes / 1e6, 2),
        "checks": {
            "startup_ok": startup_ok,
            "perception_ok": perception_ok,
            "motion_ok": motion_ok,
            "stop_ok": stop_ok,
            "forensics_ok": forensics_ok,
        },
        "node_status": node_status,
        "forensics": forensics,
        "disk_v2_post_gb": round(d_post, 3),
    }
    (win_dir / "b3_smoke_result.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"B3_DONE {tag} | passed={passed} blocker={rec['blocker']} | "
        f"js={node_status.get('js_msgs')} perc={node_status.get('perception_msgs')} "
        f"disp={node_status.get('max_disp_rad')}rad stop={node_status.get('stop_reason')} "
        f"forensics={forensics_ok} (fcl_min={forensics.get('fcl_min_obj_mm')}mm, maps={forensics.get('map_snapshots_count')}) "
        f"raw={rec['raw_window_mb']}MB disk_v2={d_post:.3f}GB",
        flush=True,
    )
    return rec


def check_rosparam_diff() -> Dict[str, Any]:
    """Compare /confidence_map_node rosparam dump of B3 confidence_map.launch vs frozen R39 F3a'
    phaseC4_4_verified_regime_planner.launch. Must have 0 diffs."""
    import yaml
    setup_cmd, prior_yaml = prepare_isolated_frozen_env()

    def dump_conf_params(launch_cmd: str) -> Dict[str, Any]:
        out = subprocess.check_output(
            ["bash", "-lc", f"{setup_cmd} && roslaunch --dump-params {launch_cmd}"],
            text=True, stderr=subprocess.DEVNULL,
        )
        all_p = yaml.safe_load(out) or {}
        return {k: v for k, v in all_p.items() if k.startswith("/confidence_map_node/") or k.startswith("/initial_body_prior_initializer/")}

    r39_ref = dump_conf_params(
        f"egocentric_arm_planner phaseC4_4_verified_regime_planner.launch "
        f"confidence_map_config_file:='{prior_yaml}' "
        f"confidence_query_dedicated_queue:=true "
        f"body_prior_geometry_backend:=primitive "
        f"geometry_backend:=primitive "
        f"tof_fusion_enabled:=true"
    )
    b3_cur = dump_conf_params(
        f"care_confidence_map confidence_map.launch "
        f"config_file:='{prior_yaml}' "
        f"body_prior_geometry_backend:=primitive "
        f"query_dedicated_queue:=true "
        f"initialize_body_prior_once:=true"
    )
    diffs = {}
    for k in sorted(set(r39_ref) | set(b3_cur)):
        if r39_ref.get(k) != b3_cur.get(k):
            diffs[k] = {"r39_ref": r39_ref.get(k), "b3": b3_cur.get(k)}
    res = {
        "r39_ref_param_count": len(r39_ref),
        "b3_param_count": len(b3_cur),
        "diff_count": len(diffs),
        "diffs": diffs,
        "passed": len(r39_ref) > 20 and len(diffs) == 0,
    }
    (OUT_B3 / "C0_rosparam_diff.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print("C0_ROSPARAM_DIFF:", json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return res


def run_nosim_dry_run() -> Dict[str, Any]:
    """Full-chain no-Gazebo dry run: roscore + confidence_map.launch + limiter + recorder +
    synthetic joint_states/ToF/map publisher -> borelli_2024 & renz_nbt -> verify_forensics_readability."""
    setup_cmd, prior_yaml = prepare_isolated_frozen_env()
    dry_dir = Path("/tmp/b3_nosim_dry_run")
    if dry_dir.exists():
        import shutil
        shutil.rmtree(dry_dir, ignore_errors=True)
    dry_dir.mkdir(parents=True)
    rec_script = dry_dir / "_rec.py"
    write_forensics_recorder_script(rec_script)

    # Tiny synthetic publisher simulating /care_arm/joint_states + ToF + confidence_map/points (no Gazebo)
    synth_script = dry_dir / "_synth.py"
    synth_script.write_text(r'''#!/usr/bin/env python3
import time, numpy as np, rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import JointState, PointCloud2, PointField
from std_msgs.msg import Float64MultiArray, Header

JOINT_NAMES = ["joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"]
rospy.init_node("b3_nosim_synth")
q = np.zeros(7, dtype=np.float64)
qd = np.zeros(7, dtype=np.float64)
def cmd_cb(msg):
    global qd
    if len(msg.data) == 7:
        qd = np.clip(np.asarray(msg.data, dtype=np.float64), -1.0, 1.0)
rospy.Subscriber("/care_arm/arm_group_velocity_controller/command", Float64MultiArray, cmd_cb, queue_size=1)
pub_js = rospy.Publisher("/care_arm/joint_states", JointState, queue_size=5)
pub_tof = rospy.Publisher("/care_planner/perception/tof_fused_filtered", PointCloud2, queue_size=1)
pub_map = rospy.Publisher("/care_planner/confidence_map/points", PointCloud2, queue_size=1)
fields_co = [
    PointField("x", 0, PointField.FLOAT32, 1), PointField("y", 4, PointField.FLOAT32, 1),
    PointField("z", 8, PointField.FLOAT32, 1), PointField("confidence", 12, PointField.FLOAT32, 1),
    PointField("occupancy", 16, PointField.FLOAT32, 1),
]
rate = rospy.Rate(50.0)
k = 0
while not rospy.is_shutdown():
    q = np.clip(q + 0.02 * qd, -3.0, 3.0)
    h = Header(stamp=rospy.Time.now(), frame_id="base_link")
    pub_js.publish(JointState(header=h, name=JOINT_NAMES, position=q.tolist(), velocity=qd.tolist()))
    if k % 5 == 0:
        pub_tof.publish(pc2.create_cloud_xyz32(h, [[0.55, 0.25, 0.45], [0.60, 0.25, 0.50]]))
        pub_map.publish(pc2.create_cloud(h, fields_co, [[0.1, 0.0, 0.3, 0.9, 0.1], [0.55, 0.25, 0.45, 0.9, 0.9]]))
    k += 1
    rate.sleep()
''')

    spec = load_dev_scene_spec(4)
    port_ros = 13143
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", ROS_MASTER_URI=f"http://127.0.0.1:{port_ros}", ROS_LOG_DIR="/tmp/b3_dry_roslog")
    procs = []
    method_results = {}
    try:
        p_core = subprocess.Popen(["bash", "-lc", f"{setup_cmd} && exec roscore -p {port_ros}"], env=env, preexec_fn=os.setsid, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p_core); time.sleep(2.0)
        p_lim = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && rosparam load /tmp/b3_frozen_src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml /joint_velocity_rate_limiter && "
             f"exec /usr/bin/python3 -Bu /tmp/b3_frozen_src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py "
             f"__name:=joint_velocity_rate_limiter _rate:=100.0 _input_topic:=/care_planner/execution/tracker_velocity_desired "
             f"_output_topic:=/care_arm/arm_group_velocity_controller/command _input_timeout:=0.25"],
            env=env, preexec_fn=os.setsid, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_lim)
        p_syn = subprocess.Popen(["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -Bu '{synth_script}'"], env=env, preexec_fn=os.setsid, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p_syn); time.sleep(2.0)

        for meth in SMOKE_METHODS:
            mdir = dry_dir / meth
            mdir.mkdir(parents=True, exist_ok=True)
            p_rec = subprocess.Popen(["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -Bu '{rec_script}' '{mdir}'"], env=env, preexec_fn=os.setsid, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.5)
            ns = EXT_DIR / ("borelli_2024/b3_borelli_ros_node.py" if meth == "borelli_2024" else "renz_nbt/b3_nbt_ros_node.py")
            p_nd = subprocess.Popen(
                ["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -Bu '{ns}' --q-goal '{json.dumps(spec['q_goal_eval'])}' --out-dir '{mdir}' --window-s 3.0"],
                env=env, preexec_fn=os.setsid, stdout=(mdir / "node.log").open("w"), stderr=subprocess.STDOUT,
            )
            p_nd.wait(timeout=30.0)
            os.killpg(os.getpgid(p_rec.pid), signal.SIGINT)
            p_rec.wait(timeout=6.0)
            st = json.loads((mdir / "smoke_node_status.json").read_text()) if (mdir / "smoke_node_status.json").is_file() else {}
            fo = verify_forensics_readability(mdir, spec, st) if st else {"readable": False}
            ok = bool(st.get("js_msgs", 0) > 10 and st.get("perception_msgs", 0) > 0 and st.get("max_disp_rad", 0) > 0.05 and st.get("stopped_cleanly") and fo.get("readable"))
            method_results[meth] = {"passed": ok, "node_status": st, "forensics": fo}
    finally:
        for p in reversed(procs):
            kill_pgrp(p)
        subprocess.run(["rm", "-rf", "/tmp/b3_dry_roslog", str(dry_dir)])

    res = {"passed": all(v["passed"] for v in method_results.values()), "methods": method_results}
    (OUT_B3 / "C0_nosim_dry_run.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print("C0_NOSIM_DRY_RUN:", json.dumps({k: v["passed"] for k, v in method_results.items()}), "ALL_PASS:", res["passed"], flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="Comma-separated tags like b3_sc04_borelli_2024")
    ap.add_argument("--window-s", type=float, default=60.0)
    ap.add_argument("--check-rosparam", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT_B3.mkdir(parents=True, exist_ok=True)
    if args.check_rosparam:
        r = check_rosparam_diff()
        if not r["passed"]:
            raise SystemExit(1)
        if not args.dry_run and not args.only:
            return
    if args.dry_run:
        r = run_nosim_dry_run()
        if not r["passed"]:
            raise SystemExit(1)
        if not args.only:
            return
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    results = []
    for sc in SMOKE_SCENES:
        for meth in SMOKE_METHODS:
            tag = f"b3_{sc['scene']}_{meth}"
            if only_set and tag not in only_set:
                continue
            res_p = OUT_B3 / tag / "b3_smoke_result.json"
            if (not args.force) and res_p.is_file() and json.loads(res_p.read_text()).get("passed"):
                print(f"SKIP already passed {tag}", flush=True)
                results.append(json.loads(res_p.read_text()))
                continue
            results.append(run_one_smoke(sc, meth, window_s=args.window_s))

    # Aggregate if all 6 exist
    all_recs = []
    for sc in SMOKE_SCENES:
        for meth in SMOKE_METHODS:
            p = OUT_B3 / f"b3_{sc['scene']}_{meth}/b3_smoke_result.json"
            if p.is_file():
                all_recs.append(json.loads(p.read_text()))
    if len(all_recs) == 6:
        summary = {
            "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
            "note": "B3 smoke tests only (startup/perception/motion/stop/forensics). Arrival rate intentionally not computed.",
            "all_6_passed": all(r["passed"] for r in all_recs),
            "windows": all_recs,
        }
        (OUT_B3 / "B3_smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print("\n=== B3 SMOKE SUMMARY (6/6) ===")
        for r in all_recs:
            print(f"  {r['scene']} | {r['method']:12s} | passed={r['passed']} | blocker={r['blocker']}")


if __name__ == "__main__":
    main()
