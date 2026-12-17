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


def verify_forensics_readability(win_dir: Path, spec: Dict[str, Any], node_status: Dict[str, Any]) -> Dict[str, Any]:
    """Verify frozen safety forensics stack (physical_clearance.Geometry + cube_measure32 + reference CSV)
    cleanly reads this B3 window's outputs."""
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
    world_info = {"path": Path(spec["world"]), "sha256": spec["world_sha256"]}
    geom = Geometry()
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

    frozen_link = Path("/tmp/b3_frozen_src")
    if frozen_link.is_symlink() or frozen_link.exists():
        frozen_link.unlink()
    frozen_link.symlink_to(FROZEN_TREE / "src")

    setup_cmd = (
        f"source /opt/ros/noetic/setup.bash && source '{ROOT}/devel/setup.bash' && "
        f"export CMAKE_PREFIX_PATH=/opt/ros/noetic ROS_PACKAGE_PATH=/tmp/b3_frozen_src:/opt/ros/noetic/share"
    )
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

        # 3. Start frozen tof_fusion_self_filter + frozen confidence_map + frozen joint_velocity_rate_limiter
        p_tof = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && rosparam load /tmp/b3_frozen_src/care_confidence_map/config/tof_fusion_self_filter.yaml /tof_fusion_self_filter && "
             f"exec '{ROOT}/devel/lib/care_confidence_map/tof_fusion_self_filter_node' "
             f"__name:=tof_fusion_self_filter "
             f"_self_filter_urdf_file:=/tmp/b3_frozen_src/arm_description/urdf/Arm_with_self_filter_collision.urdf"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "tof_fusion.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_tof)

        p_map = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && rosparam load /tmp/b3_frozen_src/care_confidence_map/config/round12_diagnostic_prior.yaml /confidence_map_node && "
             f"exec '{ROOT}/devel/lib/care_confidence_map/confidence_map_node' "
             f"__name:=confidence_map_node "
             f"_confidence_map/query_dedicated_queue:=true "
             f"_current_body_prior/geometry_backend:=samples "
             f"_current_body_prior/body_samples_file:=/tmp/b3_frozen_src/care_confidence_map/config/body_samples.yaml "
             f"_current_body_prior/primitive_urdf_file:=/tmp/b3_frozen_src/arm_description/urdf/Arm_with_self_filter_collision.urdf"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "confidence_map.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_map)

        p_prior = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec /usr/bin/python3 -Bu '{ROOT}/devel/lib/care_confidence_map/initialize_body_prior_once.py' "
             f"__name:=initial_body_prior_initializer "
             f"_refresh_service:=/care_planner/confidence_map/refresh_body_prior "
             f"_ready_topic:=/care_planner/confidence_map/initial_prior_ready"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "body_prior.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_prior)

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

        # Wait for perception topics to publish
        time.sleep(5.0)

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
            p_node.wait(timeout=max(120.0, window_s * 5.0))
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
        f"forensics={forensics_ok} (fcl_min={forensics.get('fcl_min_obj_mm')}mm) disk_v2={d_post:.3f}GB",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="Comma-separated tags like b3_sc04_borelli_2024")
    ap.add_argument("--window-s", type=float, default=60.0)
    args = ap.parse_args()
    OUT_B3.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    results = []
    for sc in SMOKE_SCENES:
        for meth in SMOKE_METHODS:
            tag = f"b3_{sc['scene']}_{meth}"
            if only_set and tag not in only_set:
                continue
            res_p = OUT_B3 / tag / "b3_smoke_result.json"
            if res_p.is_file() and json.loads(res_p.read_text()).get("passed"):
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
