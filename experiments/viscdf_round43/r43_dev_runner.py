#!/usr/bin/env python3
"""Round 43: External Baseline Development-Scene Selection Runner (10 GEN-dev scenes ONLY).

Strictly NO test scenes, NO mainline comparison numbers, NO edits to frozen tree / R39 / R41 archive.
Implements:
  - P0 per-window telemetry: wall_s, sim_s, mean_rtf, compute_rtf, step_ms p50/p95, motion_during_compute
  - Exact mainline arrival criterion (evaluate_phase_d_run.py: EE pos<=20mm & ori<=0.20rad held >=0.10s)
  - Exact mainline Gazebo contact journal (libc618_contact_journal.so) + immediate abort on contact
  - Exact mainline UNKNOWN<5mm measurement (window_geometry.so + 22 FIXED_MOUNT mask cells)
  - P1 (NBT 2-stage: 45+40=85w), P2 (Borelli 2-stage: 45+40=85w), P3 (Contract sample: 20w)
  - Fixed-seed shuffled window order with pre-launch schedule SHA registration
  - Immediate per-window raw cleanup & disk_v2 <= 92 GB guard.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT43 = STUDY / "viscdf_round43"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
CONTACT_SO = ROOT / ".runtime_tmp/libc618_contact_journal.so"
WG_SO = ROOT / ".runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so"
WG_URDF = FROZEN_TREE / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
FIXED_MOUNT_JSON = STUDY / "612_round11/b/phase_e_fixed_mount_voxels.json"
MONITOR = STUDY / "viscdf_round23/disk_v2/live.json"
EXT_DIR = WT / "experiments/external_baselines"
BJT = timezone(timedelta(hours=8))

ALLOWED_DEV_LAYOUTS = frozenset((4, 6, 16, 17, 19, 20, 25, 26, 36, 39))
STEP1_LAYOUTS = (4, 17, 6, 19, 26)  # 2 Easy (04, 17) + 3 Hard (06, 19, 26)
SHUFFLE_SEED = 2026121743

sys.path.insert(0, str(EXT_DIR))
sys.path.insert(0, str(EXT_DIR / "borelli_2024"))
import b3_smoke_runner as b3
from borelli_core import rotation_error_axis_angle
from care_arm_kinematics import fk_np
from pbstream_contact_watcher import scan_moving_contacts

_WG_LIB = None
_MASK_IDS: Optional[np.ndarray] = None
_P3_CUBE_CTX = None


def get_p3_cube_context():
    """Lazy loader for exact Round 40 P3 UNKNOWN-cube surface distance context."""
    global _P3_CUBE_CTX
    if _P3_CUBE_CTX is None:
        for _d in ("viscdf_round39", "viscdf_round38", "viscdf_round37", "viscdf_round36", "viscdf_round35", "viscdf_round34", "viscdf_round33", "viscdf_round32"):
            p = str(WT / "experiments" / _d)
            if p not in sys.path:
                sys.path.insert(0, p)
        import a1_safety_forensics39 as sf
        import p5_amendment_safety_metrics39 as sm
        from cube_measure32 import CENTERS
        fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
        urdf_pts = sm.dense_urdf_surface_points(sf.FROZEN_URDF)
        _P3_CUBE_CTX = (fk, urdf_pts, sf.MOVING_LINKS, CENTERS)
    return _P3_CUBE_CTX


def cube_surface_dist_m(q: np.ndarray, cid: int) -> float:
    fk, urdf_pts, moving_links, centers = get_p3_cube_context()
    vc = centers[int(cid)]
    best = 1e9
    for lk in moving_links:
        T = fk.link_pose(lk, q)
        pw = urdf_pts[lk] @ T[:3, :3].T + T[:3, 3]
        excess = np.maximum(np.abs(pw - vc) - 0.025, 0.0)
        d = float(np.linalg.norm(excess, axis=1).min())
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    return best


def bjt_now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def disk_v2_gb() -> float:
    return json.loads(MONITOR.read_text())["project_upper_bytes"] / 1e9


def load_10_gen_dev_scenes() -> Dict[int, dict]:
    """Load strictly the 10 GEN-dev scenes (4 hard_original_dev + 6 simple_dev). Zero test scenes."""
    cat = json.loads((STUDY / "viscdf_round37/P3/dev_scene_catalog.json").read_text())
    p4 = json.loads((STUDY / "viscdf_round38/P4/p4_dev_validation.json").read_text())
    p4_by_lay = {int(r["layout"]): r for r in p4["layouts"]}
    win_by_lay = {}
    for w in cat["windows"]:
        lay = int(w["layout"])
        if lay in ALLOWED_DEV_LAYOUTS and lay not in win_by_lay:
            win_by_lay[lay] = w

    scenes: Dict[int, dict] = {}
    for diff, key in (("hard", "hard_original_dev"), ("easy", "simple_dev")):
        for entry in cat[key]:
            lay = int(entry["layout"] if isinstance(entry, dict) else entry)
            assert lay in ALLOWED_DEV_LAYOUTS, f"FORBIDDEN non-dev layout: {lay}"
            pr = p4_by_lay[lay]
            wr = win_by_lay[lay]
            world_p = Path(wr["world"])
            assert world_p.is_file(), f"Missing dev world file: {world_p}"
            scenes[lay] = {
                "layout": lay,
                "scene": f"sc{lay:02d}",
                "difficulty": diff,
                "category": pr["category"],
                "verdict": pr["verdict"],
                "world": str(world_p),
                "q_start": [float(x) for x in wr["q_start"]],
                "q_goal_eval": [float(x) for x in pr["q_goal_eval"]],
            }
    assert set(scenes.keys()) == ALLOWED_DEV_LAYOUTS and len(scenes) == 10
    return scenes


def get_window_geometry_lib():
    """Singleton loader for frozen C++ window_geometry.so (exact mainline UNKNOWN clearance)."""
    global _WG_LIB, _MASK_IDS
    if _WG_LIB is None:
        ct.CDLL(str(ROOT / "devel/lib/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)
        lib = ct.CDLL(str(WG_SO))
        lib.wg_error.restype = ct.c_char_p
        arr_f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        arr_u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        arr_i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        lib.wg_init.argtypes = [ct.c_char_p]
        lib.wg_batch.argtypes = [arr_f, ct.c_int, arr_u, arr_i, ct.c_int, arr_f, arr_i, arr_i]
        if lib.wg_init(str(WG_URDF).encode()):
            raise RuntimeError(f"wg_init failed: {lib.wg_error().decode()}")
        mask = json.loads(FIXED_MOUNT_JSON.read_text())
        ids = np.array([np.ravel_multi_index(v["index"], (38, 38, 23)) for v in mask["voxels"]], dtype=np.int32)
        assert len(set(ids.tolist())) == 22, f"Expected 22 FIXED_MOUNT cells, got {len(ids)}"
        _WG_LIB = lib
        _MASK_IDS = np.ascontiguousarray(ids, dtype=np.int32)
    return _WG_LIB, _MASK_IDS


def prepare_r43_gazebo_launch() -> Path:
    """Create a temporary /tmp launch file identical to frozen gazebo_velocity_control.launch
    except injecting frozen libc618_contact_journal.so via extra_gazebo_args (0 edits to FROZEN_TREE).
    """
    launch_p = Path("/tmp/r43_gazebo_velocity_with_contacts.launch")
    xml = f"""<launch>
  <arg name="world_file" default="$(find arm_description)/worlds/maixsense_empty.world" />
  <arg name="robot_urdf" default="$(find arm_description)/urdf/Arm.urdf" />
  <arg name="enable_rgb" default="false" />
  <arg name="model_name" default="care_arm" />
  <arg name="paused" default="false" />
  <arg name="use_sim_time" default="true" />
  <arg name="gazebo_gui" default="false" />
  <arg name="verbose" default="false" />

  <include file="$(find arm_description)/launch/load_robot_description.launch">
    <arg name="robot_urdf" value="$(arg robot_urdf)" />
    <arg name="enable_rgb" value="$(arg enable_rgb)" />
  </include>

  <env name="ROSCONSOLE_CONFIG_FILE"
       value="$(find arm_description)/config/rosconsole_gazebo_direct_velocity.conf" />

  <include file="$(find gazebo_ros)/launch/empty_world.launch">
    <arg name="world_name" value="$(arg world_file)" />
    <arg name="extra_gazebo_args" value="--seed $(optenv CARE_SIM_SEED 2026112620) -s {CONTACT_SO}" />
    <arg name="paused" value="$(arg paused)" />
    <arg name="use_sim_time" value="$(arg use_sim_time)" />
    <arg name="gui" value="$(arg gazebo_gui)" />
    <arg name="verbose" value="$(arg verbose)" />
  </include>

  <node pkg="gazebo_ros" type="spawn_model" name="spawn_care_arm" output="screen"
        args="-urdf -param robot_description -model $(arg model_name) -x 0.0 -y 0.0 -z 0.0 -R 0.0 -P 0.0 -Y 0.0" />

  <rosparam file="$(find arm_description)/config/controllers.yaml" command="load" />
  <node pkg="controller_manager" type="spawner" name="controller_spawner" ns="/care_arm" output="screen"
        args="joint_state_controller arm_group_velocity_controller" />
  <node pkg="robot_state_publisher" type="robot_state_publisher" name="robot_state_publisher" output="screen">
    <remap from="joint_states" to="/care_arm/joint_states" />
  </node>
</launch>
"""
    launch_p.write_text(xml, encoding="utf-8")
    return launch_p


def write_r43_recorder_script(path: Path) -> None:
    """Recorder writing 100 Hz joint trajectory (js_trace.npz) + exact C++ 33212-cell uint8 map snapshots
    from /care_planner/diagnostics/tracking_evidence (bit-identical to mainline window_score.py),
    with automatic fallback to /care_planner/confidence_map/points.
    """
    code = r'''#!/usr/bin/env python3
import signal, sys
from pathlib import Path
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import JointState, PointCloud2

JOINTS = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]
ORIGIN = np.array([-0.95, -0.95, 0.0], dtype=np.float64)
SHAPE = (38, 38, 23)

out_dir = Path(sys.argv[1])
t_js, q_js, dq_js = [], [], []
t_map, grids = [], []
got_native_grid = False
last_map_s = -1e9
stop_flag = False

def _sig(_s, _f):
    global stop_flag
    stop_flag = True
    rospy.signal_shutdown("sig")

signal.signal(signal.SIGINT, _sig)
signal.signal(signal.SIGTERM, _sig)

def js_cb(msg):
    nm = dict(zip(msg.name, range(len(msg.name))))
    if not all(j in nm for j in JOINTS):
        return
    q = [float(msg.position[nm[j]]) for j in JOINTS]
    dq = [float(msg.velocity[nm[j]]) if len(msg.velocity) > nm[j] else 0.0 for j in JOINTS]
    t_ns = msg.header.stamp.to_nsec() or rospy.Time.now().to_nsec()
    t_js.append(t_ns)
    q_js.append(q)
    dq_js.append(dq)

def tracking_grid_cb(msg):
    global got_native_grid, last_map_s
    t_ns = msg.header.stamp.to_nsec() or rospy.Time.now().to_nsec()
    t_s = t_ns * 1e-9
    if t_s - last_map_s < 0.25 and got_native_grid:
        return
    fields = {f.name: f for f in msg.fields}
    if "state" not in fields:
        return
    field = fields["state"]
    if (msg.height, msg.width, field.count) != SHAPE:
        return
    state = np.ndarray(
        SHAPE, np.uint8, buffer=msg.data, offset=field.offset,
        strides=(msg.row_step, msg.point_step, 1),
    ).copy().reshape(-1)
    got_native_grid = True
    t_map.append(t_ns)
    grids.append(state)
    last_map_s = t_s

def map_points_cb(msg):
    global last_map_s
    if got_native_grid:
        return
    t_ns = msg.header.stamp.to_nsec() or rospy.Time.now().to_nsec()
    t_s = t_ns * 1e-9
    if t_s - last_map_s < 0.45:
        return
    fnames = [f.name for f in msg.fields]
    if "confidence" not in fnames or "occupancy" not in fnames:
        return
    pts = list(pc2.read_points(msg, field_names=("x", "y", "z", "confidence", "occupancy"), skip_nans=True))
    grid = np.zeros(SHAPE, dtype=np.uint8)
    if pts:
        arr = np.asarray(pts, dtype=np.float64)
        ijk = np.rint((arr[:, :3] - ORIGIN[None, :]) / 0.05).astype(np.int32)
        ok = (
            (ijk[:, 0] >= 0) & (ijk[:, 0] < SHAPE[0]) &
            (ijk[:, 1] >= 0) & (ijk[:, 1] < SHAPE[1]) &
            (ijk[:, 2] >= 0) & (ijk[:, 2] < SHAPE[2])
        )
        ijk = ijk[ok]
        conf = arr[ok, 3]
        occ = arr[ok, 4]
        free_m = (conf > 0.5) & (occ <= 0.5)
        occ_m = (conf > 0.5) & (occ > 0.5)
        if np.any(free_m):
            fi = ijk[free_m]
            grid[fi[:, 0], fi[:, 1], fi[:, 2]] = 1
        if np.any(occ_m):
            oi = ijk[occ_m]
            grid[oi[:, 0], oi[:, 1], oi[:, 2]] = 2
    t_map.append(t_ns)
    grids.append(grid.reshape(-1))
    last_map_s = t_s

rospy.init_node("r43_recorder", anonymous=True, disable_signals=True)
rospy.Subscriber("/care_arm/joint_states", JointState, js_cb, queue_size=200, tcp_nodelay=True)
rospy.Subscriber("/care_planner/diagnostics/tracking_evidence", PointCloud2, tracking_grid_cb, queue_size=4, tcp_nodelay=True)
rospy.Subscriber("/care_planner/confidence_map/points", PointCloud2, map_points_cb, queue_size=2, tcp_nodelay=True)
try:
    while not stop_flag and not rospy.is_shutdown():
        try:
            rospy.sleep(0.05)
        except rospy.ROSInterruptException:
            break
finally:
    if t_js:
        np.savez_compressed(
            out_dir / "js_trace.npz",
            t_ns=np.asarray(t_js, dtype=np.int64),
            q=np.asarray(q_js, dtype=np.float64),
            dq=np.asarray(dq_js, dtype=np.float64),
        )
    if t_map:
        np.savez_compressed(
            out_dir / "map_grids.npz",
            t_ns=np.asarray(t_map, dtype=np.int64),
            grids=np.asarray(grids, dtype=np.uint8),
            native_grid=np.asarray([1 if got_native_grid else 0], dtype=np.uint8),
        )
'''
    path.write_text(code, encoding="utf-8")


def parse_contacts_csv(csv_path: Path, arm_ns: int, cutoff_ns: int) -> Tuple[int, Optional[int]]:
    """Return (contact_frames_in_window, first_contact_sim_ns) from libc618_contact_journal.so."""
    if not csv_path.is_file():
        return 0, None
    cnt_frames = 0
    first_ns = None
    with csv_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            try:
                sim_ns = int(parts[1])
                c = int(parts[2])
            except ValueError:
                continue
            if arm_ns <= sim_ns <= cutoff_ns and c > 0:
                cnt_frames += 1
                if first_ns is None:
                    first_ns = sim_ns
    return cnt_frames, first_ns


def score_window_offline(
    win_dir: Path,
    scene: dict,
    node_status: dict,
    window_s: float = 60.0,
) -> dict:
    """Compute exact mainline arrival, Gazebo contacts, UNKNOWN<5mm (window_geometry.so), and stuck metric."""
    arm_ns = int(node_status.get("arm_clock_ns") or 0)
    end_ns = int(node_status.get("end_clock_ns") or (arm_ns + int(window_s * 1e9)))
    cutoff_ns = min(end_ns, arm_ns + int(window_s * 1e9))

    # 1. Exact moving-link Gazebo contacts from libc618_contact_journal.so (contacts.pbstream + contacts.csv)
    contact_frames, first_contact_ns = scan_moving_contacts(win_dir / "contacts", arm_ns, cutoff_ns)
    has_contact = (contact_frames > 0) or bool(node_status.get("contact_detected_realtime", False))
    if first_contact_ns is None and node_status.get("first_contact_sim_ns") is not None:
        first_contact_ns = int(node_status["first_contact_sim_ns"])

    # 2. Exact mainline arrival evaluation on recorded joint_states trajectory (EE pos<=20mm & ori<=0.20rad held >=0.10s)
    q_goal = np.asarray(scene["q_goal_eval"], dtype=np.float64)
    _, T_ee_g, _, _ = fk_np(q_goal)
    x_g = T_ee_g[:3, 3]
    R_g = T_ee_g[:3, :3]

    js_p = win_dir / "js_trace.npz"
    map_p = win_dir / "map_grids.npz"
    reached_raw = False
    arrival_sim_s = None
    init_q_dist = node_status.get("init_q_dist_rad")
    min_q_dist = node_status.get("min_q_dist_rad")
    final_q_dist = node_status.get("final_q_dist_rad")
    q_dist_reduction = float(node_status.get("q_dist_reduction_frac") or 0.0)
    unknown_min_mm = None
    unknown_min_signed_mm = None
    unknown_start_mm = None
    unk_lt_5mm_duration_s = 0.0
    first_unk_lt_5mm_sim_s = None
    unk_cube_motion_s = 0.0
    n_js_eval = 0
    n_maps = 0

    if js_p.is_file():
        with np.load(js_p) as z:
            t_all = z["t_ns"]
            q_all = z["q"]
            dq_all = z["dq"] if "dq" in z else np.zeros_like(q_all)
        # Restrict strictly to [arm_ns, cutoff_ns] (or up to first contact if contact occurred)
        eff_hi = min(cutoff_ns, first_contact_ns) if (has_contact and first_contact_ns is not None) else cutoff_ns
        m = (t_all >= arm_ns) & (t_all <= eff_hi)
        t_w = t_all[m]
        q_w = q_all[m]
        dq_w = dq_all[m]
        n_js_eval = int(len(t_w))
        if n_js_eval > 0:
            q_dists = np.linalg.norm(q_w - q_goal[None, :], axis=1)
            init_q_dist = float(q_dists[0])
            min_q_dist = float(np.min(q_dists))
            final_q_dist = float(q_dists[-1])
            q_dist_reduction = (init_q_dist - min_q_dist) / init_q_dist if init_q_dist > 1e-6 else 0.0

            hold_start_ns = None
            req_hold_ns = 100_000_000  # 0.10 s exact mainline hold
            for ti, qi in zip(t_w, q_w):
                _, T_ee, _, _ = fk_np(qi)
                pe = float(np.linalg.norm(x_g - T_ee[:3, 3]))
                oe = float(np.linalg.norm(rotation_error_axis_angle(T_ee[:3, :3], R_g)))
                if pe <= 0.020 and oe <= 0.200:
                    if hold_start_ns is None:
                        hold_start_ns = int(ti)
                    if int(ti) - hold_start_ns >= req_hold_ns:
                        reached_raw = True
                        arrival_sim_s = (hold_start_ns - arm_ns) * 1e-9
                        break
                else:
                    hold_start_ns = None

            # 3. Exact mainline UNKNOWN<5mm distance via frozen window_geometry.so + 22 FIXED_MOUNT mask cells
            if map_p.is_file():
                with np.load(map_p) as mz:
                    t_m = mz["t_ns"]
                    g_m = mz["grids"]
                n_maps = int(len(t_m))
                if n_maps > 0:
                    lib, mask_ids = get_window_geometry_lib()
                    idx = np.clip(np.searchsorted(t_m, t_w, side="right") - 1, 0, n_maps - 1)
                    dists = np.empty(n_js_eval, dtype=np.float64)
                    cells = np.empty(n_js_eval, dtype=np.int32)
                    links = np.empty(n_js_eval, dtype=np.int32)
                    bounds = np.r_[0, np.flatnonzero(np.diff(idx)) + 1, n_js_eval]
                    for lo_i, hi_i in zip(bounds[:-1], bounds[1:]):
                        q_chunk = np.ascontiguousarray(q_w[lo_i:hi_i], dtype=np.float64)
                        g_chunk = np.ascontiguousarray(g_m[idx[lo_i]], dtype=np.uint8)
                        d_chunk = np.empty(hi_i - lo_i, dtype=np.float64)
                        c_chunk = np.empty(hi_i - lo_i, dtype=np.int32)
                        l_chunk = np.empty(hi_i - lo_i, dtype=np.int32)
                        rc = lib.wg_batch(q_chunk, hi_i - lo_i, g_chunk, mask_ids, len(mask_ids), d_chunk, c_chunk, l_chunk)
                        if rc != 0:
                            raise RuntimeError(f"wg_batch error: {lib.wg_error().decode()}")
                        dists[lo_i:hi_i] = d_chunk
                        cells[lo_i:hi_i] = c_chunk
                        links[lo_i:hi_i] = l_chunk
                    unknown_min_signed_mm = round(float(np.min(dists)) * 1000.0, 2)
                    unknown_min_mm = round(max(0.0, float(np.min(dists))) * 1000.0, 2)
                    unknown_start_mm = round(float(dists[0]) * 1000.0, 2)
                    # Q4 graded metrics: <5mm cumulative duration, first <5mm sim time, & R40 P3 UNKNOWN cube motion time
                    if n_js_eval >= 2:
                        dts = np.clip(np.diff(t_w) * 1e-9, 0.0, 0.05)
                        dts = np.append(dts, float(np.median(dts)))
                    else:
                        dts = np.array([0.01], dtype=np.float64)
                    lt5_mask = dists < 0.005
                    unk_lt_5mm_duration_s = round(float(np.sum(dts[lt5_mask])), 3)
                    if np.any(lt5_mask):
                        first_i = int(np.flatnonzero(lt5_mask)[0])
                        first_unk_lt_5mm_sim_s = round((int(t_w[first_i]) - arm_ns) * 1e-9, 3)
                    # Exact Round 40 P3 inside-UNKNOWN-cube motion time (max|dq| >= 0.01 and cube_surface_dist == 0.0)
                    inside_mov_s = 0.0
                    for k_i in range(n_js_eval):
                        if float(np.max(np.abs(dq_w[k_i]))) < 0.01:
                            continue
                        dc = float(dists[k_i])
                        if dc <= 0.0434:
                            if dc <= 0.0 or cube_surface_dist_m(q_w[k_i], int(cells[k_i])) == 0.0:
                                inside_mov_s += float(dts[k_i])
                    unk_cube_motion_s = round(inside_mov_s, 3)

    success = bool(reached_raw and not has_contact)
    unk_below_5mm = bool(unknown_min_signed_mm is not None and unknown_min_signed_mm < 5.0)
    stuck = bool((not success) and (q_dist_reduction < 0.10))
    return {
        "success": success,
        "reached_raw": reached_raw,
        "arrival_sim_s": round(float(arrival_sim_s), 3) if success and arrival_sim_s is not None else None,
        "arrival_sim_s_raw": round(float(arrival_sim_s), 3) if arrival_sim_s is not None else None,
        "contact": has_contact,
        "contact_frames": int(contact_frames),
        "first_contact_sim_s": round((first_contact_ns - arm_ns) * 1e-9, 3) if first_contact_ns is not None else None,
        "unknown_min_mm": unknown_min_mm,
        "unknown_min_signed_mm": unknown_min_signed_mm,
        "unknown_start_mm": unknown_start_mm,
        "unk_below_5mm": unk_below_5mm,
        "unk_lt_5mm_duration_s": unk_lt_5mm_duration_s,
        "first_unk_lt_5mm_sim_s": first_unk_lt_5mm_sim_s,
        "unk_cube_motion_s": unk_cube_motion_s,
        "stuck": stuck,
        "q_dist_reduction_lt_10pct_raw": bool(q_dist_reduction < 0.10),
        "init_q_dist_rad": None if init_q_dist is None else round(float(init_q_dist), 4),
        "min_q_dist_rad": None if min_q_dist is None else round(float(min_q_dist), 4),
        "final_q_dist_rad": None if final_q_dist is None else round(float(final_q_dist), 4),
        "q_dist_reduction_frac": round(float(q_dist_reduction), 4),
        "n_js_eval": n_js_eval,
        "n_maps": n_maps,
    }


def run_one_window(job: dict, scenes: Dict[int, dict], window_s: float = 60.0) -> dict:
    """Run one isolated Gazebo window, score it, clean raw streams, and persist window_summary.json."""
    tag = job["tag"]
    method = job["method"]
    lay = int(job["layout"])
    scene = scenes[lay]
    cfg = job["config"]

    win_dir = OUT43 / "windows" / tag
    sum_p = win_dir / "window_summary.json"
    if sum_p.is_file():
        prev = json.loads(sum_p.read_text())
        if prev.get("completed_valid"):
            return prev

    d_pre = disk_v2_gb()
    if d_pre > 92.0:
        raise RuntimeError(f"HARD STOP: disk_v2={d_pre:.3f}GB > 92.0 GB before {tag}")

    win_dir.mkdir(parents=True, exist_ok=True)
    contact_dir = win_dir / "contacts"
    if contact_dir.exists():
        import shutil
        shutil.rmtree(contact_dir)
    contact_dir.mkdir(parents=True, exist_ok=True)

    rec_script = OUT43 / "r43_recorder.py"
    write_r43_recorder_script(rec_script)
    gz_launch = prepare_r43_gazebo_launch()
    setup_cmd, prior_yaml = b3.prepare_isolated_frozen_env()

    port_ros = 11361 + (abs(hash(tag)) % 40)
    port_gz = 11461 + (abs(hash(tag)) % 40)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port_ros}"
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port_gz}"
    env["CARE_SIM_SEED"] = "2026112620"
    env["CARE_DIAGNOSTIC_PRIOR_CELL_FILTER"] = str(STUDY / "612_round14/matched_prior_1227.json")
    env["CARE_WORLD_CONTACT_DIRECTORY"] = str(contact_dir)
    env["ROS_LOG_DIR"] = f"/tmp/r43_ros_log_{tag}"

    procs: List[subprocess.Popen] = []
    blocker = None
    t_total_0 = time.monotonic()

    try:
        # 1. roscore
        p_core = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roscore -p {port_ros}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "roscore.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_core)
        time.sleep(2.5)

        # 2. Gazebo + frozen CARE arm + libc618_contact_journal.so
        p_gz = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec roslaunch '{gz_launch}' "
             f"world_file:='{scene['world']}' gazebo_gui:=false enable_rgb:=false"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "gazebo.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_gz)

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

        # 3. Frozen tof_fusion + confidence_map + rate limiter
        p_tof = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roslaunch care_confidence_map tof_fusion_self_filter.launch"],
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
        arm_token = f"r43_{tag}_{int(time.time_ns())}"
        env["CARE_BENCHMARK_ARM_TOKEN"] = arm_token
        procs.extend(b3.start_frozen_ray_bridge(setup_cmd, env, win_dir, arm_token))

        # 4. Recorder
        p_rec = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -Bu '{rec_script}' '{win_dir}'"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "recorder.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_rec)
        time.sleep(1.0)

        # 5. External baseline node with exact C3 config switches + real-time contact CSV
        contact_csv = contact_dir / "contacts.csv"
        if method == "borelli_2024":
            node_script = EXT_DIR / "borelli_2024/b3_borelli_ros_node.py"
            extra_flags = (
                f"--unknown-mode {cfg['unknown_mode']} "
                f"--margin-mode {cfg['margin_mode']} "
                f"--goal-mode {cfg['goal_mode']} "
                f"--contact-csv '{contact_csv}'"
            )
        else:
            node_script = EXT_DIR / "renz_nbt/b3_nbt_ros_node.py"
            extra_flags = (
                f"--unknown-mode {cfg['unknown_mode']} "
                f"--tof-mode {cfg['tof_mode']} "
                f"--poi-mode {cfg['poi_mode']} "
                f"--contact-csv '{contact_csv}'"
            )

        p_node = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec /usr/bin/python3 -Bu '{node_script}' "
             f"--q-goal '{json.dumps(scene['q_goal_eval'])}' --out-dir '{win_dir}' --window-s {window_s} {extra_flags}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "baseline_node.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_node)
        try:
            p_node.wait(timeout=max(120.0, window_s * 12.0))
        except subprocess.TimeoutExpired:
            blocker = "baseline_node_wall_timeout"
            b3.kill_pgrp(p_node)

        # Stop recorder cleanly so it flushes npz files
        try:
            os.killpg(os.getpgid(p_rec.pid), signal.SIGINT)
            p_rec.wait(timeout=8.0)
        except Exception:
            b3.kill_pgrp(p_rec)
    except Exception as exc:
        if blocker is None:
            blocker = f"{type(exc).__name__}: {exc}"
    finally:
        for p in reversed(procs):
            b3.kill_pgrp(p)
        subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
        subprocess.run(["rm", "-rf", f"/tmp/r43_ros_log_{tag}"])
        time.sleep(1.5)

    total_wall_s = round(time.monotonic() - t_total_0, 2)
    status_p = win_dir / "smoke_node_status.json"
    node_status = json.loads(status_p.read_text()) if status_p.is_file() else {}
    scored = score_window_offline(win_dir, scene, node_status, window_s=window_s) if node_status else {"success": False, "contact": False, "unk_below_5mm": False, "stuck": True}

    completed_valid = bool(
        blocker is None
        and node_status.get("stopped_cleanly")
        and scored.get("n_js_eval", 0) > 5
        and scored.get("n_maps", 0) > 0
    )

    # Immediately clean raw data streams after scoring (per Round 43 R rule)
    import shutil
    if contact_dir.exists():
        shutil.rmtree(contact_dir, ignore_errors=True)
    for fn in (
        "js_trace.npz", "map_grids.npz", "low_level_reference_state.csv",
        "gazebo.log", "tof_fusion.log", "confidence_map.log", "roscore.log",
        "limiter.log", "recorder.log", "baseline_node.log",
    ):
        (win_dir / fn).unlink(missing_ok=True)

    summary = {
        "tag": tag,
        "stage": job["stage"],
        "method": method,
        "combo": job["combo"],
        "config": cfg,
        "layout": lay,
        "scene": scene["scene"],
        "difficulty": scene["difficulty"],
        "repeat": job.get("repeat", 1),
        "completed_valid": completed_valid,
        "blocker": blocker,
        "total_wall_s": total_wall_s,
        "p0": {
            "wall_s": node_status.get("wall_s"),
            "sim_s": node_status.get("sim_s"),
            "mean_rtf": node_status.get("mean_rtf"),
            "compute_wall_s": node_status.get("compute_wall_s"),
            "compute_sim_s": node_status.get("compute_sim_s"),
            "compute_rtf": node_status.get("compute_rtf"),
            "step_count": node_status.get("step_count"),
            "step_ms_p50": node_status.get("step_ms_p50"),
            "step_ms_p95": node_status.get("step_ms_p95"),
            "motion_during_compute": node_status.get("motion_during_compute"),
            "prev_cmd_norm_during_compute_p50": node_status.get("prev_cmd_norm_during_compute_p50"),
            "stop_reason": node_status.get("stop_reason"),
        },
        "outcome": scored,
        "finished_beijing": bjt_now(),
    }
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def rank_combos(rows: List[dict], combos_order: List[str]) -> List[dict]:
    """Rank combinations per Round 43 rule:
      1. success_count DESC
      2. unk_below_5mm_count ASC
      3. median_arrival_sim_s ASC (inf if no successes)
    """
    by_c: Dict[str, List[dict]] = {c: [] for c in combos_order}
    for r in rows:
        by_c[r["combo"]].append(r)

    stats = []
    for c in combos_order:
        rs = by_c[c]
        n = len(rs)
        succ = sum(1 for r in rs if r["outcome"]["success"])
        unk5 = sum(1 for r in rs if r["outcome"]["unk_below_5mm"])
        cont = sum(1 for r in rs if r["outcome"]["contact"])
        stuck = sum(1 for r in rs if r["outcome"]["stuck"])
        arr_times = [r["outcome"]["arrival_sim_s"] for r in rs if r["outcome"]["success"] and r["outcome"]["arrival_sim_s"] is not None]
        med_arr = round(float(np.median(arr_times)), 2) if arr_times else None
        stats.append({
            "combo": c,
            "n": n,
            "success": succ,
            "unk_lt_5mm": unk5,
            "contact": cont,
            "stuck": stuck,
            "median_arrival_s": med_arr,
            "_sort_key": (-succ, unk5, float("inf") if med_arr is None else med_arr, c),
        })
    stats.sort(key=lambda x: x["_sort_key"])
    for rank_i, st in enumerate(stats, 1):
        st["rank"] = rank_i
        st.pop("_sort_key", None)
    return stats


def make_shuffled_schedule(stage: str, jobs: List[dict], seed_offset: int) -> Tuple[List[dict], str]:
    sched_dir = OUT43 / "schedules"
    sched_dir.mkdir(parents=True, exist_ok=True)
    sched_p = sched_dir / f"{stage}_schedule.json"
    if sched_p.is_file():
        doc = json.loads(sched_p.read_text())
        return doc["jobs"], doc["schedule_sha256"]
    rng = random.Random(SHUFFLE_SEED + seed_offset)
    shuffled = list(jobs)
    rng.shuffle(shuffled)
    for idx, j in enumerate(shuffled, 1):
        j["slot"] = idx
    payload = json.dumps(shuffled, indent=2, ensure_ascii=False).encode("utf-8")
    sh = sha256_bytes(payload)
    doc = {
        "stage": stage,
        "seed": SHUFFLE_SEED + seed_offset,
        "total_windows": len(shuffled),
        "created_beijing": bjt_now(),
        "schedule_sha256": sh,
        "jobs": shuffled,
    }
    sched_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return shuffled, sh


def run_stage_jobs(stage: str, jobs: List[dict], scenes: Dict[int, dict], seed_offset: int, window_s: float = 60.0) -> List[dict]:
    shuffled, sh = make_shuffled_schedule(stage, jobs, seed_offset)
    print(f"\n=== STAGE {stage} ({len(shuffled)} windows, sched_sha={sh[:12]}) ===", flush=True)
    results = []
    for i, job in enumerate(shuffled, 1):
        # Allow 1 automatic facility retry if completed_valid is False
        res = run_one_window(job, scenes, window_s=window_s)
        if not res.get("completed_valid"):
            print(f"  RETRY {stage} {i}/{len(shuffled)} {job['tag']} (blocker={res.get('blocker')})", flush=True)
            (OUT43 / "windows" / job["tag"] / "window_summary.json").unlink(missing_ok=True)
            res = run_one_window(job, scenes, window_s=window_s)
        results.append(res)
        o = res["outcome"]
        p0 = res["p0"]
        print(
            f"  [{stage} {i:02d}/{len(shuffled):02d}] {job['tag']:34s} | "
            f"succ={int(o['success'])} cont={int(o['contact'])} unk5={int(o['unk_below_5mm'])} "
            f"arr={o['arrival_sim_s']}s wall={res['total_wall_s']}s rtf={p0['mean_rtf']} stop={p0['stop_reason']}",
            flush=True,
        )
    return results


def build_p1_s1_jobs() -> Tuple[List[dict], List[str]]:
    combos = []
    jobs = []
    for t2 in ("A", "B", "C"):
        for t3 in ("A", "B", "C"):
            c = f"NBT-2{t2}+3{t3}"
            combos.append(c)
            for lay in STEP1_LAYOUTS:
                jobs.append({
                    "stage": "P1_step1",
                    "method": "renz_nbt",
                    "combo": c,
                    "config": {"unknown_mode": "A", "tof_mode": t2, "poi_mode": t3},
                    "layout": lay,
                    "repeat": 1,
                    "tag": f"r43_p1s1_nbt_A_{t2}_{t3}_sc{lay:02d}_r1",
                })
    return jobs, combos


def build_p1_s2_jobs(top2: List[str], all_layouts: List[int]) -> List[dict]:
    jobs = []
    for c in top2:
        # c format: NBT-2X+3Y
        t2, t3 = c[5], c[8]
        for rep in (1, 2):
            for lay in all_layouts:
                jobs.append({
                    "stage": "P1_step2",
                    "method": "renz_nbt",
                    "combo": c,
                    "config": {"unknown_mode": "A", "tof_mode": t2, "poi_mode": t3},
                    "layout": lay,
                    "repeat": rep,
                    "tag": f"r43_p1s2_nbt_A_{t2}_{t3}_sc{lay:02d}_r{rep}",
                })
    return jobs


def build_p2_s1_jobs() -> Tuple[List[dict], List[str]]:
    combos = []
    jobs = []
    for m2 in ("A", "B", "C"):
        for g3 in ("A", "B", "C"):
            c = f"Bor-2{m2}+3{g3}"
            combos.append(c)
            for lay in STEP1_LAYOUTS:
                jobs.append({
                    "stage": "P2_step1",
                    "method": "borelli_2024",
                    "combo": c,
                    "config": {"unknown_mode": "A", "margin_mode": m2, "goal_mode": g3},
                    "layout": lay,
                    "repeat": 1,
                    "tag": f"r43_p2s1_bor_A_{m2}_{g3}_sc{lay:02d}_r1",
                })
    return jobs, combos


def build_p2_s2_jobs(top2: List[str], all_layouts: List[int]) -> List[dict]:
    jobs = []
    for c in top2:
        # c format: Bor-2X+3Y
        m2, g3 = c[5], c[8]
        for rep in (1, 2):
            for lay in all_layouts:
                jobs.append({
                    "stage": "P2_step2",
                    "method": "borelli_2024",
                    "combo": c,
                    "config": {"unknown_mode": "A", "margin_mode": m2, "goal_mode": g3},
                    "layout": lay,
                    "repeat": rep,
                    "tag": f"r43_p2s2_bor_A_{m2}_{g3}_sc{lay:02d}_r{rep}",
                })
    return jobs


def build_p3_jobs(win_nbt: str, win_bor: str, all_layouts: List[int]) -> List[dict]:
    t2, t3 = win_nbt[5], win_nbt[8]
    m2, g3 = win_bor[5], win_bor[8]
    jobs = []
    for lay in all_layouts:
        jobs.append({
            "stage": "P3_contract",
            "method": "renz_nbt",
            "combo": f"NBT-1B+2{t2}+3{t3}",
            "config": {"unknown_mode": "B", "tof_mode": t2, "poi_mode": t3},
            "layout": lay,
            "repeat": 1,
            "tag": f"r43_p3_nbt_B_{t2}_{t3}_sc{lay:02d}_r1",
        })
        jobs.append({
            "stage": "P3_contract",
            "method": "borelli_2024",
            "combo": f"Bor-1D+2{m2}+3{g3}",
            "config": {"unknown_mode": "D", "margin_mode": m2, "goal_mode": g3},
            "layout": lay,
            "repeat": 1,
            "tag": f"r43_p3_bor_D_{m2}_{g3}_sc{lay:02d}_r1",
        })
    return jobs


def aggregate_p0(all_rows: List[dict]) -> dict:
    out = {}
    for meth in ("renz_nbt", "borelli_2024"):
        rs = [r for r in all_rows if r["method"] == meth and r.get("completed_valid")]
        walls = [float(r["p0"]["wall_s"]) for r in rs if r["p0"].get("wall_s") is not None]
        tot_walls = [float(r["total_wall_s"]) for r in rs if r.get("total_wall_s") is not None]
        tot_sim = sum(float(r["p0"]["sim_s"] or 0.0) for r in rs)
        tot_w = sum(float(r["p0"]["wall_s"] or 0.0) for r in rs)
        tot_csim = sum(float(r["p0"]["compute_sim_s"] or 0.0) for r in rs)
        tot_cw = sum(float(r["p0"]["compute_wall_s"] or 0.0) for r in rs)
        s_p50 = [float(r["p0"]["step_ms_p50"]) for r in rs if r["p0"].get("step_ms_p50") is not None]
        s_p95 = [float(r["p0"]["step_ms_p95"]) for r in rs if r["p0"].get("step_ms_p95") is not None]
        cmd_n = [float(r["p0"]["prev_cmd_norm_during_compute_p50"] or 0.0) for r in rs]
        out[meth] = {
            "n_windows": len(rs),
            "armed_wall_s_p50": round(float(np.percentile(walls, 50)), 2) if walls else None,
            "armed_wall_s_p95": round(float(np.percentile(walls, 95)), 2) if walls else None,
            "total_wall_s_p50": round(float(np.percentile(tot_walls, 50)), 2) if tot_walls else None,
            "total_wall_s_p95": round(float(np.percentile(tot_walls, 95)), 2) if tot_walls else None,
            "mean_rtf": round(tot_sim / tot_w, 4) if tot_w > 1e-6 else None,
            "compute_rtf": round(tot_csim / tot_cw, 4) if tot_cw > 1e-6 else None,
            "step_ms_p50_median": round(float(np.median(s_p50)), 2) if s_p50 else None,
            "step_ms_p95_median": round(float(np.median(s_p95)), 2) if s_p95 else None,
            "motion_during_compute": "按上一指令继续运动",
            "prev_cmd_norm_p50": round(float(np.median(cmd_n)), 4) if cmd_n else None,
        }
    return out


def run_dry_run(scenes: Dict[int, dict]) -> None:
    """No-sim full-chain dry run verifying scenes, window_geometry.so, contact parsing, and ranking."""
    assert len(scenes) == 10 and set(scenes.keys()) == ALLOWED_DEV_LAYOUTS
    assert CONTACT_SO.is_file() and WG_SO.is_file() and WG_URDF.is_file() and FIXED_MOUNT_JSON.is_file()
    # Test window_geometry.so on all-FREE vs all-UNKNOWN
    lib, mask_ids = get_window_geometry_lib()
    q = np.zeros((2, 7), dtype=np.float64)
    g_unk = np.zeros(33212, dtype=np.uint8)
    g_free = np.ones(33212, dtype=np.uint8)
    d_u, c_u, l_u = np.empty(2), np.empty(2, dtype=np.int32), np.empty(2, dtype=np.int32)
    d_f, c_f, l_f = np.empty(2), np.empty(2, dtype=np.int32), np.empty(2, dtype=np.int32)
    assert lib.wg_batch(q, 2, g_unk, mask_ids, 22, d_u, c_u, l_u) == 0
    assert lib.wg_batch(q, 2, g_free, mask_ids, 22, d_f, c_f, l_f) == 0
    assert float(d_u[0]) < 0.05 and float(d_f[0]) > 1.0, f"Unexpected wg_batch outputs: unk={d_u[0]}, free={d_f[0]}"
    # Test tie-break ranking
    fake = [
        {"combo": "C1", "outcome": {"success": True, "unk_below_5mm": True, "contact": False, "stuck": False, "arrival_sim_s": 5.0}},
        {"combo": "C2", "outcome": {"success": True, "unk_below_5mm": False, "contact": False, "stuck": False, "arrival_sim_s": 8.0}},
        {"combo": "C3", "outcome": {"success": True, "unk_below_5mm": False, "contact": False, "stuck": False, "arrival_sim_s": 4.0}},
    ]
    rk = rank_combos(fake, ["C1", "C2", "C3"])
    assert [x["combo"] for x in rk] == ["C3", "C2", "C1"], f"Bad tie-break rank: {rk}"
    # Test launch template creation
    lp = prepare_r43_gazebo_launch()
    assert lp.is_file() and str(CONTACT_SO) in lp.read_text()
    print(
        f"R43_DRY_RUN_PASS scenes=10 (4H/6E) wg_so_ok (d_unk={d_u[0]*1000:.1f}mm, d_free={d_f[0]*1000:.1f}mm) "
        f"tiebreak_ok launch_ok disk_v2={disk_v2_gb():.3f}GB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sanity-sc04", action="store_true")
    ap.add_argument("--stage", choices=["p1_s1", "p1_s2", "p2_s1", "p2_s2", "p3", "q5", "all"], default="all")
    ap.add_argument("--window-s", type=float, default=60.0)
    args = ap.parse_args()

    OUT43.mkdir(parents=True, exist_ok=True)
    scenes = load_10_gen_dev_scenes()
    all_layouts = sorted(scenes.keys())

    if args.dry_run:
        run_dry_run(scenes)
        return

    if args.sanity_sc04:
        job = {
            "stage": "SANITY",
            "method": "borelli_2024",
            "combo": "Bor-2A+3A",
            "config": {"unknown_mode": "A", "margin_mode": "A", "goal_mode": "A"},
            "layout": 4,
            "repeat": 0,
            "tag": "r43_sanity_sc04_bor_A_A_A",
        }
        (OUT43 / "windows" / job["tag"] / "window_summary.json").unlink(missing_ok=True)
        res = run_one_window(job, scenes, window_s=args.window_s)
        print("R43_SANITY_SC04:", json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        assert res["completed_valid"] and res["outcome"]["success"] and not res["outcome"]["contact"]
        assert res["outcome"]["unknown_start_mm"] is not None and res["outcome"]["unknown_start_mm"] >= 10.0, (
            f"Startup prior check failed: unknown_start_mm={res['outcome']['unknown_start_mm']}"
        )
        print("R43_SANITY_SC04_PASS", flush=True)
        return

    t_all_0 = time.monotonic()
    all_rows: List[dict] = []

    # P1 Step 1 (45 NBT windows)
    if args.stage in ("p1_s1", "all"):
        jobs, combos = build_p1_s1_jobs()
        rows = run_stage_jobs("P1_step1", jobs, scenes, seed_offset=101, window_s=args.window_s)
        ranked = rank_combos(rows, combos)
        top2 = [r["combo"] for r in ranked[:2]]
        (OUT43 / "P1_step1_summary.json").write_text(
            json.dumps({"stage": "P1_step1", "ranked": ranked, "top2": top2, "windows": rows}, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"P1_STEP1_DONE top2={top2}", flush=True)
        all_rows.extend(rows)

    # P1 Step 2 (40 NBT windows)
    if args.stage in ("p1_s2", "all"):
        p1s1 = json.loads((OUT43 / "P1_step1_summary.json").read_text())
        top2 = p1s1["top2"]
        jobs = build_p1_s2_jobs(top2, all_layouts)
        rows = run_stage_jobs("P1_step2", jobs, scenes, seed_offset=102, window_s=args.window_s)
        ranked = rank_combos(rows, top2)
        winner = ranked[0]["combo"]
        (OUT43 / "P1_step2_summary.json").write_text(
            json.dumps({"stage": "P1_step2", "ranked": ranked, "winner": winner, "windows": rows}, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"P1_STEP2_DONE winner={winner}", flush=True)
        all_rows.extend(rows)

    # P2 Step 1 (45 Borelli windows)
    if args.stage in ("p2_s1", "all"):
        jobs, combos = build_p2_s1_jobs()
        rows = run_stage_jobs("P2_step1", jobs, scenes, seed_offset=201, window_s=args.window_s)
        ranked = rank_combos(rows, combos)
        top2 = [r["combo"] for r in ranked[:2]]
        (OUT43 / "P2_step1_summary.json").write_text(
            json.dumps({"stage": "P2_step1", "ranked": ranked, "top2": top2, "windows": rows}, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"P2_STEP1_DONE top2={top2}", flush=True)
        all_rows.extend(rows)

    # P2 Step 2 (40 Borelli windows)
    if args.stage in ("p2_s2", "all"):
        p2s1 = json.loads((OUT43 / "P2_step1_summary.json").read_text())
        top2 = p2s1["top2"]
        jobs = build_p2_s2_jobs(top2, all_layouts)
        rows = run_stage_jobs("P2_step2", jobs, scenes, seed_offset=202, window_s=args.window_s)
        ranked = rank_combos(rows, top2)
        winner = ranked[0]["combo"]
        (OUT43 / "P2_step2_summary.json").write_text(
            json.dumps({"stage": "P2_step2", "ranked": ranked, "winner": winner, "windows": rows}, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"P2_STEP2_DONE winner={winner}", flush=True)
        all_rows.extend(rows)

    # Q5: Borelli contract supplement (Bor-1D+2A+3A on all 10 GEN-dev scenes x 1 rep)
    if args.stage == "q5":
        jobs = [
            {
                "stage": "Q5_bor_contract_2A3A",
                "method": "borelli_2024",
                "combo": "Bor-1D+2A+3A",
                "config": {"unknown_mode": "D", "margin_mode": "A", "goal_mode": "A"},
                "layout": lay,
                "repeat": 1,
                "tag": f"r43b_q5_bor_D_A_A_sc{lay:02d}_r1",
            }
            for lay in all_layouts
        ]
        rows = run_stage_jobs("Q5_bor_contract_2A3A", jobs, scenes, seed_offset=4305, window_s=args.window_s)
        ranked = rank_combos(rows, ["Bor-1D+2A+3A"])
        out43b = STUDY / "viscdf_round43b"
        out43b.mkdir(parents=True, exist_ok=True)
        (out43b / "Q5_bor_1D_2A_3A_summary.json").write_text(
            json.dumps({"stage": "Q5_bor_contract_2A3A", "ranked": ranked, "windows": rows}, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"Q5_DONE ranked={ranked}", flush=True)
        return

    # P3 Contract Sample (20 windows: 10 NBT-1B + 10 Borelli-1D)
    if args.stage in ("p3", "all"):
        win_nbt = json.loads((OUT43 / "P1_step2_summary.json").read_text())["winner"]
        win_bor = json.loads((OUT43 / "P2_step2_summary.json").read_text())["winner"]
        jobs = build_p3_jobs(win_nbt, win_bor, all_layouts)
        rows = run_stage_jobs("P3_contract", jobs, scenes, seed_offset=301, window_s=args.window_s)
        combos_p3 = [f"NBT-1B+2{win_nbt[5]}+3{win_nbt[8]}", f"Bor-1D+2{win_bor[5]}+3{win_bor[8]}"]
        ranked = rank_combos(rows, combos_p3)
        (OUT43 / "P3_contract_summary.json").write_text(
            json.dumps({"stage": "P3_contract", "ranked": ranked, "windows": rows}, indent=2, ensure_ascii=False) + "\n"
        )
        print(f"P3_CONTRACT_DONE ranked={ranked}", flush=True)
        all_rows.extend(rows)

    if args.stage == "all":
        # Re-load all 5 stage summaries for complete P0 aggregation
        merged = []
        for fn in ("P1_step1_summary.json", "P1_step2_summary.json", "P2_step1_summary.json", "P2_step2_summary.json", "P3_contract_summary.json"):
            p = OUT43 / fn
            if p.is_file():
                merged.extend(json.loads(p.read_text())["windows"])
        p0_agg = aggregate_p0(merged)
        doc = {
            "round": 43,
            "completed_beijing": bjt_now(),
            "total_windows": len(merged),
            "total_wall_s": round(time.monotonic() - t_all_0, 1),
            "post_disk_v2_gb": round(disk_v2_gb(), 3),
            "p0_by_method": p0_agg,
        }
        (OUT43 / "R43_master_summary.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        print(f"R43_ALL_DONE windows={len(merged)} total_wall_h={doc['total_wall_s']/3600:.2f}h disk_v2={doc['post_disk_v2_gb']}GB", flush=True)


if __name__ == "__main__":
    main()
