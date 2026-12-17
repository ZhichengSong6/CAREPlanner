#!/usr/bin/env python3
"""B3 Live ROS Noetic Node for Borelli et al. (arXiv:2412.04649v1, Dec 2024).

Strictly NOLEAK: reads ONLY /care_arm/joint_states and /care_planner/perception/tof_fused_filtered
(plus frozen q_goal_eval via CLI). Uses paper defaults for all controversial items:
  - Instantaneous ToF point cloud P_hat (no voxel map, no UNKNOWN modeling)
  - Original activation band d_min=0.20 m, Delta=0.20 m
  - Priority 2: 6-DoF EE pose goal (Eqs. 7-9) in null space of Priority 1 whole-body avoidance.
Publishes 100 Hz desired joint velocities to /care_planner/execution/tracker_velocity_desired
and logs reference trajectory to low_level_reference_state.csv for safety forensics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Float64MultiArray

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "borelli_2024"))

from borelli_core import (
    BorelliTaskPriorityController,
    SlidingPointCloudBuffer,
    assemble_borelli_obstacles,
    filter_robot_model_alg1,
    find_min_distance_pair_alg2,
    rotation_error_axis_angle,
)
from care_arm_kinematics import JOINT_NAMES, Q_MAX_EXEC, Q_MIN_EXEC, fk_np, point_jacobian_np


class BorelliRosNode:
    def __init__(
        self,
        q_goal_eval: np.ndarray,
        out_dir: Path,
        window_s: float = 60.0,
        unknown_mode: str = "A",
        margin_mode: str = "A",
        goal_mode: str = "A",
    ) -> None:
        self.q_goal = np.asarray(q_goal_eval, dtype=np.float64).reshape(7)
        _, T_ee_g, _, _ = fk_np(self.q_goal)
        self.x_goal = T_ee_g[:3, 3].copy()
        self.R_goal = T_ee_g[:3, :3].copy()
        self.out_dir = Path(out_dir)
        self.window_s = float(window_s)
        self.unknown_mode = str(unknown_mode).upper()
        self.margin_mode = str(margin_mode).upper()
        self.goal_mode = str(goal_mode).upper()

        self.ctrl = BorelliTaskPriorityController(
            dof=7, lambda_s=1.5, lambda_p=1.2, lambda_o=1.0, lambda_j=1.0,
            damping=0.05, qdot_max=0.6,
            margin_mode=self.margin_mode, goal_mode=self.goal_mode,
        )
        self.history_buf = SlidingPointCloudBuffer(window_s=2.0, voxel_res=0.025) if self.unknown_mode == "B" else None
        self.lock = threading.Lock()
        self.q_cur: Optional[np.ndarray] = None
        self.q_init: Optional[np.ndarray] = None
        self.cloud_pts = np.zeros((0, 3), dtype=np.float64)
        self.map_occ_pts = np.zeros((0, 3), dtype=np.float64)
        self.map_unk_pts = np.zeros((0, 3), dtype=np.float64)
        self.cloud_msgs = 0
        self.map_msgs = 0
        self.js_msgs = 0
        self.cmd_msgs = 0
        self.max_disp_rad = 0.0
        self.max_activation = 0.0
        self.min_obs_dist = float("inf")
        self.stopped_cleanly = False
        self.stop_reason = "running"

        self.pub_vel = rospy.Publisher("/care_planner/execution/tracker_velocity_desired", Float64MultiArray, queue_size=1)
        self.sub_js = rospy.Subscriber("/care_arm/joint_states", JointState, self._js_cb, queue_size=1, tcp_nodelay=True)
        self.sub_pc = rospy.Subscriber("/care_planner/perception/tof_fused_filtered", PointCloud2, self._pc_cb, queue_size=1, tcp_nodelay=True)
        self.sub_map = (
            rospy.Subscriber("/care_planner/confidence_map/points", PointCloud2, self._map_cb, queue_size=1, tcp_nodelay=True)
            if self.unknown_mode in ("C", "D")
            else None
        )

    def _js_cb(self, msg: JointState) -> None:
        name_map = dict(zip(msg.name, msg.position))
        if not all(jn in name_map for jn in JOINT_NAMES):
            return
        q = np.array([name_map[jn] for jn in JOINT_NAMES], dtype=np.float64)
        with self.lock:
            self.q_cur = q
            if self.q_init is None:
                self.q_init = q.copy()
            else:
                self.max_disp_rad = max(self.max_disp_rad, float(np.max(np.abs(q - self.q_init))))
            self.js_msgs += 1

    def _pc_cb(self, msg: PointCloud2) -> None:
        pts = list(pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True))
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3) if pts else np.zeros((0, 3), dtype=np.float64)
        with self.lock:
            self.cloud_pts = arr
            self.cloud_msgs += 1

    def _map_cb(self, msg: PointCloud2) -> None:
        fnames = [f.name for f in msg.fields]
        has_conf = "confidence" in fnames and "occupancy" in fnames
        fields = ("x", "y", "z", "confidence", "occupancy") if has_conf else ("x", "y", "z")
        pts = list(pc2.read_points(msg, field_names=fields, skip_nans=True))
        if not pts:
            with self.lock:
                self.map_msgs += 1
            return
        arr = np.asarray(pts, dtype=np.float64)
        if has_conf:
            conf = arr[:, 3]
            occ = arr[:, 4]
            occ_p = arr[(conf > 0.5) & (occ > 0.5), :3]
            unk_p = arr[conf <= 0.5, :3]
        else:
            occ_p = arr[:, :3]
            unk_p = np.zeros((0, 3), dtype=np.float64)
        with self.lock:
            self.map_occ_pts = occ_p
            self.map_unk_pts = unk_p
            self.map_msgs += 1

    def run(self) -> None:
        # Wait for initial joint state & first perception cloud
        t_wait = time.monotonic()
        while not rospy.is_shutdown():
            with self.lock:
                ready = self.q_cur is not None and self.cloud_msgs > 0
            if ready or (time.monotonic() - t_wait) > 25.0:
                break
            time.sleep(0.05)

        t_arm_ns = rospy.Time.now().to_nsec()
        (self.out_dir / "node_arm_clock.json").write_text(json.dumps({"arm_clock_ns": int(t_arm_ns)}) + "\n")

        ref_csv = (self.out_dir / "low_level_reference_state.csv").open("w", newline="")
        writer = csv.writer(ref_csv)
        writer.writerow(["sim_ns"] + [f"q_ref_{i}" for i in range(7)] + [f"qd_cmd_{i}" for i in range(7)])

        q_ref = None
        last_sim_s = rospy.Time.now().to_sec()
        goal_hold_s = 0.0
        rate = rospy.Rate(100.0)
        try:
            while not rospy.is_shutdown():
                now_ns = rospy.Time.now().to_nsec()
                elapsed_s = (now_ns - t_arm_ns) * 1e-9
                if elapsed_s >= self.window_s:
                    self.stop_reason = "window_60s_complete"
                    break
                with self.lock:
                    q = None if self.q_cur is None else self.q_cur.copy()
                    pts_raw = self.cloud_pts.copy()
                    map_occ = self.map_occ_pts.copy()
                    map_unk = self.map_unk_pts.copy()
                if q is None:
                    rate.sleep()
                    continue
                if q_ref is None:
                    q_ref = q.copy()

                cur_sim_s = now_ns * 1e-9
                frames, T_ee, _, capsules = fk_np(q)
                p_inst = filter_robot_model_alg1(np.zeros((0, 3)), pts_raw, capsules, eps=0.025, z_floor_min=0.03)
                p_hat = assemble_borelli_obstacles(
                    self.unknown_mode, p_inst, sim_s=cur_sim_s, history_buf=self.history_buf,
                    map_occ_pts=map_occ, map_unk_pts=map_unk, z_floor_min=0.03,
                )
                d_curr, mp_r, amp_l, l_idx = find_min_distance_pair_alg2(p_hat, capsules, control_points_only=None)
                if math.isfinite(d_curr):
                    self.min_obs_dist = min(self.min_obs_dist, float(d_curr))
                J_mp_lin = point_jacobian_np(frames, l_idx, mp_r)[:3, :] if (l_idx >= 0 and mp_r is not None) else None
                J_ee = point_jacobian_np(frames, 6, T_ee[:3, 3])

                # Check EE arrival tolerance (20 mm pos, 0.20 rad ori, 0.5 s hold)
                pos_err = float(np.linalg.norm(self.x_goal - T_ee[:3, 3]))
                ori_err = float(np.linalg.norm(rotation_error_axis_angle(T_ee[:3, :3], self.R_goal)))
                dt_sim = max(0.0, min(0.05, cur_sim_s - last_sim_s))
                last_sim_s = cur_sim_s

                if pos_err <= 0.020 and ori_err <= 0.20:
                    goal_hold_s += dt_sim
                    q_dot = np.zeros(7, dtype=np.float64)
                    act = 0.0
                    if goal_hold_s >= 0.5:
                        self.stop_reason = "goal_tolerance_hold"
                        break
                else:
                    goal_hold_s = 0.0
                    q_dot, act = self.ctrl.step(
                        d_curr, mp_r, amp_l, J_mp_lin,
                        T_ee[:3, 3], T_ee[:3, :3], self.x_goal, self.R_goal, J_ee,
                        q_cur=q, q_goal=self.q_goal,
                    )
                    # Enforce native execution joint limits
                    q_next = q + 0.05 * q_dot
                    q_dot = np.where((q_next < Q_MIN_EXEC) & (q_dot < 0), 0.0, q_dot)
                    q_dot = np.where((q_next > Q_MAX_EXEC) & (q_dot > 0), 0.0, q_dot)

                self.max_activation = max(self.max_activation, float(act))
                q_ref = np.clip(q_ref + dt_sim * q_dot, Q_MIN_EXEC, Q_MAX_EXEC)
                msg = Float64MultiArray(data=q_dot.tolist())
                self.pub_vel.publish(msg)
                self.cmd_msgs += 1
                writer.writerow([now_ns] + [round(float(x), 6) for x in q_ref] + [round(float(x), 6) for x in q_dot])
                try:
                    rate.sleep()
                except rospy.ROSInterruptException:
                    break
        finally:
            # Clean stop: publish zero velocity
            zero = Float64MultiArray(data=[0.0] * 7)
            for _ in range(15):
                if rospy.is_shutdown():
                    break
                self.pub_vel.publish(zero)
                time.sleep(0.02)
            self.stopped_cleanly = True
            ref_csv.close()
            summary = {
                "method": "borelli_2024",
                "js_msgs": self.js_msgs,
                "perception_msgs": self.cloud_msgs,
                "cmd_msgs": self.cmd_msgs,
                "max_disp_rad": round(self.max_disp_rad, 4),
                "max_activation": round(self.max_activation, 4),
                "min_perceived_obs_m": None if not math.isfinite(self.min_obs_dist) else round(self.min_obs_dist, 4),
                "stopped_cleanly": self.stopped_cleanly,
                "stop_reason": self.stop_reason,
                "arm_clock_ns": int(t_arm_ns),
                "end_clock_ns": int(rospy.Time.now().to_nsec()),
            }
            (self.out_dir / "smoke_node_status.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q-goal", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window-s", type=float, default=60.0)
    ap.add_argument("--unknown-mode", choices=["A", "B", "C", "D"], default="A")
    ap.add_argument("--margin-mode", choices=["A", "B", "C"], default="A")
    ap.add_argument("--goal-mode", choices=["A", "B", "C"], default="A")
    args = ap.parse_args()
    rospy.init_node("b3_borelli_2024_node", anonymous=False)
    node = BorelliRosNode(
        np.array(json.loads(args.q_goal), dtype=np.float64),
        Path(args.out_dir),
        args.window_s,
        unknown_mode=args.unknown_mode,
        margin_mode=args.margin_mode,
        goal_mode=args.goal_mode,
    )
    node.run()


if __name__ == "__main__":
    main()
