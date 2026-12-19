#!/usr/bin/env python3
"""B3 Live ROS Noetic Node for Renz NBT (ICRA 2025, mhp4hri @ 09925546).

Strictly NOLEAK: reads ONLY /care_arm/joint_states and /care_planner/confidence_map/points
(plus frozen q_goal_eval via CLI). Uses paper defaults for all controversial items:
  - UNKNOWN -> info gain only (not collision constraint/potential); only OCCUPIED enters Mohri potential
  - Single end-effector ToF (EE_sensor2_tof_link) for FOV/IDW info gain
  - Fixed POI = EE(q_goal_eval) with constant w_gain = 100.0
Delegates IPOPT 3.14.19 solves to b3_nbt_ipopt_worker.py (viscdf conda env) over stdin/stdout pipe.
Publishes 100 Hz desired velocities to /care_planner/execution/tracker_velocity_desired and logs
reference trajectory to low_level_reference_state.csv for safety forensics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Float64MultiArray, String

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "borelli_2024"))

from borelli_core import rotation_error_axis_angle
from care_arm_kinematics import JOINT_NAMES, Q_MAX_EXEC, Q_MIN_EXEC, fk_np
from pbstream_contact_watcher import RealtimeMovingContactWatcher

VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"


class RenzNBTRosNode:
    def __init__(
        self,
        q_goal_eval: np.ndarray,
        out_dir: Path,
        window_s: float = 60.0,
        unknown_mode: str = "A",
        tof_mode: str = "A",
        poi_mode: str = "A",
        contact_csv: Optional[Path] = None,
        full_window_60s: bool = False,
    ) -> None:
        self.q_goal = np.asarray(q_goal_eval, dtype=np.float64).reshape(7)
        _, T_ee_g, _, _ = fk_np(self.q_goal)
        self.poi_world = T_ee_g[:3, 3].copy()
        self.R_goal = T_ee_g[:3, :3].copy()
        self.out_dir = Path(out_dir)
        self.window_s = float(window_s)
        self.unknown_mode = str(unknown_mode).upper()
        self.tof_mode = str(tof_mode).upper()
        self.poi_mode = str(poi_mode).upper()
        self.contact_csv = Path(contact_csv) if contact_csv else None
        self.full_window_60s = bool(full_window_60s)
        self.arm_token = os.environ.get("CARE_BENCHMARK_ARM_TOKEN", "")
        self.armed_flag = False
        self._topic_stamps_ns = {
            "/care_arm/joint_states": [],
            "/care_planner/confidence_map/points": [],
        }

        self.lock = threading.Lock()
        self.q_cur: Optional[np.ndarray] = None
        self.q_init: Optional[np.ndarray] = None
        self.free_pts = np.zeros((0, 3), dtype=np.float64)
        self.occ_pts = np.zeros((0, 3), dtype=np.float64)
        self.map_msgs = 0
        self.js_msgs = 0
        self.cmd_msgs = 0
        self.solve_count = 0
        self.solve_ms_list = []
        self.step_wall_ms_list = []
        self.compute_wall_s = 0.0
        self.compute_sim_s = 0.0
        self.cmd_norm_during_compute = []
        self.max_disp_rad = 0.0
        self.u_cmd = np.zeros(7, dtype=np.float64)
        self.stop_event = threading.Event()
        self.stopped_cleanly = False
        self.stop_reason = "running"
        self.contact_detected = False
        self.first_contact_sim_ns: Optional[int] = None
        self.init_q_dist: Optional[float] = None
        self.min_q_dist = float("inf")
        self.final_q_dist: Optional[float] = None
        self.min_pos_err = float("inf")
        self.min_ori_err = float("inf")
        self.reached_sim_s: Optional[float] = None

        # Spawn persistent IPOPT 3.14.19 worker
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        self.worker = subprocess.Popen(
            [
                VISCDF_PY, "-Bu", str(BASE_DIR / "renz_nbt/b3_nbt_ipopt_worker.py"),
                "--unknown-mode", self.unknown_mode,
                "--tof-mode", self.tof_mode,
                "--poi-mode", self.poi_mode,
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, env=env,
        )
        # Wait for ready banner (skip IPOPT stdout header lines if any)
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 30.0:
            ln = self.worker.stdout.readline()
            if not ln:
                break
            if ln.strip().startswith("{"):
                obj = json.loads(ln)
                if obj.get("ready"):
                    ready = True
                    break
        if not ready:
            raise RuntimeError("NBT IPOPT worker failed to initialize")

        self.pub_vel = rospy.Publisher("/care_planner/execution/tracker_velocity_desired", Float64MultiArray, queue_size=1)
        self.pub_arm = rospy.Publisher("/care_planner/benchmark/arm", String, queue_size=1, latch=True)
        self.sub_js = rospy.Subscriber("/care_arm/joint_states", JointState, self._js_cb, queue_size=1, tcp_nodelay=True)
        self.sub_map = rospy.Subscriber("/care_planner/confidence_map/points", PointCloud2, self._map_cb, queue_size=1, tcp_nodelay=True)

    def _js_cb(self, msg: JointState) -> None:
        name_map = dict(zip(msg.name, msg.position))
        if not all(jn in name_map for jn in JOINT_NAMES):
            return
        q = np.array([name_map[jn] for jn in JOINT_NAMES], dtype=np.float64)
        with self.lock:
            self.q_cur = q
            if self.armed_flag:
                ts = msg.header.stamp.to_nsec() or rospy.Time.now().to_nsec()
                self._topic_stamps_ns["/care_arm/joint_states"].append(int(ts))
            if self.q_init is None:
                self.q_init = q.copy()
            else:
                self.max_disp_rad = max(self.max_disp_rad, float(np.max(np.abs(q - self.q_init))))
            self.js_msgs += 1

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
            free_p = arr[(conf > 0.5) & (occ <= 0.5), :3]
            occ_p = arr[(conf > 0.5) & (occ > 0.5), :3]
        else:
            free_p = np.zeros((0, 3), dtype=np.float64)
            occ_p = arr[:, :3]
        # Keep all observed FREE cells when unknown_mode=='B' so startup prior & sensor FREE voxels are never lost
        if self.unknown_mode != "B" and len(free_p) > 400:
            free_p = free_p[:: max(1, len(free_p) // 400)]
        if len(occ_p) > 400:
            occ_p = occ_p[:: max(1, len(occ_p) // 400)]
        with self.lock:
            self.free_pts = free_p
            self.occ_pts = occ_p
            self.map_msgs += 1
            if self.armed_flag:
                ts = msg.header.stamp.to_nsec() or rospy.Time.now().to_nsec()
                self._topic_stamps_ns["/care_planner/confidence_map/points"].append(int(ts))

    def _planner_loop(self) -> None:
        u_prev = np.zeros(7, dtype=np.float64)
        while not self.stop_event.is_set() and not rospy.is_shutdown():
            with self.lock:
                q = None if self.q_cur is None else self.q_cur.copy()
                fp = self.free_pts.copy()
                op = self.occ_pts.copy()
                u_active = self.u_cmd.copy()
            if q is None:
                time.sleep(0.05)
                continue
            req = {
                "q": q.tolist(),
                "u_prev": u_prev.tolist(),
                "q_goal": self.q_goal.tolist(),
                "poi": self.poi_world.tolist(),
                "free_pts": fp.tolist(),
                "occ_pts": op.tolist(),
            }
            try:
                t_w0 = time.monotonic()
                t_s0 = rospy.Time.now().to_sec()
                self.worker.stdin.write(json.dumps(req) + "\n")
                self.worker.stdin.flush()
                while True:
                    ln = self.worker.stdout.readline()
                    if not ln:
                        return
                    if ln.strip().startswith("{"):
                        resp = json.loads(ln)
                        break
                t_w1 = time.monotonic()
                t_s1 = rospy.Time.now().to_sec()
                dt_w = max(0.0, t_w1 - t_w0)
                dt_s = max(0.0, t_s1 - t_s0)
                u_new = np.asarray(resp["u_cmd"], dtype=np.float64).reshape(7)
                u_prev = u_new
                with self.lock:
                    self.u_cmd = u_new
                    self.solve_count += 1
                    self.solve_ms_list.append(float(resp.get("solve_ms", 0.0)))
                    self.step_wall_ms_list.append(dt_w * 1000.0)
                    self.compute_wall_s += dt_w
                    self.compute_sim_s += dt_s
                    self.cmd_norm_during_compute.append(float(np.max(np.abs(u_active))))
            except Exception:
                return
            time.sleep(0.02)

    def _check_contact_csv(self, arm_ns: int, fh_state: dict) -> bool:
        if self.contact_csv is None:
            return False
        if fh_state.get("watcher") is None:
            fh_state["watcher"] = RealtimeMovingContactWatcher(self.contact_csv.parent)
        hit_ns = fh_state["watcher"].poll(arm_ns)
        if hit_ns is not None:
            self.contact_detected = True
            self.first_contact_sim_ns = int(hit_ns)
            return True
        return False

    def run(self) -> None:
        t_wait = time.monotonic()
        while not rospy.is_shutdown():
            with self.lock:
                ready = self.q_cur is not None and self.map_msgs > 0
            if ready or (time.monotonic() - t_wait) > 25.0:
                break
            time.sleep(0.05)

        t_arm_ns = rospy.Time.now().to_nsec()
        t_arm_wall = time.monotonic()
        with self.lock:
            self.armed_flag = True
        if self.arm_token:
            self.pub_arm.publish(String(data=self.arm_token))
            time.sleep(0.05)
        (self.out_dir / "node_arm_clock.json").write_text(json.dumps({"arm_clock_ns": int(t_arm_ns)}) + "\n")

        planner_thr = threading.Thread(target=self._planner_loop, daemon=True)
        planner_thr.start()

        ref_csv = (self.out_dir / "low_level_reference_state.csv").open("w", newline="")
        writer = csv.writer(ref_csv)
        writer.writerow(["sim_ns"] + [f"q_ref_{i}" for i in range(7)] + [f"qd_cmd_{i}" for i in range(7)])

        q_ref = None
        last_sim_s = rospy.Time.now().to_sec()
        goal_hold_start_s: Optional[float] = None
        contact_fh_state: dict = {}
        loop_idx = 0
        rate = rospy.Rate(100.0)
        try:
            while not rospy.is_shutdown():
                now_ns = rospy.Time.now().to_nsec()
                elapsed_s = (now_ns - t_arm_ns) * 1e-9
                if elapsed_s >= self.window_s:
                    self.stop_reason = "window_60s_complete"
                    break
                if (loop_idx % 5 == 0) and (not self.contact_detected) and self._check_contact_csv(t_arm_ns, contact_fh_state):
                    if not self.full_window_60s:
                        self.stop_reason = "gazebo_contact_abort"
                        break
                loop_idx += 1
                with self.lock:
                    q = None if self.q_cur is None else self.q_cur.copy()
                    q_dot = self.u_cmd.copy()
                if q is None:
                    rate.sleep()
                    continue
                if q_ref is None:
                    q_ref = q.copy()

                q_dist = float(np.linalg.norm(self.q_goal - q))
                if self.init_q_dist is None:
                    self.init_q_dist = q_dist
                self.min_q_dist = min(self.min_q_dist, q_dist)
                self.final_q_dist = q_dist

                cur_sim_s = now_ns * 1e-9
                dt_sim = max(0.0, min(0.05, cur_sim_s - last_sim_s))
                last_sim_s = cur_sim_s

                # Main-line arrival tolerance: EE pos <= 20 mm AND ori <= 0.20 rad held >= 0.10 s
                _, T_ee, _, _ = fk_np(q)
                pos_err = float(np.linalg.norm(self.poi_world - T_ee[:3, 3]))
                ori_err = float(np.linalg.norm(rotation_error_axis_angle(T_ee[:3, :3], self.R_goal)))
                self.min_pos_err = min(self.min_pos_err, pos_err)
                self.min_ori_err = min(self.min_ori_err, ori_err)
                if pos_err <= 0.020 and ori_err <= 0.20:
                    if goal_hold_start_s is None:
                        goal_hold_start_s = elapsed_s
                    q_dot = np.zeros(7, dtype=np.float64)
                    if (elapsed_s - goal_hold_start_s) >= 0.15:
                        if self.reached_sim_s is None:
                            self.reached_sim_s = goal_hold_start_s
                        if not self.full_window_60s:
                            self.stop_reason = "goal_tolerance_hold"
                            break
                else:
                    goal_hold_start_s = None
                    q_next = q + 0.05 * q_dot
                    q_dot = np.where((q_next < Q_MIN_EXEC) & (q_dot < 0), 0.0, q_dot)
                    q_dot = np.where((q_next > Q_MAX_EXEC) & (q_dot > 0), 0.0, q_dot)

                q_ref = np.clip(q_ref + dt_sim * q_dot, Q_MIN_EXEC, Q_MAX_EXEC)
                self.pub_vel.publish(Float64MultiArray(data=q_dot.tolist()))
                self.cmd_msgs += 1
                writer.writerow([now_ns] + [round(float(x), 6) for x in q_ref] + [round(float(x), 6) for x in q_dot])
                try:
                    rate.sleep()
                except rospy.ROSInterruptException:
                    break
        finally:
            t_end_wall = time.monotonic()
            t_end_ns = rospy.Time.now().to_nsec()
            self.stop_event.set()
            if contact_fh_state.get("watcher") is not None:
                contact_fh_state["watcher"].close()
            zero = Float64MultiArray(data=[0.0] * 7)
            for _ in range(15):
                if rospy.is_shutdown():
                    break
                self.pub_vel.publish(zero)
                time.sleep(0.02)
            try:
                self.worker.stdin.write(json.dumps({"quit": True}) + "\n")
                self.worker.stdin.flush()
                self.worker.wait(timeout=3.0)
            except Exception:
                self.worker.kill()
            self.stopped_cleanly = True
            ref_csv.close()
            wall_s = max(1e-6, t_end_wall - t_arm_wall)
            sim_s = max(0.0, (t_end_ns - t_arm_ns) * 1e-9)
            step_arr = np.asarray(self.step_wall_ms_list, dtype=np.float64) if self.step_wall_ms_list else np.zeros(0)
            q_red = (
                (self.init_q_dist - self.min_q_dist) / self.init_q_dist
                if (self.init_q_dist is not None and self.init_q_dist > 1e-6 and math.isfinite(self.min_q_dist))
                else 0.0
            )
            with self.lock:
                self.armed_flag = False
                topic_liveness = {}
                for tname, stamps in self._topic_stamps_ns.items():
                    s_in = sorted(s for s in stamps if t_arm_ns <= s <= t_end_ns)
                    if not s_in:
                        max_gap = max(0.0, (t_end_ns - t_arm_ns) * 1e-9)
                    else:
                        gaps = [(s_in[0] - t_arm_ns) * 1e-9, (t_end_ns - s_in[-1]) * 1e-9]
                        if len(s_in) >= 2:
                            gaps.extend((s_in[i + 1] - s_in[i]) * 1e-9 for i in range(len(s_in) - 1))
                        max_gap = max(gaps)
                    topic_liveness[tname] = {"armed_count": len(s_in), "max_gap_sim_s": round(float(max_gap), 4)}
            summary = {
                "method": "renz_nbt",
                "topic_liveness": topic_liveness,
                "config": {
                    "unknown_mode": self.unknown_mode,
                    "tof_mode": self.tof_mode,
                    "poi_mode": self.poi_mode,
                },
                "js_msgs": self.js_msgs,
                "perception_msgs": self.map_msgs,
                "cmd_msgs": self.cmd_msgs,
                "ipopt_solves": self.solve_count,
                "ipopt_solve_ms_p50": round(float(np.median(self.solve_ms_list)), 2) if self.solve_ms_list else None,
                "max_disp_rad": round(self.max_disp_rad, 4),
                "stopped_cleanly": self.stopped_cleanly,
                "stop_reason": self.stop_reason,
                "contact_detected_realtime": self.contact_detected,
                "first_contact_sim_ns": self.first_contact_sim_ns,
                "arm_clock_ns": int(t_arm_ns),
                "end_clock_ns": int(t_end_ns),
                "wall_s": round(wall_s, 3),
                "sim_s": round(sim_s, 3),
                "mean_rtf": round(sim_s / wall_s, 4),
                "compute_wall_s": round(self.compute_wall_s, 4),
                "compute_sim_s": round(self.compute_sim_s, 4),
                "compute_rtf": round(self.compute_sim_s / self.compute_wall_s, 4) if self.compute_wall_s > 1e-6 else None,
                "step_count": int(len(step_arr)),
                "step_ms_p50": round(float(np.percentile(step_arr, 50)), 2) if len(step_arr) else None,
                "step_ms_p95": round(float(np.percentile(step_arr, 95)), 2) if len(step_arr) else None,
                "motion_during_compute": "continue_prev_cmd",
                "prev_cmd_norm_during_compute_p50": round(float(np.median(self.cmd_norm_during_compute)), 4) if self.cmd_norm_during_compute else 0.0,
                "reached_sim_s": None if self.reached_sim_s is None else round(self.reached_sim_s, 3),
                "init_q_dist_rad": None if self.init_q_dist is None else round(self.init_q_dist, 4),
                "min_q_dist_rad": None if not math.isfinite(self.min_q_dist) else round(self.min_q_dist, 4),
                "final_q_dist_rad": None if self.final_q_dist is None else round(self.final_q_dist, 4),
                "q_dist_reduction_frac": round(float(q_red), 4),
                "min_pos_err_m": None if not math.isfinite(self.min_pos_err) else round(self.min_pos_err, 4),
                "min_ori_err_rad": None if not math.isfinite(self.min_ori_err) else round(self.min_ori_err, 4),
            }
            (self.out_dir / "smoke_node_status.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q-goal", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window-s", type=float, default=60.0)
    ap.add_argument("--unknown-mode", choices=["A", "B"], default="A")
    ap.add_argument("--tof-mode", choices=["A", "B", "C"], default="A")
    ap.add_argument("--poi-mode", choices=["A", "B", "C"], default="A")
    ap.add_argument("--contact-csv", default="")
    ap.add_argument("--full-window-60s", action="store_true")
    args = ap.parse_args()
    rospy.init_node("b3_renz_nbt_node", anonymous=False)
    node = RenzNBTRosNode(
        np.array(json.loads(args.q_goal), dtype=np.float64),
        Path(args.out_dir),
        args.window_s,
        unknown_mode=args.unknown_mode,
        tof_mode=args.tof_mode,
        poi_mode=args.poi_mode,
        contact_csv=Path(args.contact_csv) if args.contact_csv else None,
        full_window_60s=args.full_window_60s,
    )
    node.run()


if __name__ == "__main__":
    main()
