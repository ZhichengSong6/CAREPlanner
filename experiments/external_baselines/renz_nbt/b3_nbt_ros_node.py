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
from std_msgs.msg import Float64MultiArray

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from care_arm_kinematics import JOINT_NAMES, Q_MAX_EXEC, Q_MIN_EXEC, fk_np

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
    ) -> None:
        self.q_goal = np.asarray(q_goal_eval, dtype=np.float64).reshape(7)
        _, T_ee_g, _, _ = fk_np(self.q_goal)
        self.poi_world = T_ee_g[:3, 3].copy()
        self.out_dir = Path(out_dir)
        self.window_s = float(window_s)
        self.unknown_mode = str(unknown_mode).upper()
        self.tof_mode = str(tof_mode).upper()
        self.poi_mode = str(poi_mode).upper()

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
        self.max_disp_rad = 0.0
        self.u_cmd = np.zeros(7, dtype=np.float64)
        self.stop_event = threading.Event()
        self.stopped_cleanly = False
        self.stop_reason = "running"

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
        self.sub_js = rospy.Subscriber("/care_arm/joint_states", JointState, self._js_cb, queue_size=1, tcp_nodelay=True)
        self.sub_map = rospy.Subscriber("/care_planner/confidence_map/points", PointCloud2, self._map_cb, queue_size=1, tcp_nodelay=True)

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
        # Downsample free_pts for lightweight IPC while keeping all occ_pts (up to 400)
        if len(free_p) > 400:
            free_p = free_p[:: max(1, len(free_p) // 400)]
        if len(occ_p) > 400:
            occ_p = occ_p[:: max(1, len(occ_p) // 400)]
        with self.lock:
            self.free_pts = free_p
            self.occ_pts = occ_p
            self.map_msgs += 1

    def _planner_loop(self) -> None:
        u_prev = np.zeros(7, dtype=np.float64)
        while not self.stop_event.is_set() and not rospy.is_shutdown():
            with self.lock:
                q = None if self.q_cur is None else self.q_cur.copy()
                fp = self.free_pts.copy()
                op = self.occ_pts.copy()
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
                self.worker.stdin.write(json.dumps(req) + "\n")
                self.worker.stdin.flush()
                while True:
                    ln = self.worker.stdout.readline()
                    if not ln:
                        return
                    if ln.strip().startswith("{"):
                        resp = json.loads(ln)
                        break
                u_new = np.asarray(resp["u_cmd"], dtype=np.float64).reshape(7)
                u_prev = u_new
                with self.lock:
                    self.u_cmd = u_new
                    self.solve_count += 1
                    self.solve_ms_list.append(float(resp.get("solve_ms", 0.0)))
            except Exception:
                return
            time.sleep(0.02)

    def run(self) -> None:
        t_wait = time.monotonic()
        while not rospy.is_shutdown():
            with self.lock:
                ready = self.q_cur is not None and self.map_msgs > 0
            if ready or (time.monotonic() - t_wait) > 25.0:
                break
            time.sleep(0.05)

        t_arm_ns = rospy.Time.now().to_nsec()
        (self.out_dir / "node_arm_clock.json").write_text(json.dumps({"arm_clock_ns": int(t_arm_ns)}) + "\n")

        planner_thr = threading.Thread(target=self._planner_loop, daemon=True)
        planner_thr.start()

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
                    q_dot = self.u_cmd.copy()
                if q is None:
                    rate.sleep()
                    continue
                if q_ref is None:
                    q_ref = q.copy()

                cur_sim_s = now_ns * 1e-9
                dt_sim = max(0.0, min(0.05, cur_sim_s - last_sim_s))
                last_sim_s = cur_sim_s

                # Check goal tolerance (joint err <= 0.05 rad or EE pos <= 20 mm)
                _, T_ee, _, _ = fk_np(q)
                pos_err = float(np.linalg.norm(self.poi_world - T_ee[:3, 3]))
                j_err = float(np.max(np.abs(self.q_goal - q)))
                if j_err <= 0.05 or pos_err <= 0.020:
                    goal_hold_s += dt_sim
                    q_dot = np.zeros(7, dtype=np.float64)
                    if goal_hold_s >= 0.5:
                        self.stop_reason = "goal_tolerance_hold"
                        break
                else:
                    goal_hold_s = 0.0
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
            self.stop_event.set()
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
            summary = {
                "method": "renz_nbt",
                "js_msgs": self.js_msgs,
                "perception_msgs": self.map_msgs,
                "cmd_msgs": self.cmd_msgs,
                "ipopt_solves": self.solve_count,
                "ipopt_solve_ms_p50": round(float(np.median(self.solve_ms_list)), 2) if self.solve_ms_list else None,
                "max_disp_rad": round(self.max_disp_rad, 4),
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
    ap.add_argument("--unknown-mode", choices=["A", "B"], default="A")
    ap.add_argument("--tof-mode", choices=["A", "B", "C"], default="A")
    ap.add_argument("--poi-mode", choices=["A", "B", "C"], default="A")
    args = ap.parse_args()
    rospy.init_node("b3_renz_nbt_node", anonymous=False)
    node = RenzNBTRosNode(
        np.array(json.loads(args.q_goal), dtype=np.float64),
        Path(args.out_dir),
        args.window_s,
        unknown_mode=args.unknown_mode,
        tof_mode=args.tof_mode,
        poi_mode=args.poi_mode,
    )
    node.run()


if __name__ == "__main__":
    main()
