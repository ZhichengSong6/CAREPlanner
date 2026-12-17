#!/usr/bin/env python3
"""SPD-3 R1 Arm 3 Separate-Process Background Load (exact OcclusionReroute.map_cb + RouteProposer.propose)."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

_SYS_DIST = "/usr/lib/python3/dist-packages"
if _SYS_DIST not in sys.path and os.path.isdir(_SYS_DIST):
    sys.path.append(_SYS_DIST)

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
sys.path.insert(0, str(FROZEN_TREE / "src/care_visibility_cdf/scripts"))
sys.path.insert(0, str(FROZEN_TREE / "src/care_collision_cdf/scripts"))

import rospy
import torch
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from occupied_occlusion import RouteProposer

import ctypes as _ct
_FROZEN_KNOWN_GROUND_SO = str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libknown_ground.so")
_orig_cdll = _ct.CDLL


def _patched_cdll(name, *args, **kwargs):
    if isinstance(name, str) and name.endswith("libknown_ground.so") and not os.path.exists(name):
        name = _FROZEN_KNOWN_GROUND_SO
    return _orig_cdll(name, *args, **kwargs)


_ct.CDLL = _patched_cdll

DEFAULT_Q_MIN = np.asarray([-2.617, -1.570, -2.094, -2.094, -3.141, -1.570, -3.141], dtype=float)
DEFAULT_Q_MAX = np.asarray([2.617, 1.570, 2.094, 2.094, 3.141, 1.570, 3.141], dtype=float)


class SeparateBgReroute:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.occupied = np.empty((0, 3), dtype=float)
        self.busy = False
        self.gen = 0
        self.map_msgs = 0
        self.routes_started = 0
        self.proposer = RouteProposer(
            FROZEN_TREE,
            FROZEN_TREE / "src/arm_description/urdf/Arm.urdf",
            torch.device("cpu"),
            occupied_resolution=0.05,
            occupied_margin=0.0,
        )
        self.sub_map = rospy.Subscriber(
            "/care_planner/confidence_map/points",
            PointCloud2,
            self.map_cb,
            queue_size=1,
            buff_size=8 * 1024 * 1024,
        )
        self.sub_trig = rospy.Subscriber(
            "/spd3_r1/trigger_build_route",
            String,
            self.trig_cb,
            queue_size=16,
        )
        self.pub_ready = rospy.Publisher("/spd3_r1/bg_ready", String, queue_size=1, latch=True)
        self.pub_ready.publish(String(data="ready"))

    def map_cb(self, msg: PointCloud2) -> None:
        # Exact OcclusionReroute.map_cb body from frozen occlusion_reroute_runtime.py:61-75
        if msg.header.frame_id != "base_link" or msg.height != 1:
            return
        fields = {f.name: f for f in msg.fields}
        names = ["x", "y", "z", "occupancy", "hit_count", "hit_sensor_mask"]
        if any(n not in fields for n in names):
            return
        formats = {7: "f4", 6: "u4"}
        byte = ">" if msg.is_bigendian else "<"
        try:
            dtype = np.dtype(
                dict(
                    names=names,
                    formats=[byte + formats[fields[n].datatype] for n in names],
                    offsets=[fields[n].offset for n in names],
                    itemsize=msg.point_step,
                )
            )
            a = np.frombuffer(msg.data, dtype=dtype, count=msg.width)
            mask = (a["occupancy"] > 0.5) & (a["hit_count"] > 0) & (a["hit_sensor_mask"] > 0)
            occupied = np.column_stack([a[n][mask] for n in names[:3]]).astype(float)
            if not np.isfinite(occupied).all():
                return
        except (ValueError, KeyError, TypeError):
            return
        with self.lock:
            self.occupied = occupied
            self.map_msgs += 1

    def _run_route(self, start: np.ndarray, goal: np.ndarray, occ: np.ndarray, gen: int) -> None:
        try:
            self.proposer.propose(start, goal, DEFAULT_Q_MIN, DEFAULT_Q_MAX, occ, [], gen, wall_budget=1.5)
        except Exception:
            pass
        finally:
            with self.lock:
                self.busy = False

    def trig_cb(self, msg: String) -> None:
        payload = json.loads(msg.data)
        start = np.asarray(payload["q_start"], dtype=float).reshape(7)
        goal = np.asarray(payload["q_task"], dtype=float).reshape(7)
        with self.lock:
            if self.busy:
                return
            self.busy = True
            self.gen += 1
            gen = self.gen
            occ = self.occupied.copy()
            if occ.shape[0] == 0:
                occ = np.asarray([[0.35, 0.0, 0.45]], dtype=float)
            self.routes_started += 1
        threading.Thread(target=self._run_route, args=(start, goal, occ, gen), daemon=True).start()


def main() -> None:
    rospy.init_node("spd3_r1_bg_proc", anonymous=True)
    SeparateBgReroute()
    rospy.spin()


if __name__ == "__main__":
    main()
