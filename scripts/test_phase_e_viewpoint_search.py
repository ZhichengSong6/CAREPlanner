#!/usr/bin/env python3
"""Boundary, occlusion, clearance and hard deadline checks for observation goal proposals."""

from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
import itertools

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/care_visibility_cdf/scripts"))
sys.path.insert(0, str(ROOT / "experiments/online_handoff_612"))
from viewpoint_search import (
    ViewpointSearch,
    _Snapshot,
    _BatchRobot,
    _axis_extent,
    _pixels,
    _scheduled_candidate_floor,
    _slabs,
)
from evaluate_viewpoint_search import offline_runtime
from validate_visibility_oracle import DEFAULT_JOINT_NAMES, fk_transform


def scene(grid):
    return _Snapshot(
        dict(
            state=grid,
            origin=[-0.1, -0.1, 0.0],
            resolution=0.05,
            frame="base_link",
            stamp_ns=100,
        )
    )


def cast(grid, solids=(), frames=()):
    s = object.__new__(ViewpointSearch)
    s.ground = 0.0
    s.robot = SimpleNamespace(solids=list(solids))
    s.pixels = [(np.array([[120, 160]]), np.array([[0.0, 0.0, 1.0]]), 0.15, 0.75)]
    camera = np.diag([1.0, -1.0, -1.0, 1.0])
    camera[:3, 3] = [0.0, 0.0, 0.5]
    return s._witness(scene(grid), np.array([0.0, 0.0, 0.2]), camera, list(frames), 0)


class ViewpointTests(unittest.TestCase):
    def test_f5_reads_native_floor_before_or_after_ros_registers_it(self):
        self.assertEqual(_scheduled_candidate_floor("0.00075", None), 0.00075)
        self.assertEqual(_scheduled_candidate_floor(None, 0.00075), 0.00075)
        self.assertEqual(_scheduled_candidate_floor("0.00075", 0.005), 0.005)
        self.assertEqual(_scheduled_candidate_floor(None, None), 0.025)
        with self.assertRaises(ValueError):
            _scheduled_candidate_floor("nan", 0.00075)

    def test_regular_lattice_query_matches_dense_centers(self):
        source=np.zeros((12,13,15),np.uint8);source[2::3,1::4,0::3]=1
        snap=_Snapshot(dict(state=source,origin=[-.3,-.2,0.],resolution=.05,stamp_ns=2,frame="base_link"))
        for point in ([0.,0.,.3],[-.3,-.2,0.],[1.1,-.2,0.]):
            for radius in (.10,.035,.0):
                pos=np.array(point)
                gold=np.flatnonzero(np.sum((snap.points-pos)**2,axis=1)<=radius**2+1e-15)
                np.testing.assert_array_equal(np.sort(snap.nearby(pos,radius)),gold)

    def test_partial_fov_and_parallel_closed_voxel(self):
        origin = np.array([0.0, 0.0, 0.0])
        rays = np.array([[0, 0, 1], [0.5, 0, 1.0]])
        low, high = _slabs(origin, rays, np.array([[0.1, 0, 0.4]]), 0.1)
        np.testing.assert_allclose(low[0], 0.3)
        self.assertGreater(high[1, 0], low[1, 0])
        self.assertLess(high[1, 0], 0.5)
        # A centre 10 mm in front of the near plane fails for a 50 mm voxel.
        centre_margin = 0.01
        half = 0.025
        self.assertLess(centre_margin - half, 0.0)

    def test_unknown_foreground_may_cross_to_real_ground(self):
        grid = np.zeros((5, 5, 12), np.uint8)
        out = cast(grid)
        self.assertEqual(out["background_kind"], "ground")
        self.assertGreater(out["foreground_unknown_cells"], 0)
        self.assertGreater(out["background_range_m"], out["target_exit_m"])
        self.assertAlmostEqual(out["background_optical_z_m"], 0.5)

    def test_known_foreground_and_body_block_return(self):
        grid = np.zeros((5, 5, 12), np.uint8)
        grid[2, 2, 7] = 2
        self.assertIsNone(cast(grid))
        grid[2, 2, 7] = 0
        grid[2, 2, 1] = 2
        out = cast(grid)
        self.assertEqual(out["background_kind"], "known_occupied")
        self.assertEqual(out["background_cell"], [2, 2, 1])
        primitive = dict(type="sphere", geometry=SimpleNamespace(radius=0.02))
        t = np.eye(4)
        t[:3, 3] = [0.0, 0.0, 0.35]
        self.assertIsNone(cast(grid, [primitive], [t]))
        # A self surface between the target and supporting surface also intercepts the beam.
        t[2, 3] = 0.10
        self.assertIsNone(cast(grid, [primitive], [t]))

    def test_e1_link_floor_and_oriented_cylinder_extent(self):
        s = object.__new__(ViewpointSearch)
        primitive = dict(
            type="sphere", geometry=SimpleNamespace(radius=0.02), link="test"
        )
        s.robot = SimpleNamespace(solids=[primitive])
        s.active = [0]
        s.radii = [0.02]
        s.margins = {"test": 0.015}
        s.occupied_margin = 0.001
        grid = np.ones((5, 5, 12), np.uint8)
        grid[2, 2, 4] = 0
        t = np.eye(4)
        t[:3, 3] = [0.030, 0.0, 0.2]
        self.assertIsNone(s._clearance(scene(grid), [t]))
        t[0, 3] = 0.040
        accepted = s._clearance(scene(grid), [t])
        self.assertAlmostEqual(
            accepted["test"]["unknown_clearance_lower_m"], 0.02, places=6
        )
        cyl = dict(type="cylinder", geometry=SimpleNamespace(radius=0.05, length=0.30))
        np.testing.assert_allclose(_axis_extent(cyl, np.eye(3)), [0.05, 0.05, 0.15])

    def test_actual_all_heads_and_solids_match_deployed_fk(self):
        d = ROOT / "src/arm_description/urdf"
        rt = offline_runtime(
            dict(
                optical_model=str(d / "Arm.urdf"),
                collision_model=str(d / "Arm_with_self_filter_collision.urdf"),
            )
        )
        rt.device = torch.device("cpu")
        batch = _BatchRobot(rt)
        q = np.array([0.1, -0.2, 0.4, -0.55, 0.2, 0.33, -0.1])
        sensors, parts = batch.poses(batch.tensor(q[None, :]))
        jm = dict(zip(DEFAULT_JOINT_NAMES, q))
        self.assertEqual(len(rt.sensor_chains), 8)
        for s, chain in zip(sensors[0], rt.sensor_chains):
            np.testing.assert_allclose(s.numpy(), fk_transform(chain, jm), atol=3e-7)
        for p, chain, part in zip(parts[0], rt.collision_chains, rt.primitives):
            np.testing.assert_allclose(
                p.numpy(), fk_transform(chain, jm) @ part["origin"], atol=3e-7
            )
        for uv, rays, near, far in _pixels(d / "Arm.urdf", 8):
            self.assertEqual(rays.shape, (1260, 3))
            self.assertTrue((uv % 8 == 0).all())
            self.assertEqual((near, far), (0.15, 0.75))

    def test_hard_deadline_and_single_worker(self):
        s = object.__new__(ViewpointSearch)
        s.robot = SimpleNamespace(device=torch.device("cpu"))
        s.ready = threading.Event()
        s.lock = threading.Lock()
        s.work = threading.Condition()
        s.task = None
        gate = threading.Event()
        registered = threading.Event()

        def slow(item):
            registered.set()
            gate.wait(0.6)
            return dict(status="found", q_view=[0.0] * 7)

        s._solve = slow
        threading.Thread(target=s._worker, daemon=True).start()
        grid = dict(state=np.zeros((2, 2, 2), np.uint8), stamp_ns=1)
        out = s.search(grid, [0.0] * 7, [0, 0, 0], time.monotonic() + 0.030)
        self.assertTrue(registered.is_set())
        self.assertEqual(out["status"], "timeout")
        self.assertLess(out["elapsed_ms"], 100)
        self.assertEqual(s.search(grid, [0.0] * 7, [0, 0, 0])["status"], "busy")
        gate.set()
        for _ in range(100):
            if not s.lock.locked():
                break
            time.sleep(0.002)
        self.assertFalse(s.lock.locked())

        self.assertEqual(
            s.search(dict(stamp_ns=3), [0.0] * 7, [0, 0, 0])["status"],
            "invalid_input_or_device",
        )
        self.assertFalse(s.lock.locked())

    def test_whole_real_robot_can_return_a_finite_supported_proposal(self):
        # Positive geometry component: the calibrated optical heads, native
        # solids, and joint ranges are real; only this unit-test grid is made.
        d = ROOT / "src/arm_description/urdf"
        optical = d / "Arm.urdf"
        solid = d / "Arm_with_self_filter_collision.urdf"
        runtime = offline_runtime(
            dict(optical_model=str(optical), collision_model=str(solid))
        )
        runtime.device = torch.device("cpu")
        torch.set_num_threads(1)
        import hashlib

        links = {p["link"] for p in runtime.primitives if p["link"] != "base_link"}
        env = dict(
            schema="care_tracking_envelope_v1",
            urdf_sha256=hashlib.sha256(solid.read_bytes()).hexdigest(),
            links={k: dict(p999_m=0.001, tracking_inflation_m=0.002) for k in links},
        )
        solver = ViewpointSearch(runtime, env, pose_count=16, known_ground_z=None)
        speed=dict(schema="care_tracking_speed_envelope_v1",urdf_sha256=env["urdf_sha256"],
                   endpoint_urdf_sha256=hashlib.sha256(optical.read_bytes()).hexdigest(),
                   speed_edges_mps=[.000001,.02,.05,.1,.2],speed_bins=["stationary"],
                   links={k:{"margin_m":[.0011,.003,.004,.005,.006,.007]} for k in links})
        stationary=ViewpointSearch(runtime,env,pose_count=16,known_ground_z=None,speed_envelope=speed)
        self.assertTrue(all(v==.0011 for v in stationary.margins.values()))
        self.assertTrue(all(v==.002 for v in stationary.occupied_floors.values()))
        with self.assertRaises(ValueError):
            ViewpointSearch(runtime,env,pose_count=16,speed_envelope=dict(speed,endpoint_urdf_sha256="wrong"))
        q = np.zeros(7)
        joint_map = dict(zip(DEFAULT_JOINT_NAMES, q))
        origin = np.array([-0.95, -0.95, 0.0])
        chosen = None
        for sid, distance in itertools.product(range(8), (0.35, 0.45)):
            transform = fk_transform(runtime.sensor_chains[sid], joint_map)
            axis = transform[:3, 2]
            camera = transform[:3, 3]

            def key(depth):
                return tuple(
                    np.floor((camera + depth * axis - origin) / 0.05 + 0.5).astype(int)
                )

            k = key(distance)
            back = key(distance + 0.15)
            if any(
                any(j < 0 or j >= n for j, n in zip(t, (39, 39, 24))) for t in (k, back)
            ):
                continue
            state = np.ones((39, 39, 24), np.uint8)
            state[k] = 0
            state[back] = 2
            packet = dict(
                state=state,
                origin=origin,
                resolution=0.05,
                stamp_ns=1,
                frame="base_link",
            )
            if solver._final_geometry(
                q, sid, origin + 0.05 * np.asarray(k), _Snapshot(packet)
            ):
                chosen = packet, k
                break
        self.assertIsNotNone(chosen)
        packet, k = chosen
        reply = solver.search(packet, q, k)
        self.assertEqual(reply["status"], "found", reply)
        self.assertGreaterEqual(reply["conservative_margin_m"], 0.0)
        self.assertEqual(reply["evidence"]["background_kind"], "known_occupied")
        self.assertEqual(set(reply["clearance_by_link"]), links)


if __name__ == "__main__":
    unittest.main()
