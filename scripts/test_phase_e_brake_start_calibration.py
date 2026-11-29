#!/usr/bin/env python3
"""Pure arithmetic/control-contract regressions; real Gazebo evidence has separate receipts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import signal
import subprocess
import sys
import unittest

import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "experiments/online_handoff_612"))
sys.path.insert(0, str(W / "scripts"))
from brake_start_envelope import (
    PHYSICS,
    empty_link,
    last_executing_reference,
    max_by_bin,
    monotone,
    physical_command_times,
    speed_bin,
)
from brake_start_trials import MODEL, RobotGeometry, kinematics, profile
from calibrate_brake_and_start import cleanup_private_session, require_no_task
from calibrate_tracking_envelope import primitive_samples, save_json, sha
from brake_start_surface import export
from brake_start_source_age import check as check_delayed_sources
from brake_start_source_prefix import prefix_bounds
from brake_start_role_support import caps, physical_verdict


class CalibrationTests(unittest.TestCase):
    def test_cleanup_finds_detached_grandchild_and_preserves_neighbor_sessions(self):
        with TemporaryDirectory() as d:
            session = Path(d)
            env = dict(os.environ, ROS_MASTER_URI="http://127.0.0.1:45671",
                       ROS_LOG_DIR=str(session / "roslog"))
            # The direct parent exits. Its grandchild holds a new process group,
            # just as gzserver can outlive roslaunch's directly owned group.
            launcher = (
                "import subprocess; "
                "p=subprocess.Popen(['sleep','30'], start_new_session=True, "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print(p.pid)"
            )
            child = int(subprocess.check_output([sys.executable, "-c", launcher], env=env))
            neighbors = [
                subprocess.Popen(["sleep", "30"], env=dict(env, **changed),
                                 start_new_session=True)
                for changed in (dict(ROS_MASTER_URI="http://127.0.0.1:45672"),
                                dict(ROS_LOG_DIR=str(session / "other")))
            ]
            try:
                result = cleanup_private_session(session, env["ROS_MASTER_URI"])
                self.assertEqual(result["remaining"], [])
                self.assertEqual({p["pid"] for p in result["signalled"]}, {child})
                self.assertEqual(result["signalled"][0]["pgrp"], child)
                self.assertEqual(result["signalled"][0]["signal"], "SIGINT")
                self.assertTrue(all(p.poll() is None for p in neighbors))
                self.assertEqual((session / "process_cleanup.json").is_file(), True)
            finally:
                for p in neighbors:
                    p.terminate()
                    p.wait(timeout=3)
                try:
                    os.kill(child, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    def test_role_diagnostic_preserves_frozen_values_and_original_common_verdict(self):
        support = {
            "e": {
                "synchronous_physics": 0.009,
                "latest_joint_header": 0.008,
                "issued_reference": 0.006,
                "signed_reference": 0.006,
            },
            "s": {
                "synchronous_physics": 0.008,
                "latest_joint_header": 0.007,
                "issued_reference": 0.006,
                "signed_reference": 0.006,
            },
        }
        row = {
            "s_m": [0.003, 0.010],
            "e_m": [0.002, 0.006],
            "max_calibrated_speed_mps": 0.006,
            "max_supported_mps_by_role": support,
        }
        self.assertEqual(caps(row, "measured")["r"], 0.007)
        measured = physical_verdict(row, "s", "measured", [0.0065], [0.009])
        planned = physical_verdict(row, "s", "reference", [0.0065], [0.009])
        self.assertEqual(
            (
                measured["common_outside"],
                measured["role_r_outside"],
                measured["newly_supported"],
                measured["any_numeric_excess"],
            ),
            (1, 0, 1, 0),
        )
        self.assertEqual(
            (
                planned["common_outside"],
                planned["role_r_outside"],
                planned["newly_supported"],
                planned["any_numeric_excess"],
            ),
            (1, 1, 0, 0),
        )

    def test_returned_to_trigger_pose_still_counts_pretrigger_excursion(self):
        poses = np.repeat(np.eye(4)[None, :, :], 6, axis=0)
        poses[:, 0, 3] = [0.0, 0.003, 0.003, 0.012, 0.012, 0.0]
        primitives = [(np.array([[0.0, 0.0, 0.0]]), 0.0)]
        arc, exact = prefix_bounds(poses, primitives, [0, 1, 2])
        self.assertGreater(arc[0], 0.012)
        self.assertEqual(exact[0][1].max(), 0.012)
        for i, (lower, upper) in exact.items():
            self.assertLessEqual(max(lower), max(upper))
            self.assertLessEqual(max(upper), arc[i])

    def test_delayed_source_keeps_upper_excesses_witnesses_and_domain_separate(self):
        model = {
            "links": {"L": {"s_m": [0.003, 0.010], "max_calibrated_speed_mps": 0.010}}
        }
        entry = {
            "s_50ms_upper_m": [0.005, 0.012, 0.001],
            "s_50ms_lower_m": [0.002, 0.011, 0.001],
            "measured_seed_speed_mps": [0.0, 0.006, 0.005],
            "signed_seed_speed_mps": [0.004, 0.006, 0.01],
        }
        result = check_delayed_sources(
            model, [{"cohort": "independent", "index": 1, "links": {"L": entry}}]
        )
        self.assertEqual(
            (
                result["upper_bound_exceeding_trials"],
                result["definite_exceeding_trials"],
                result["trial_outside_domain"],
            ),
            (1, 1, 0),
        )
        entry["s_50ms_lower_m"][1] = 0.009
        model["links"]["L"]["max_calibrated_speed_mps"] = 0.006
        result = check_delayed_sources(
            model, [{"cohort": "independent", "index": 1, "links": {"L": entry}}]
        )
        self.assertEqual(
            (result["definite_exceeding_trials"], result["trial_outside_domain"]),
            (0, 1),
        )

    def test_planner_node_is_incompatible_with_private_calibration(self):
        for name in (
            "/local_sparse_scp_planner_node",
            "/planner",
            "/robot/trajectory_planner_node",
            "/cart/confidence_map_node",
        ):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                require_no_task(["/gazebo", "/trajectory_execution_manager_node", name])
        require_no_task(
            [
                "/gazebo",
                "/trajectory_execution_manager_node",
                "/joint_velocity_rate_limiter",
            ]
        )

    def test_bounds_cover_urdf_material_velocity_even_when_only_wrist_turns(self):
        g = RobotGeometry(W / MODEL)
        links, levers = kinematics(g)
        rng = np.random.default_rng(617)
        q = rng.uniform(-0.7, 0.7, (20, len(g.joints)))
        v = rng.uniform(-0.8, 0.8, q.shape)
        v[0, :] = 0.0
        v[0, -1] = 0.4
        h = 1e-7
        a = g.poses(links, q)
        b = g.poses(links, q + h * v)
        self.assertEqual(levers["link1"][1:], [0.0] * 6)
        self.assertEqual(len(links), 7)
        for link in links:
            bound = np.abs(v) @ levers[link]
            observed = np.zeros(len(q))
            for primitive in g.geometry_by_link[link]:
                p, _ = primitive_samples(primitive)
                delta = p @ np.swapaxes(b[link][:, :3, :3] - a[link][:, :3, :3], 1, 2)
                delta += b[link][:, None, :3, 3] - a[link][:, None, :3, 3]
                observed = np.maximum(
                    observed, np.linalg.norm(delta, axis=-1).max(axis=1) / h
                )
            self.assertTrue(np.all(observed <= bound + 1e-7))
            if link == "wrist_link3":
                self.assertGreater(observed[0], 0.001)

    def test_empty_faster_domains_stay_unavailable_and_bins_are_right_closed(self):
        a = monotone([0.002, np.nan, 0.007, 0.004, np.nan])
        np.testing.assert_allclose(a[:4], [0.002, 0.007, 0.007, 0.007])
        self.assertTrue(np.isnan(a[4]))
        np.testing.assert_array_equal(
            speed_bin([0.0, 1e-6, 1.01e-6, 0.01, 0.0101]), [0, 0, 1, 1, 2]
        )
        self.assertEqual(PHYSICS.itemsize, 236)

    def test_moving_reference_and_physical_rest_index_the_same_observed_tracking_error(
        self,
    ):
        row = empty_link()
        observed = np.array([0.002, 0.014, 0.003])
        t = np.array([100, 110, 120], dtype=np.int64)
        max_by_bin(
            row, "e", observed, t, np.array([0.0, 0.0, 0.03]), "synchronous_physics"
        )
        max_by_bin(
            row, "e", observed, t, np.array([0.0, 0.04, 0.04]), "issued_reference"
        )
        self.assertEqual(row["e"][0]["roles"]["synchronous_physics"]["value"], 0.014)
        self.assertEqual(row["e"][3]["roles"]["issued_reference"]["value"], 0.014)
        self.assertEqual(row["e"][0]["roles"]["issued_reference"]["value"], 0.002)

    def test_profile_preserves_terminal_brake_and_reference_acceleration(self):
        row = dict(
            peak_rad_s=0.75,
            direction=[-1.0, 0.2, 0.0, 0.0, 0.2, 0.5, 0.7],
            acceleration=0.47,
            plateau_s=0.17,
        )
        knots = profile(row, np.zeros(7))
        self.assertEqual(np.max(np.abs(knots[-1][2])), 0.0)
        for (t, q, v), (s, p, u) in zip(knots, knots[1:]):
            np.testing.assert_allclose(p - q, 0.5 * (s - t) * (v + u), atol=1e-13)
            self.assertLessEqual(np.max(abs(u - v)) / (s - t), 0.470001)

    def test_surface_export_reconstructs_actual_and_reference_from_authoritative_urdf(
        self,
    ):
        g = RobotGeometry(W / MODEL)
        links, unused = kinematics(g)
        q = np.zeros((2, 7))
        q[1, 3] = 0.2
        pose = g.poses(links, q)
        with TemporaryDirectory() as d:
            out = Path(d)
            base = out / "main"
            (base / "cycles").mkdir(parents=True)
            payload = base / "cycles/0007.npz"
            real = np.stack([pose[l] for l in links], axis=1)
            np.savez(
                payload,
                t_ns=[10, 20],
                links=links,
                physical_fk=real,
                reference_fk=real[::-1],
            )
            save_json(base / "design.json", dict(urdf_sha256=g.sha))
            save_json(
                base / "measured/0007.json", dict(cycle_evidence_sha256=sha(payload))
            )
            m = export(W, out, "main", 7, "link4", 10)
            with np.load(base / "surfaces" / m["archive"]) as data:
                self.assertEqual(data["measured_surface_xyz_m"].shape[0], 1)
                local = data["link_local_material_points"]
                transforms = pose["link4"]
                np.testing.assert_allclose(
                    data["measured_surface_xyz_m"][0],
                    local @ transforms[0, :3, :3].T + transforms[0, :3, 3],
                )
                np.testing.assert_allclose(
                    data["reference_surface_xyz_m"][0],
                    local @ transforms[1, :3, :3].T + transforms[1, :3, 3],
                )
                self.assertGreater(
                    np.max(
                        abs(
                            data["measured_surface_xyz_m"]
                            - data["reference_surface_xyz_m"]
                        )
                    ),
                    0.001,
                )

    def test_shared_trigger_and_stop_clock_preserves_the_live_reference_speed(self):
        references = np.zeros((3, 15))
        references[:, 0] = [90, 100, 110]
        references[:, 8] = [0.4, 0.0, 0.0]
        t, v = last_executing_reference(references, 100, 100)
        self.assertEqual(t, 99)
        self.assertEqual(v[0], 0.4)
        t, v = last_executing_reference(references, 90, 100)
        self.assertEqual(t, 90)
        self.assertEqual(v[0], 0.4)

    def test_latency_includes_command_delivery_and_first_applied_braking(self):
        token = 222
        rec = dict(
            execution_stamp_ns=token,
            trigger_ros_ns=110,
            settled_native_ros_ns=160,
            tracker=[
                [120, token, "STOPPING", 0.1, "stopping_hold"],
                [160, token, "STOPPED_HOLD", 0.1, "stopped_safety_hold"],
            ],
            native_log=[[112, "execution VBC stop token=222"]],
        )
        limited = np.zeros((5, 8))
        limited[:, 0] = [100, 120, 130, 140, 150]
        limited[:, 1] = [0.1, 0.12, 0.08, 0.04, 0.0]
        actuator = np.zeros((5, 25))
        actuator[:, 0] = [108, 128, 138, 148, 158]
        actuator[:, 2] = limited[:, 0]
        actuator[:, 4] = limited[:, 1]
        got = physical_command_times(rec, {"limited": limited, "plugin": actuator})
        self.assertEqual(got["first_limiter_braking_command_ns"], 130)
        self.assertEqual(got["first_confirmed_actuator_braking_command_by_ns"], 138)
        self.assertAlmostEqual(got["tau_s"], 28e-9)


if __name__ == "__main__":
    unittest.main()
