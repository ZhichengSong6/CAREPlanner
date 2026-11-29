#!/usr/bin/env python3
"""Check measured-centre scoring and the calibrated Gazebo receiver identity."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/egocentric_arm_planner/scripts"))
from audit_mount_envelope import replay
from run_baseline import record_controller_identity, verify_calibration_controller
from replay_floor_stops import nominal_stop, stop_verdict
from score_hard_floor import HARD_FLOOR_M, episodes, nearest_unknown, reserve_entries
from score_start_motion import command_owners


class FakeGeometry:
    geometry_by_link = {"link1": [{"origin": np.eye(4), "type": "sphere",
                                   "geometry": SimpleNamespace(radius=.010)}]}

    def poses(self, links, q):
        mats = np.repeat(np.eye(4)[None], len(q), axis=0)
        mats[:, :3, 3] = q
        return {name: mats for name in links}


class MeasuredHardFloor(unittest.TestCase):
    def test_closest_full_grid_center_and_map_revision(self):
        first = np.ones(replay.SHAPE, dtype=np.uint8)
        first[12, 14, 10] = 0
        second = first.copy()
        second[12, 14, 10] = 2  # Occupied produces a separate veto; this metric is for UNKNOWN.
        second[12, 15, 10] = 0
        center = replay.LO + replay.RES * np.array([12, 14, 10])
        q = np.tile(center + [0.013, 0., 0.], (2, 1))
        d, cells = nearest_unknown(FakeGeometry(), ["link1"], q,
                                   np.stack((first.ravel(), second.ravel())), np.arange(2))
        np.testing.assert_allclose(d[:, 0], [.003, np.hypot(.013, .05) - .010], atol=1e-12)
        np.testing.assert_array_equal(cells[:, 0], [[12, 14, 10], [12, 15, 10]])
        self.assertEqual(episodes(d[:, 0] < HARD_FLOOR_M), 1)

    def test_grid_exterior_remains_unknown(self):
        known = np.ones((1, np.prod(replay.SHAPE)), dtype=np.uint8)
        xyz = replay.LO + np.array([-.034, .25, .30])
        d, cells = nearest_unknown(FakeGeometry(), ["link1"], xyz[None], known, np.array([0]))
        self.assertAlmostEqual(d[0, 0], .006)
        self.assertEqual(cells[0, 0, 0], -1)

    def test_reserve_entry_is_measured_above_h_and_reports_unsupported_separately(self):
        from unified_margin import UnsupportedSpeed

        class Source:
            sha256 = "example"

            def at(self, _, v):
                if v[0] > 1.:
                    raise UnsupportedSpeed()
                return SimpleNamespace(r_m=.015)

        row = reserve_entries(np.array([[.012], [.004], [.016], [.014]]),
                              np.array([[0.], [0.], [2.], [0.]]), ["link1"], Source())
        self.assertEqual(row["measured_frames"], 2)
        self.assertEqual(row["measured_episodes"], 2)
        self.assertAlmostEqual(row["maximum_reserved_penetration_m"], .003)
        self.assertEqual(row["frames_with_any_unsupported_speed"], 1)

    def test_private_launcher_pins_watchdog_past_archive_environment_filter(self):
        source = (Path(__file__).resolve().parents[1]/"scripts/run_phase_c4_4_verified_regime_smoke.sh").read_text()
        fixed = record_controller_identity(source, "a"*64)
        self.assertIn("\nACTUATOR_COMMAND_WATCHDOG=true\n", fixed)
        self.assertIn("loaded_sha256=", fixed)
        self.assertNotIn('ACTUATOR_COMMAND_WATCHDOG="${ACTUATOR_COMMAND_WATCHDOG:-false}"', fixed)
        self.assertIn("use_command_watchdog:=", fixed)

    def test_receiver_proves_real_stamped_controller(self):
        conn = dict(topic="/care_arm/arm_group_velocity_controller/command_stamped",
                    sender="/joint_velocity_rate_limiter", receiver="/gazebo", received_messages=2)
        receipt = dict(result=dict(benchmark_window=dict(actuator_readiness=dict(
            ready=True, receiver_counts=[conn], controller_application=dict(
                ready=True, mode=1, clock_fault=False, stamp_ns=1020, check_ros_ns=1030, command_stamp_ns=1010,
                topic="/care_arm/arm_group_velocity_controller/state",caller="/gazebo",
                wire_type="care_velocity_controller/CommandStatus",applied_max_rad_s=0.,measured_max_rad_s=0.)))))
        verify_calibration_controller(receipt)
        conn["receiver"] = "/recorder"
        with self.assertRaises(ValueError):
            verify_calibration_controller(receipt)

    def test_nominal_full_grid_stop_interval_and_incomplete_response(self):
        state = np.ones(replay.SHAPE, dtype=np.uint8)
        state[12, 14, 10] = 0
        center = replay.LO + replay.RES * np.array([12, 14, 10])
        result = nominal_stop(FakeGeometry(), ["link1"], {"link1": [1., 1., 1.]},
                              state.ravel(), center + [.032, 0, 0], np.array([-.1, 0., 0.]),
                              np.full(3, .5), .02)
        # 2 mm reaction travel plus 10 mm braking travel, then a 10 mm radius.
        self.assertLessEqual(result["lower_m"], .0100000001)
        self.assertAlmostEqual(result["sampled_upper_m"], .010)
        self.assertEqual(stop_verdict("unknown", result["lower_m"], .010, .010, False), "unresolved")
        self.assertEqual(stop_verdict("map_stale", None, None, .010, True), "other_safety_reason")

    def test_disjoint_owner_zero_motion_and_unknown_recorder_coverage(self):
        path = np.zeros((2, 22))
        path[-1, [0, -1]] = [.1, 80000000]
        records = command_owners({1: path, 2: path, 3: path}, {1: 0, 2: 30000000, 3: 60000000},
                                 (np.arange(6) * 10000000, np.array([0, 0, 0, 0, .02, .01])),
                                 0, 140000000)
        self.assertEqual([r["all_commands_zero"] for r in records], [True, False, None])
        self.assertAlmostEqual(records[0]["span_ros_s"], .03)
        self.assertEqual(records[1]["first_nonzero_command_ns"], 40000000)


if __name__ == "__main__":
    unittest.main()
