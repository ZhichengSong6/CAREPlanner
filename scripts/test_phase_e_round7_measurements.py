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
from replay_oracle_first_edge import audited_variants, first_edge_queries
from audit_oracle_target_rays import mapper_writers


class DirectedReplayTest(unittest.TestCase):
    def test_guarded_tof_sample_lattice_and_finite_endpoint(self):
        fields = [(k, float) for k in ("x","y","z","origin_x","origin_y","origin_z")] + [("hit", int)]
        rays = np.zeros(3, dtype=fields)
        rays["origin_y"] = rays["y"] = -.25
        rays["origin_z"] = rays["z"] = .45
        rays["origin_x"] = -.090
        rays["x"] = [.090, -.024, .035]
        rays["hit"] = [1, 1, 1]
        p = dict(ray_min_valid_range=.05, ray_max_valid_range=1.5, ray_free_start_range=0.,
                 ray_step=.025, ray_endpoint_guard_distance=.025)
        free, occupied = mapper_writers(rays, [19,14,9], p)
        self.assertEqual(free, [0,2])
        self.assertEqual(occupied, [1])

    def test_reference_start_stop_and_independent_axis_and_timing_changes(self):
        axis=np.eye(7)[2]
        selection=dict(execution=[dict(start_q=np.zeros(7),end_q=.4*axis,peak_dq=.1*axis,time_s=4.2),
                                  dict(action="certified_endpoint_hold",q=.4*axis)])
        queries=first_edge_queries(selection)
        np.testing.assert_array_equal(queries[0][2],np.zeros(7))
        np.testing.assert_array_equal(queries[-1][2],.4*axis)
        np.testing.assert_array_equal(queries[-1][3],np.zeros(7))
        self.assertAlmostEqual(max(np.linalg.norm(x[3]) for x in queries),.1)
        p=np.zeros((2,22));p[:,0]=.01;p[1,0]+=.025;p[1,2]=.03
        p[1,7]=.125;p[1,9]=.125;p[1,-1]=250000000
        comparisons=list(audited_variants(p,axis,.1))
        self.assertEqual(len(comparisons),4)
        orig,slow,proj,both=[v[3] for v in comparisons]
        np.testing.assert_array_equal(orig[1][2],slow[1][2])
        np.testing.assert_array_equal(proj[0][2],orig[0][2])
        np.testing.assert_array_equal(proj[1][2]-proj[0][2],.03*axis)
        self.assertAlmostEqual(slow[1][1],.3125)
        self.assertAlmostEqual(both[1][3][2],.1)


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
