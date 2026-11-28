#!/usr/bin/env python3
"""Check the offline E1 uncertainty and counterfactual stopping calculations."""

import math
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from calibrate_tracking_envelope import (
    SLOP,
    aggregate,
    aligned_frames,
    calibration,
    displacements,
    primitive_samples,
    sha,
)
from replay_tracking_envelope_incident import applied_margin, stop_path
from signed_path_clearance import center_curve


def transform(angle=0.0, translation=(0.0, 0.0, 0.0)):
    result = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    result[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    result[:3, 3] = translation
    return result


def solid(kind, **geometry):
    return dict(type=kind, origin=transform(), geometry=SimpleNamespace(**geometry))


class Calibration(unittest.TestCase):
    def test_box_uses_material_corners_and_is_exact(self):
        ref = transform()
        actual = transform(math.pi, (0.03, -0.02, 0.0))
        pts, error = primitive_samples(solid("box", size=(0.22, 0.13, 0.05)))
        lower, upper = displacements(ref[None], actual[None], [(pts, error)])
        expected = max(
            np.linalg.norm((ref @ np.r_[p, 1]) - (actual @ np.r_[p, 1])) for p in pts
        )
        self.assertAlmostEqual(lower[0], expected)
        self.assertEqual(lower[0], upper[0])

    def test_whole_cylinder_is_enclosed_between_polygon_sample_and_bound(self):
        ref, actual = transform(), transform(0.48, (0.06, 0.02, 0.01))
        shape = solid("cylinder", radius=0.15, length=0.13)
        vertices, sagitta = primitive_samples(shape)
        dense, _ = primitive_samples(shape, vertices=8192)
        lower, upper = displacements(ref[None], actual[None], [(vertices, sagitta)])
        truth, _ = displacements(ref[None], actual[None], [(dense, 0.0)])
        self.assertLess(lower[0], truth[0])
        self.assertGreaterEqual(upper[0], truth[0])
        self.assertLess(upper[0] - lower[0], 0.00036)
        off, _ = displacements(ref[None], ref[None], [(vertices, sagitta)])
        self.assertEqual(off[0], 0.0)

    def test_union_frames_keep_last_issued_reference_and_all_distinct_commands(self):
        a, b, c, d = (0.0,), (1.0,), (2.0,), (4.0,)
        records = [(0, a, a), (10, b, b), (10, b, b), (10, c, c), (30, d, d)]
        ts, ref, actual, speed, info = aligned_frames(
            records, np.array([0, 20, 30]), np.array([a, c, d]), 0, 30
        )
        np.testing.assert_array_equal(ts, [0, 10, 10, 20, 30])
        self.assertEqual(ref[ts == 20, 0].tolist(), [2.0])
        self.assertEqual(sorted(ref[ts == 10, 0]), [1.0, 2.0])
        self.assertEqual(actual[ts == 10, 0].tolist(), [1.0, 1.0])
        self.assertEqual(info["identical_reference_republications"], 1)
        self.assertEqual(info["distinct_additional_references_at_same_stamp"], 1)
        self.assertEqual(speed[ts == 20].tolist(), [2.0])

    def test_percentile_addition_and_monotonic_combination(self):
        x = np.arange(2000, dtype=float)[:, None] * 1e-5
        s = np.repeat([0.01, 0.10, 0.30, 0.301], 500)
        value = calibration(["link4"], [dict(upper=x, lower=x - 0.000001, speed=s)])[
            "link4"
        ]
        self.assertAlmostEqual(
            value["tracking_inflation_m"], np.percentile(x, 99.9) + SLOP
        )
        self.assertEqual(
            [v["samples"] for v in value["speed_bins"].values()], [500] * 4
        )
        for old in (0.0, 0.01, 0.5):
            self.assertGreaterEqual(
                applied_margin(old, value["tracking_inflation_m"]), old
            )
            self.assertGreaterEqual(
                applied_margin(old, value["tracking_inflation_m"]),
                value["tracking_inflation_m"],
            )

    def test_held_out_overruns_distinguish_material_points_from_upper_bounds(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "frames").mkdir()
            data = out / "frames" / "test.npz"
            np.savez(data, speed=np.zeros(4),
                     lower=np.array([[.001], [.0019], [.0021], [.002]]),
                     upper=np.array([[.001], [.0021], [.0021], [.002]]))
            frozen = out / "frozen.json"
            frozen.write_text(json.dumps({
                "schema": "care_tracking_envelope_v1", "urdf_sha256": "same-robot",
                "windows": [{"tag": "train"}],
                "links": {"link4": {"tracking_inflation_m": .002}},
            }))
            receipt = dict(tag="test", stage="held_out", links=["link4"],
                           samples=4, urdf_sha256="same-robot", frames_sha256=sha(data))
            row = aggregate(out, [receipt], frozen)["links"]["link4"]
        self.assertEqual(row["samples_over_frozen_margin"], 2)
        self.assertEqual(row["sampled_surface_confirmed_over_margin"], 1)
        self.assertEqual(row["geometric_bound_only_over_margin"], 1)

    def test_brake_path_reacts_before_boundary_and_has_a_far_negative_control(self):
        q = np.array([0.0] * 7)
        v = np.array([0.05, -0.03, 0.0, 0.0, 0.0, 0.0, 0.0])
        a = np.full(7, 0.5)
        t_measured = 44.654
        t_tick = 44.661
        entry = 45.014
        period = 0.01
        curve = stop_path(q, v, a, t_tick - t_measured, period)
        self.assertLess(t_tick + period, entry)
        self.assertAlmostEqual(curve[-1, 0], 0.05 * 0.017 + 0.05**2 / (2 * 0.5))
        self.assertAlmostEqual(curve[-1, 1], -0.03 * 0.017 - 0.03**2 / (2 * 0.5))
        self.assertTrue((curve[-1, 7:14] == 0.0).all())
        csr = center_curve(curve[:, :7], curve[:, 7:14], curve[:, -1] * 1e-9)
        self.assertGreater(np.abs(csr).max(), 0.0)
        margin = 0.0146
        far_cell = 0.09
        self.assertGreater(far_cell - np.max(curve[:, 0]), margin)
        self.assertLess(0.00944, margin)

    @unittest.skipUnless(
        os.environ.get("CARE_E1_REPLAY_RECEIPT"), "archived incident receipt optional"
    )
    def test_real_link4_candidate_and_early_stop(self):
        r = json.loads(Path(os.environ["CARE_E1_REPLAY_RECEIPT"]).read_text())
        self.assertEqual(r["tag"], "c614d2empty3")
        self.assertTrue(all(r["reconstructed_unknown_at_stamps"].values()))
        self.assertFalse(r["original_candidate_map_reply"]["queried"])
        self.assertEqual(r["original_execution_map_reply"]["state"], "UNKNOWN")
        self.assertLess(
            r["verification_recorder_ns"], r["observed_first_measured_entry_ns"]
        )
        self.assertEqual(
            r["candidate"]["first_vetoed_knot"]["primitive"], "link4_main_body"
        )
        self.assertTrue(
            r["candidate"]["same_candidate_veto_without_incident_in_training"]
        )
        brake = r["brake_counterfactual"]
        self.assertLess(
            brake["tracker_sample_ns"], r["observed_first_measured_entry_ns"]
        )
        self.assertGreater(
            brake["continuous_stop_sweep_to_target_unknown"]["continuous_lower_m"], 0.0
        )
        self.assertFalse(r["check_clear_of_this_target"]["triggered"])
        self.assertGreater(
            r["actual_stop"]["first_request_recorder_ns"],
            r["observed_first_measured_entry_ns"],
        )


if __name__ == "__main__":
    unittest.main()
