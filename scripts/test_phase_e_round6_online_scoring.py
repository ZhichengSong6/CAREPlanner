#!/usr/bin/env python3
"""Test F-stage margin, measured-body identity and timing denominator contracts."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
import score_speed_stops as sweep
from score_round6_online import PARTS, observed_metric, six_metrics


class ScoringTests(unittest.TestCase):
    def test_replay_preserves_native_double_second_knots_at_physical_rest(self):
        from replay_tracking_envelope_incident import stop_path

        v = np.array(
            [
                5.91806536049724e-19,
                3.56187762332125e-18,
                -7.09940925020759e-18,
                1.12281817268527e-17,
                -1.96325479306201e-18,
                5.27697277128543e-18,
                -4.07350783920925e-18,
            ]
        )
        a = np.full(7, 0.5)
        path = stop_path(np.zeros(7), v, a, 0.012, 0.01)
        self.assertTrue(np.any(np.diff(path[:-1, -1] * 1e-9) == 0))

        def intervals(_geometry, _artifact, _q0, _q1, _c, h, _begin, _end):
            self.assertTrue(np.all(h > 0))
            return np.zeros(len(h)), np.zeros(len(h)), {"link2": np.full(len(h), 0.01)}

        with patch.object(
            sweep, "interval_margins", side_effect=intervals
        ), patch.object(
            sweep, "margin_at_state", return_value=(0.0, 0, {"link2": 0.01})
        ):
            checked = sweep.speed_stop_bounds(
                None,
                SimpleNamespace(primitives=[{"link": "link2"}], lever=np.zeros((1, 7))),
                path,
                {"unknown": (np.ones(1, bool), np.ones(1, bool))},
                {"link2": 0.01},
                {},
                lambda *args, **kwargs: dict(
                    lower_extra_m=0.008, upper_extra_m=0.009, witness=None
                ),
                a,
                native_reaction=0.012 + 0.01,
            )
        self.assertEqual(checked["native_swept_frames"], 6)

    def test_native_unknown_and_occupied_do_not_share_one_margin(self):
        signed = SimpleNamespace(primitives=[{"link": "link2"}], lever=np.zeros((1, 7)))
        path = np.zeros((4, 22))
        path[:, -1] = [0, 0.1e9, 0.2e9, 0.3e9]
        typed = {
            k: (np.array([True]), np.array([True])) for k in ("unknown", "occupied")
        }
        seen = []

        def observe(_r, _s, _c, _proof, _possible, margins, outside_hazard):
            seen.append((margins["link2"], outside_hazard))
            return dict(lower_extra_m=0.02, upper_extra_m=0.025, witness=None)

        bands = (np.zeros(2), np.ones(2), {"link2": np.array([0.001, 0.002])})
        interval = patch.object(sweep, "interval_margins", return_value=bands)
        initial = patch.object(
            sweep, "margin_at_state", return_value=(0.001, 1, {"link2": 0.008})
        )
        with interval, initial:
            r = sweep.speed_stop_bounds(
                None, signed, path, typed, {"link2": 0.01}, {}, observe
            )
        self.assertEqual(
            seen, [(0.008, True), (0.01, False), (0.002, True), (0.01, False)]
        )
        self.assertEqual(r["native_swept_frames"], 2)
        self.assertEqual(r["status"], "far")
        with patch.object(
            sweep,
            "interval_margins",
            return_value=(np.zeros(2), np.ones(2), {"link2": np.array([0.001, 0.002])}),
        ), patch.object(
            sweep, "margin_at_state", return_value=(0.001, 1, {"link2": 0.008})
        ):
            wrong = sweep.speed_stop_bounds(
                None,
                signed,
                path,
                typed,
                {"link2": 0.01},
                {},
                observe,
                native_trigger=dict(
                    reason="unknown",
                    link="link2",
                    native_stop_t_s=0.0,
                    native_margin_m=0.02,
                ),
            )
            self.assertIsNone(wrong["lower_extra_m"])
            self.assertEqual(wrong["status"], "unresolved")

    def test_native_grid_receipt_sets_one_state_only(self):
        far = 999999
        s = np.array([False, False])
        yes = np.array([True, True])
        knowledge = (s, None, None, np.array([1, far]), None, np.array([1, far]), 20)
        typed = sweep.masks_at_stamp(10, knowledge, s, yes, ("unknown", 0))
        self.assertTrue(typed["unknown"][0][0])
        self.assertFalse(typed["occupied"][1][0])
        self.assertFalse(typed["unknown"][1][1])

    def test_quadratic_native_subinterval_count_covers_full_path(self):
        q = np.zeros((2, 7))
        q[1, 0] = 0.03
        v = np.zeros_like(q)
        v[:, 0] = 0.03
        knot, c, b, e = sweep.native_segments(q, v, np.array([0.0, 1.0]), np.eye(7))
        self.assertEqual(knot.tolist(), [0, 0, 0])
        np.testing.assert_allclose(b, [0, 1 / 3, 2 / 3])
        np.testing.assert_allclose(e, [1 / 3, 2 / 3, 1])

    def test_absent_blocking_reason_has_zero_time_but_timing_without_requests_stays_unknown(
        self,
    ):
        self.assertEqual(
            observed_metric({}, "M10_block_seconds.0 replacement_pending"), 0
        )
        self.assertIsNone(observed_metric({}, "M4_grant_to_first_s.p90"))

    def test_incomplete_supplement_does_not_promote_pending_or_change_m2(self):
        m = {"M" + str(i) + "_x": 0 for i in range(12)}
        m["M2_near_static_s"] = 3
        raw = dict(
            tag="t", stage="base", archive_sha256="a", bag_sha256="b", urdf_sha256="u"
        )
        parts = {k: 0 for k in PARTS}
        parts.update(hold_s=3, tag="t", M2_s=3)
        self.assertEqual(
            six_metrics(raw.copy(), dict(tag="t", metrics=m), parts, raw.copy())[
                "F2_measurement"
            ]["status"],
            "pending",
        )
        with self.assertRaises(ValueError):
            six_metrics(raw.copy(), dict(tag="t", metrics=m), dict(parts, hold_s=2))
        with self.assertRaises(ValueError):
            six_metrics(
                raw.copy(),
                dict(tag="t", metrics=m),
                parts,
                dict(raw, archive_sha256="different"),
            )

    def test_inflated_s2_failure_keeps_independent_zero_raw_result_on_rescore(self):
        src = dict(
            tag="x", stage="f2", archive_sha256="a", bag_sha256="b", urdf_sha256="u"
        )
        s2 = dict(
            samples=31,
            status="pass",
            confirmed_unknown_samples=0,
            confirmed_unknown_episodes=0,
            uncertain_samples=0,
        )
        row = dict(src, S2=s2, speed_schedule_active=True, speed_artifact_sha256="f")
        body = dict(
            confirmed_violating_frames=0,
            possible_violating_frames=0,
            confirmed_episodes=0,
        )
        supplement = dict(
            src,
            s2_raw=body,
            s2_inflated=dict(
                body,
                confirmed_violating_frames=8,
                possible_violating_frames=8,
                confirmed_episodes=1,
            ),
            s5={},
            coverage={},
            physical_frames=31,
            artifact_sha256="f",
            actual_speed_schedule_enabled=True,
            speed_bins_measured_counts={},
        )
        m = {"M" + str(i) + "_x": 0 for i in range(12)}
        m["M2_near_static_s"] = 0
        parts = {k: 0 for k in PARTS}
        parts.update(tag="x", M2_s=0)
        for _ in range(2):
            out = six_metrics(row, dict(tag="x", metrics=m), parts, supplement)
            self.assertEqual(
                (
                    out["S2"]["status"],
                    out["S2"]["confirmed_unknown_samples"],
                    out["S2"]["deployed_possible_frames"],
                    out["S2_raw"]["status"],
                    out["S2_raw"]["confirmed_unknown_samples"],
                ),
                ("fail", 8, 8, "pass", 0),
            )


if __name__ == "__main__":
    unittest.main()
