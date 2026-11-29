#!/usr/bin/env python3
"""Keep geometry, missing telemetry and stopped-owner identities distinct."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
import attribute_stop_causes_f3 as audit


class SourceTests(unittest.TestCase):
    def test_only_identified_decision_can_recover_age_based_header(self):
        e = dict(
            replayed_decision_ns=20_000_000,
            ros_log_emit_ns=20_000_000,
            measured_age_s=0.005,
        )
        self.assertEqual(audit.native_sample_stamp(e)[0], 15_000_000)
        e["ros_log_emit_ns"] += 1_000_000
        self.assertEqual(audit.native_sample_stamp(e), (None, None))
        e["measured_stamp_ns"] = 13_000_000
        self.assertEqual(
            audit.native_sample_stamp(e), (13_000_000, "explicit_native_header")
        )

    def test_later_successor_cannot_enter_prior_owners_measured_braking(self):
        stamps = np.array([5, 10, 15, 20, 25])
        a, b, end = audit.interval_frames(stamps, 9, 23, 15, 28)
        self.assertEqual((list(stamps[a:b]), end), ([10], 15))
        self.assertEqual(audit.interval_frames(stamps, 9, None, None, 20)[2], 20)

    def test_possible_unknown_is_not_a_measured_penetration(self):
        pos = np.eye(4)
        pos[:3, 3] = [0, 0, 0.5]
        point = np.array([0, 0, 0.5])
        geo = SimpleNamespace(
            geometry_by_link=["link1"],
            primitives=[
                dict(
                    type="sphere",
                    geometry=SimpleNamespace(radius=0.002),
                    origin=np.eye(4),
                    link="link1",
                    name="s",
                )
            ],
            poses=lambda _, q: {"link1": np.repeat(pos[None], len(q), axis=0)},
        )
        cid = audit.replay.indices(point[None])[0]
        maybe = np.zeros(audit.replay.N, bool)
        maybe[cid] = True
        sure = np.zeros_like(maybe)
        with patch.object(
            audit, "known_bounds", return_value=(None, None, sure, maybe)
        ):
            result = audit.measured_clearance(
                geo, [14], np.zeros((1, 7)), (), {"link1": 0.003}
            )[0]
            self.assertEqual(result["status"], "unresolved")
            self.assertEqual(result["possible_witness"]["link"], "link1")
            self.assertIsNone(result["definite_witness"])
        sure[cid] = True
        with patch.object(
            audit, "known_bounds", return_value=(None, None, sure, maybe)
        ):
            self.assertEqual(
                audit.measured_clearance(
                    geo, [14], np.zeros((1, 7)), (), {"link1": 0.003}
                )[0]["status"],
                "within",
            )


if __name__ == "__main__":
    unittest.main()
