#!/usr/bin/env python3
"""Regression tests for the actual-versus-predicted physical braking diagnosis."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_f2_margin_entry import model_at, joint_contributions
from replay_tracking_envelope_incident import stop_path


class Incident(unittest.TestCase):
    def test_analytic_time_model_matches_every_native_acceleration_change_knot(self):
        q = np.arange(7) * 0.01
        v = np.array([0.09, -0.2, 0.01, 0.0, -0.001, 0.2, -0.07])
        a = np.linspace(0.3, 0.8, 7)
        curve = stop_path(q, v, a, 0.007, 0.010)
        pos, vel = model_at(q, v, a, 0.017, curve[:, -1] * 1e-9)
        np.testing.assert_allclose(pos, curve[:, :7])
        np.testing.assert_allclose(vel, curve[:, 7:14])
        p, _ = model_at(q, v, a, 0.017, [1.0])
        np.testing.assert_allclose(p[0], q + v * 0.017 + v * abs(v) / (2 * a))

    def test_finite_joint_swaps_add_exactly_for_coupled_geometry(self):
        class G:
            primitives = [{"link": "L"}]
            links = ["L"]
            lever = np.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

            @staticmethod
            def link_distances(q, cell):
                return (q[:, 0] + 2 * q[:, 1] + q[:, 0] * q[:, 1])[:, None, None]

        x = np.array([1.0, 2.0, 7.0, 0.0, 0.0, 0.0, 0.0])
        h = np.zeros(7)
        phi = joint_contributions(G(), x, h, np.zeros(3), "L")
        np.testing.assert_allclose(phi, [2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
