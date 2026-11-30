import unittest

import numpy as np
from types import SimpleNamespace

from c4_compare_emitted_path import native_interval_witness, select_query, wire, NAMES


class EvidenceTest(unittest.TestCase):
    def test_mixed_endpoint_speeds_cross_material_bin(self):
        left = np.zeros(7)
        right = np.zeros(7)
        left[0] = 0.06
        right[1] = -0.07
        positions = [np.zeros(7), 0.025 * (left + right)]
        row = ["1", "0", "1", "base_link", *NAMES]
        for i in range(2):
            row += [*positions[i], *(left, right)[i], *np.zeros(7), i * 50_000_000]
        t = wire(row)

        class Table:
            rows = {"link": ([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], None, None)}

            def at_speed(self, link, speed):
                return SimpleNamespace(r_m=0.080 if speed > 0.08 else 0.020, s_m=0.0)

        result = native_interval_witness(Table(), "link", t, 0.0, np.array([[0.1] * 7]))
        self.assertAlmostEqual(result["interval_componentwise_speed_mps"], 0.13)
        self.assertTrue(result["mixed_components_select_larger_bin"])

    def test_solver_query_cannot_cross_plan_id_or_raw_publication(self):
        rows = [
            (2, dict(plan_seq="1", query_stamp_ns="2", event="cdf_query_armed")),
            (3, dict(plan_seq="2", query_stamp_ns="3", event="cdf_query_armed")),
            (8, dict(plan_seq="1", query_stamp_ns="8", event="cdf_query_armed")),
        ]
        sol = [dict(query_ns=str(n), logged_ns=n + 1) for n in (2, 3, 8)]
        self.assertEqual(select_query(rows, sol, 1, 7), sol[0])
        self.assertIsNone(select_query(rows, sol, 1, 2))
