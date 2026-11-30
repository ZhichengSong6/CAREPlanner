import json
import unittest

from round11_unknown_blockers import extract, matched_state


class BlockerTests(unittest.TestCase):
    def test_low_confidence_occupied_and_cached_map_remain_distinct(self):
        position = [-0.1, 0.0, 0.1]
        point = position + [0.0, 0.0, 1, 1.0, -1.0, 0.0, 0.004]
        reply = dict(instance="a", revision=2, map_stamp_ns="89", points=[point])
        v = dict(
            point=position,
            confidence=0.0,
            current_visibility=0.0,
            sweeping_link="link1",
        )
        self.assertEqual(matched_state(point, reply, v, True, None), "OCCUPIED")
        self.assertEqual(
            matched_state(point, reply, v, False, 101),
            "unresolved_map_changed_or_rechecked",
        )
        point[6] = 0
        ev = dict(trajectory_stamp_ns="100", bundle_seq=10, violations=[v, v])
        final = dict(
            seq="1",
            result="unsafe",
            safety_gate="vbc",
            audited_trajectory_stamp_ns="100",
            vbc_evidence=json.dumps(ev),
        )
        cells, reviews = extract({1: (112, final)}, {100: 10}, {100: reply})
        self.assertEqual(
            (len(cells), cells[0]["violation_witnesses"], cells[0]["map_state"]),
            (1, 2, "UNKNOWN"),
        )
        self.assertTrue(cells[0]["at_or_below_100mm"])
        self.assertEqual(reviews[0]["known_witness_cells"], 1)
        cells, _ = extract(
            {1: (115, dict(final, safety_gate="state_evidence"))},
            {100: 10},
            {100: reply},
        )
        self.assertFalse(cells)

    def test_unified_typed_map_independent_of_an_earlier_legacy_query(self):
        final = dict(
            seq="2",
            result="unsafe",
            safety_gate="monitor_infeasible",
            audited_trajectory_stamp_ns="111",
            raw_candidate_stamp_ns="101",
            map_stamp_ns="108",
            blocker="unknown",
            blocker_point_m="0,0,0.5",
        )
        cells, _ = extract({2: (112, final)}, {}, {})
        self.assertEqual(cells[0]["map_state"], "UNKNOWN")
        self.assertEqual(cells[0]["typed_blocker_map_stamp_ns"], 108)
        self.assertFalse(cells[0]["at_or_below_100mm"])
        cells, _ = extract({2: (112, dict(final, map_stamp_ns="none"))}, {}, {})
        self.assertEqual(cells[0]["map_state"], "unresolved_missing_native_map_reply")


if __name__ == "__main__":
    unittest.main()
