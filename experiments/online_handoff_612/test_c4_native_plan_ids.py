import unittest

from c4_native_plan_ids import identities


class RawIdsTest(unittest.TestCase):
    def test_provenance_requires_publisher_original_wire_and_admission(self):
        def line(raw, plan, node="/local_sparse_scp_planner_node"):
            return f"2.0 INFO {node} [x] [REPLACEMENT_DIRECTION_RAW] plan_seq={plan} raw_candidate_stamp_ns={raw}"

        def event(raw, s=1):
            return 1, dict(
                admission_stage="received",
                raw_candidate_stamp_ns=str(raw),
                session="sess",
                sequence=str(s),
            )

        rows = [line(29, 3), line(13, 5, "/another_node"), line(99, 6)]
        x = identities(rows, {29, 13}, [event(29), event(13, 2), event(99, 3)])
        self.assertEqual(x["native_plan_headers"], 1)
        self.assertEqual(
            [r["plan"] for r in x["timeline"]["candidates"]], [3, None, None]
        )
        self.assertEqual(x["admissions_without_direct_plan"], 2)
        with self.assertRaisesRegex(ValueError, "Two distinct planner"):
            identities(rows + [line(29, 4)], {29, 13}, [event(29)])
        with self.assertRaisesRegex(ValueError, "multiple raw headers"):
            identities(rows, {29, 13}, [event(29), event(13)])


if __name__ == "__main__":
    unittest.main()
