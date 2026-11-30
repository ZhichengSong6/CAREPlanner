import unittest

from c_intervention_provenance import bindings, margin_rows


class AppliedControlsTest(unittest.TestCase):
    def test_flag_must_be_recorded_at_its_native_owner(self):
        identity = {
            "nodes": {
                "/care_request_invariant": {
                    "environment": {"CARE_REQUEST_INVARIANT": "true"}
                },
                "/shadow": {
                    "executable": "/private/devel/lib/cpp_forbidden_voxel_gpu_shadow_node",
                    "environment": {"CARE_GCDF_REVIEW_PRIORITY": "false"},
                },
                "/local_sparse_scp_planner_node": {
                    "environment": {"CARE_SOLVER_MARGIN_CONSISTENT": "true"}
                },
                "/gazebo": {"environment": {"CARE_GCDF_REVIEW_PRIORITY": "true"}},
            }
        }
        r = bindings(identity, True)
        self.assertIs(r["request"]["matches_expected"], True)
        self.assertIs(r["priority"]["matches_expected"], False)
        self.assertIs(r["solver"]["matches_expected"], True)
        self.assertIsNone(bindings(identity, None)["solver"]["matches_expected"])
        del identity["nodes"]["/shadow"]
        self.assertIsNone(bindings(identity, True)["priority"]["matches_expected"])

    def test_native_iterations_need_the_right_planner_clock_and_retained_mode(self):
        line = "5.031000000 INFO /local_sparse_scp_planner_node [src.cpp:12] [SOLVER_MARGIN] map_ns=5010000000 query_ns=5020000000 mode=REPAIR rows=105 link=link2 knot=4 cap_mps=0.011 envelope_sha=abc\n"
        extra = [
            line,
            line.replace("5.031000000", "5.081000000"),
            line.replace("/local_sparse_scp_planner_node", "/other"),
            line.replace("mode=REPAIR", "mode=PROBE").replace("5.031", "5.041"),
            "5.039 WARN /local_sparse_scp_planner_node [src] [SOLVER_MARGIN] map_ns=4 error=shape\n",
        ]
        actual = margin_rows([line] + extra, 5_030_000_000, 5_081_000_000)
        self.assertEqual(actual["physical_constraint_events"], 2)
        self.assertEqual(actual["by_mode"], {"REPAIR": 1, "PROBE": 1})
        self.assertEqual(actual["modes_outside_registered_contract"], 1)
        self.assertEqual(actual["explicit_geometry_errors"], 1)
        self.assertEqual(
            [x["ros_ns"] for x in actual["events"]],
            [5031000000, 5039000000, 5041000000],
        )


if __name__ == "__main__":
    unittest.main()
