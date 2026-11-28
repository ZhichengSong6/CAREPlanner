#!/usr/bin/env python3
"""Validate frozen O1 receipt identity, independent endpoints and finite negative claims."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from report_observation_feasibility import (
    Representatives,
    native_proofs,
    reconstruct_curves,
)
from audit_observation_endpoints import candidates, curve_key, endpoints
from report_endpoint_audits import verify_curve


def make_step(stamp, q0, q1, blocked=False):
    return dict(
        stamp=stamp,
        pairs=18,
        occupied_pairs=0,
        hard_learned_min=None,
        occupied_volume_rejects=0,
        wrist_occupied_cells=[],
        final_gcdf_pass=True,
        vbc=dict(
            stamp=stamp,
            session="frozen-d3",
            sequence=stamp - 100,
            success=True,
            violation=blocked,
            n=int(blocked),
        ),
        q0=q0,
        q1=q1,
        passed=not blocked,
    )


class FrozenRouteProofs(unittest.TestCase):
    def test_full_view_catalog_requires_clear_sight_and_preserves_duplicate_heads(self):
        p = dict(pose_id=1, q_rad=[0.0]*7, fast_body_filter=True,
                 clear_positive_heads=[2], margins_m=[-0.1,-0.1,0.02,0.01])
        duplicate = dict(p, pose_id=2, clear_positive_heads=[3])
        visible = endpoints(dict(representatives=[p, duplicate, dict(p, fast_body_filter=False),
                                                   dict(p, clear_positive_heads=[])]))
        self.assertEqual([(r["pose_ids"], r["heads"]) for r in visible], [([1,2],[2,3])])

    def test_projected_solution_needs_connector_to_requested_joint_pose(self):
        target, projected = [0.2]*7, [-0.6]*7
        route = dict(returned_route=True, q_target=target,
                     search=dict(route=dict(terminal=projected, waypoints=[projected])))
        paths = dict(candidates(dict(q=target), dict(routes=[route]), []))
        self.assertEqual(paths["roadmap_then_exact_0"], [projected, target])
        self.assertTrue(all(v[-1]==target for v in paths.values()))

    def test_curve_receipt_binds_raw_numbers_map_and_both_native_stamps(self):
        q=np.zeros((2,7))
        curve=(np.array([0,.10]),q,q,q)
        key=curve_key(curve)
        proof=dict(passed=True, final_gcdf_pass=True, wrist_occupied_cells=[], pairs=12,
                   q0=q[0].tolist(), q1=q[1].tolist(), stamp=123,
                   vbc=dict(stamp=123, sequence=1, session="frozen-d3",success=True,violation=False,n=0))
        with TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"receipts").mkdir()
            file=root/"receipts"/(key+".json")
            def write():
                file.write_text(json.dumps(dict(curve_sha256=key,scope=dict(map_sha256="m"),result=proof)))
            write()
            self.assertTrue(verify_curve(root,curve,key,"m")["passed"])
            with self.assertRaises(ValueError): verify_curve(root,curve,key,"different")
            with self.assertRaises(ValueError): verify_curve(root,(curve[0]*2,q,q,q),key,"m")
            proof["vbc"]["stamp"]=122
            write()
            with self.assertRaises(ValueError): verify_curve(root,curve,key,"m")

    def setUp(self):
        self.a = [0.0] * 7
        self.b = [0.03] + [0.0] * 6
        self.c = [0.04] + [0.0] * 6
        self.roadmap = {
            "routes": [
                dict(
                    q_target=self.c,
                    search={"route": {"terminal": self.b, "waypoints": [self.b]}},
                )
            ]
        }
        self.native = dict(
            native=dict(
                map_sha256="frozen",
                unknown_policy="enforce",
                executable_task_research=True,
                occupied_gcdf_margin_m=0.017,
            ),
            attempts=[
                dict(
                    candidate=0,
                    method="native_roadmap",
                    sensor=6,
                    q_target=self.b,
                    reached=True,
                    initial_measured_brake=make_step(101, self.a, self.a),
                    steps=[make_step(102, self.a, self.b)],
                )
            ],
            qualified=[
                dict(candidate=0, method="native_roadmap", sensor=6, q=self.b, steps=1)
            ],
        )

    def check(self, doc):
        return native_proofs(doc, self.a, self.roadmap, "frozen", Representatives())

    def test_returned_wrist_pose_and_individual_native_receipts(self):
        proof = self.check(self.native)
        reconstruct_curves(proof, self.roadmap, self.a, [0.0] * 7)
        (row,) = proof
        self.assertTrue(row["reached"])
        self.assertEqual(row["planned_movements"], 1)
        self.assertEqual(row["receipts"][1]["endpoint_pose_id"], row["target_pose_id"])
        self.assertTrue(row["receipts"][1]["reconstructed_curve"]["duration_s"] > 0.1)
        self.assertEqual(row["receipts"][1]["q1"], self.b)
        self.assertNotEqual(row["receipts"][1]["q1"], self.c)

    def test_consistent_stamp_and_joint_chain_required(self):
        for changes in (
            "vbc_stamp",
            "session",
            "sequence",
            "q0",
            "q1",
            "gcdf_min",
            "map_sha",
            "missing_chain",
        ):
            with self.subTest(changes=changes):
                n = deepcopy(self.native)
                s = n["attempts"][0]["steps"][0]
                if changes == "vbc_stamp":
                    s["vbc"]["stamp"] = 101
                elif changes == "session":
                    s["vbc"]["session"] = "historical"
                elif changes == "sequence":
                    s["vbc"]["sequence"] = 1
                elif changes == "q0":
                    s["q0"] = self.c
                elif changes == "q1":
                    s["q1"] = self.c
                elif changes == "gcdf_min":
                    s.update(occupied_pairs=1, hard_learned_min=0.016)
                elif changes == "map_sha":
                    n["native"]["map_sha256"] = "different"
                else:
                    n["attempts"] = []
                with self.assertRaises(ValueError):
                    self.check(n)

    def test_native_rejection_preserves_failed_step_and_has_no_positive(self):
        n = deepcopy(self.native)
        n["qualified"] = []
        n["attempts"][0].update(
            steps=[make_step(102, self.a, self.b, True)], reached=False
        )
        (row,) = self.check(n)
        self.assertFalse(row["reached"])
        self.assertEqual(row["passed_movements"], 0)
        self.assertTrue(row["receipts"][-1]["vbc"]["violation"])
        self.assertEqual(self.check(None), [])

    def test_equal_representatives_share_evaluation_but_keep_each_provenance(self):
        catalog = Representatives()
        measured = catalog.add(self.a, "measured")
        duplicate = catalog.add(list(self.a), "search", head=6)
        distinct = catalog.add([1e-14] + self.a[1:], "second")
        self.assertEqual(measured, duplicate)
        self.assertNotEqual(measured, distinct)
        self.assertEqual(
            [r["role"] for r in catalog.rows[measured]["sources"]],
            ["measured", "search"],
        )


if __name__ == "__main__":
    unittest.main()
