#!/usr/bin/env python3
"""Keep source-bound R1 evidence distinct from a cross-run timing comparison."""

from pathlib import Path
import sys
import io
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_round7_r1 import case_repeat, configuration_of, generation_outcomes, pair, source_frontiers
from audit_late_recovery import owned_replacements


def action(t, when, q=0.1):
    return dict(
        request_id=1,
        token=t,
        product="issued_command",
        grid_cells=[[21, 19, 14]],
        sensor=4,
        direction=0,
        mask=[1] * 7,
        q_vis=[q] * 7,
        wall_from_s=when,
        valid_from_ros_ns=int(when * 1e9),
        valid_until_ros_ns=int((when + 0.1) * 1e9),
    )


class Comparison(unittest.TestCase):
    def test_loaded_and_clean_windows_have_distinct_same_seed_groups(self):
        for stage, loaded, clean in [("baseline", "c617btclutter1", "c617btcleanclutter1"),
                                     ("baseline", "c617btempty1", "c617btcleanempty1"),
                                     ("g2", "c617g2clutter1", "c617g2cleanclutter1")]:
            self.assertEqual(configuration_of(stage, loaded), stage+"_loaded")
            self.assertEqual(configuration_of(stage, clean), stage)
        self.assertEqual(case_repeat("c617g2cleanempty3retry1"), 3)
        self.assertEqual(configuration_of("g5", "c617g5rclutter1"), "g5r")
        self.assertEqual(configuration_of("g5","c617g5rcclutter1",
             "0718ff3ed0d825f506f0c7c7ab51623b1f4079a238fdf3b1961c14f4c385c58f"),"g5r")
        self.assertEqual(configuration_of("g5","c617g5rcclutter1",
             "0718ff3ed0d825f506f0c7c7ab51623b1f4079a238fdf3b1961c14f4c385c58f",
             "4cefb0a2dcbee10c74d98bf2b27d374c43542907ce64f37b40a91ac993af616e"),"g5r_bounded")
        self.assertEqual(configuration_of("g2", "c617g2dupclutter1"), "g2_duplicate_replan")

    def test_late_failure_only_takes_the_owning_replacement_identity(self):
        same = dict(request_id="15", mode_epoch="3", query_stamp_ns="10",
                    observation_token="token", obligation_id="8")
        reserve = dict(same, action="reserve", trigger_raw_candidate_stamp_ns="42")
        good = dict(same, action="finish", generation_result="direction_no_progress")
        other = dict(same, action="finish", observation_token="foreign")
        grant = dict(same, granted="1")
        rows = [(21, reserve), (22, other), (23, good), (24,dict(good,request_id="16"))]
        (matched,) = owned_replacements(42, rows, [(21,grant),(21,dict(grant,query_stamp_ns="9"))])
        self.assertEqual(matched["finish"], [(23,good)])
        self.assertEqual(matched["grant"], [(21,grant)])
        self.assertEqual(owned_replacements(45,rows,[]),[])

    def test_obsolete_requires_the_same_real_source_and_bundle(self):
        class Archive:
            def open(self, name):
                return io.BytesIO(
                    b"10,care_vbc_v1_7_2,0,0,0,2,.2,1,.1,0,.7\n"
                    b"11,care_vbc_v1_7_3,0,0,0,3,.2,1,.1,0,.7\n"
                )

        stamp = {"trajectory_stamp_ns": "7", "bundle_seq": 2}
        obs = [
            dict(
                stage="near_prefix_partition",
                monotonic_s=0.1,
                fields=dict(
                    vbc_identity=stamp,
                    decisions=[dict(deferred_points=[[0.1, 0, 0.7]])],
                ),
            ),
            dict(
                stage="pending_work_obsolete",
                monotonic_s=0.2,
                fields=dict(
                    vbc_identity=stamp,
                    reason="accepted_task_prefix",
                    phase="before_generation",
                    actual_observation_completed=False,
                ),
            ),
        ]
        a, b = source_frontiers(
            Archive(), obs, dict(start_ros_ns=1, end_ros_ns=11, start_monotonic_s=0.0)
        )
        self.assertEqual(a["dispositions"][0]["kind"], "deferred_points")
        self.assertEqual(a["obsolete"][0]["reason"], "accepted_task_prefix")
        self.assertEqual((b["dispositions"], b["obsolete"]), ([], []))

    def test_same_cell_action_is_not_unique_same_command(self):
        ref = dict(tag="older", actions=[action("old", 0.5)])
        cur = dict(
            tag="new",
            actions=[action("new", 0.75, 0.2)],
            anchors=[(0.0, 0.0), (1.0, 1.0)],
            native=[([1], [{}]), ([1], [{}])],
            generations=[],
            causes=[],
        )
        (one,) = pair(ref, cur)
        self.assertEqual(
            one["geometry_match"], "same_objective_head_direction_mask_changed_q"
        )
        self.assertEqual(one["exact_match"], [])
        self.assertEqual(one["current_context"]["status"], "same_elapsed_task_time")
        self.assertEqual(one["same_cell_generation_evidence"], [])

    def test_generated_but_unscheduled_and_postpublication_native_refusal(self):
        def event(stage, t, **fields):
            return dict(stage=stage, monotonic_s=t, ros_s=t, fields=fields)

        def f(g, t):
            return dict(
                generation_event_id=g, observation_token=t, points=[[0.1, 0.0, 0.7]]
            )

        a, b = f("active", "alpha"), f("pending", "beta")
        trace = [
            event("generation_started", 0.0, **a),
            event("generation_started", 0.05, **b),
            event("generated", 0.10, **b),
            event("generated", 0.12, **a),
            event("scheduled", 0.15, **a),
            event(
                "local_r1_refused",
                0.2,
                observation_token="beta",
                reason="test_unrelated",
            ),
            event(
                "local_r1_refused",
                0.22,
                observation_token="alpha",
                reason="measured_hold",
            ),
        ]
        earlier, later = generation_outcomes(trace, {"start_monotonic_s": 0.0})
        self.assertEqual(earlier["outcome"], "published")
        self.assertEqual(
            [r["reason"] for r in earlier["native_refusal_after_issue"]],
            ["measured_hold"],
        )
        self.assertEqual(
            later["outcome"], "generated_token_without_matching_publication"
        )
        self.assertEqual(later["native_refusal_after_issue"], [])


if __name__ == "__main__":
    unittest.main()
