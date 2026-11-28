#!/usr/bin/env python3
import copy
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src/care_visibility_cdf/scripts")
)
from bounded_visibility_recovery import certified_distinct_q
from candidate_replacement_runtime import CandidateReplacement
from replacement_execution_runtime import ReplacementExecution
from observation_identity import observation_token
from proposal_contract import classify_proposal, local_step_geometry, replacement_target

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from score_replacement_evidence import (
    active_tenure,
    eligible_commits,
    eligible_window,
    final_class,
    grid_index,
    measured_motion,
    measured_packet_hits,
    ray_match,
)
from replay_replacement_contract import replay

FEATURE = "CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT"


def proposal(start=-0.018, end=-0.010):
    q = [0.04] + [0.0] * 6
    return dict(
        q_vis=q,
        q_zero=[0.0] * 7,
        q_vis_joint_mask=[1.0] * 7,
        per_sensor_selected_sensor_id=2,
        per_sensor_selected_sensor_frame="link3_sensor1_tof_link",
        per_sensor_selected_rank=1,
        per_sensor_hybrid=dict(
            proposal_kind="local_r1_direction",
            selected_sensor_id=2,
            candidates=[
                dict(sensor_id=2, q=q, start_margin_m=start, target_margin_m=end)
            ],
        ),
    )


class Geometry:
    def __init__(self, start, end, external=False, occluded=False):
        self.start, self.end, self.external, self.occluded = (
            start,
            end,
            external,
            occluded,
        )

    def _fov_objective(self, *args):
        return self.start

    def _candidate_geometry(self, points, q, sid, minimum_conservative_g):
        return dict(
            accepted=False,
            reject_reason="nominal_fov",
            min_conservative_g=self.end,
            min_nominal_margin=-0.003,
            conservative_passes=self.end > minimum_conservative_g,
            any_primitive_self_occluded=self.occluded,
            external_occlusion={"blocked": self.external},
        )


def apply(kind, result, geom):
    data = dict(
        id=1,
        generation_event_id="oldgen",
        q_vis=np.zeros(7),
        points=np.array([[0.2, 0.1, 0.4]]),
    )
    old = observation_token(data)
    node = SimpleNamespace(
        _obligations=[data],
        _dependency_pins={},
        _trace_measured=(np.zeros(7), 1.0),
        _schedule_publish_lock=threading.RLock(),
        _obligation_lock=threading.RLock(),
        _per_sensor_runtime=geom,
        per_sensor_replacement_min_conservative_g=-0.02,
        _trace_published_target={"observation_token": old},
    )
    node._publish_schedule = lambda: node._trace_published_target.update(
        observation_token=observation_token(data)
    )
    log = []
    sent = []
    runtime = kind(node, lambda: 1.0, sent.append, lambda e, **kw: log.append((e, kw)))
    grant = dict(mode_epoch="3", query_stamp_ns="22")
    p = dict(
        lineage="f",
        reason="fixture",
        request_id=1,
        active_id=1,
        event={"observation_token": old},
        points=data["points"],
        region="region",
        previous_q=np.zeros(7),
        offered_wall=1.0,
    )
    runtime.families["f"] = set()
    runtime._current = lambda target: target is p
    hybrid = result.get("per_sensor_hybrid")
    detail = dict(hybrid=hybrid)
    if kind is ReplacementExecution:
        runtime._expired = lambda *args: False
        runtime._points = lambda item: item["points"]
        runtime._apply_generated(
            p,
            grant,
            result,
            hybrid,
            p["points"],
            np.zeros(7),
            dict(minimum_conservative_g=-0.02),
            1.0,
            detail,
        )
    else:
        runtime._legacy_expired = lambda *args: False
        runtime._apply_legacy_result(p, grant, result, np.zeros(7), detail)
    return log, sent, data


class LocalDirectionTests(unittest.TestCase):
    def test_unarmed_trial_with_a_saved_archive_is_excluded(self):
        receipt = dict(
            status="COMPLETE",
            result=dict(archive_sha256="abc", benchmark_window={"valid": False}),
        )
        self.assertFalse(eligible_window(receipt))
        receipt["result"]["benchmark_window"]["valid"] = True
        self.assertTrue(eligible_window(receipt))
        receipt["status"] = "RUNNING"
        self.assertFalse(eligible_window(receipt))

    def test_exclusive_outcomes_preserve_observation_censoring_and_live_geometry(self):
        base = dict(
            native_disposition="granted",
            native_granted=True,
            joint_candidate_built=False,
            geometry_passed=False,
            commits=[],
            echo=None,
            model_return=False,
        )
        cases = [
            ({"final": "context_changed"}, "no_direction", "native_granted"),
            (
                {
                    "final": "reservation_denied",
                    "native_disposition": "denied",
                    "native_granted": False,
                },
                "no_direction",
                "requested",
            ),
            (
                {"final": "no_model_return_at_window_end", "right_censored": True},
                "right_censored",
                "native_granted",
            ),
            (
                {
                    "final": "no_model_return_at_window_end",
                    "right_censored": True,
                    "native_disposition": "no_decision",
                    "native_granted": False,
                },
                "native_not_accepted",
                "requested",
            ),
            (
                {
                    "final": "stale_measured_state",
                    "model_return": True,
                    "joint_candidate_built": True,
                },
                "joint_candidate_built",
                "joint_candidate_built",
            ),
            (
                {"final": "direction_no_progress", "model_return": True},
                "direction_no_progress",
                "model_return",
            ),
            (
                {"final": "contract_error", "model_return": True},
                "contract_error",
                "contract_error",
            ),
            (
                {
                    "final": "geometry_rejected:conservative_fov",
                    "joint_candidate_built": True,
                },
                "geometry_rejected:conservative_fov",
                "joint_candidate_built",
            ),
            (
                {
                    "final": "geometry_passed",
                    "geometry_passed": True,
                    "right_censored": True,
                },
                "right_censored",
                "geometry_passed",
            ),
            (
                {"final": "candidate_not_distinct", "geometry_passed": True},
                "geometry_passed",
                "geometry_passed",
            ),
            (
                {"final": "planner_rejected:gcdf", "geometry_passed": True},
                "planner_rejected:gcdf",
                "planner_rejected",
            ),
            ({"final": "committed", "commits": [{}]}, "committed", "committed"),
            (
                {
                    "final": "blocked_region_echo",
                    "commits": [{}],
                    "echo": {"sensor": 3},
                },
                "blocked_region_echo",
                "blocked_region_echo",
            ),
        ]
        for extra, expected, stage in cases:
            with self.subTest(extra=extra):
                self.assertEqual(final_class(dict(base, **extra)), (expected, stage))

    def test_archived_153_model_returns(self):
        root = next(
            (
                d
                for d in Path(__file__).resolve().parents
                if (
                    d
                    / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round2/window_inputs"
                ).is_dir()
            ),
            None,
        )
        if root is None:
            self.skipTest("archived case014 inputs are not in this checkout")
        inputs = (
            root
            / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round2/window_inputs"
        )
        with TemporaryDirectory() as folder:
            report = replay(root, inputs, Path(folder))
        self.assertEqual(report["counts"]["kinds"], {"local_r1_direction": 153})
        for record in report["returns"]:
            sensor = record["selected_sensor"]
            actuated = (2, 3, 4, 7)[sensor // 2]
            self.assertEqual(
                record["reconstructed_joint_mask"],
                [1.0] * actuated + [0.0] * (7 - actuated),
            )
            frame = ("link2", "link3", "link4", "EE")[sensor // 2]
            self.assertEqual(
                record["reconstructed_sensor_frame"],
                f"{frame}_sensor{sensor % 2 + 1}_tof_link",
            )
            self.assertIsNone(record["recovered_q_zero"])
            self.assertIsNone(record["recovered_top_level_rank"])
        self.assertEqual(
            report["counts"]["frozen_geometry"],
            {"geometry_rejected:conservative_fov": 153},
        )

    def test_only_matching_live_token_and_signed_knots_bind_a_motion(self):
        ev = dict(
            new_token="B",
            old_token="A",
            mode_epoch=3,
            points=[[0.1, 0, 0.5]],
            selected_joint_candidate=[0.04] * 7,
            selected_sensor_id=3,
            obligation_id=2,
            monotonic_s=12,
            generation_started_wall=9,
        )
        scheduled = dict(
            observation_token="B", sensor=3, obligation_id=2, q_vis=[0.04] * 7
        )
        trace = [
            dict(stage="scheduled", ros_s=1.0, monotonic_s=11, fields=scheduled),
            dict(
                stage="acquisition_published",
                ros_s=2.0,
                monotonic_s=13,
                fields={"active_observation_token": "C"},
            ),
        ]
        life = active_tenure(trace, ev, 5 * 10**9)
        self.assertEqual(life[:2], (10**9, 2 * 10**9))
        raws = {4: dict(ros_ns=1200000000, identity=("B", "B", 3, 7))}
        verdict = dict(
            raw_candidate_stamp_ns="4",
            audited_trajectory_stamp_ns="6",
            execution_stamp_ns="9",
            result="safe",
            committed="1",
        )

        def test(receipt=1400000000, signed={9}, entries=raws):
            return eligible_commits(
                ev, life, entries, {4}, {6}, signed, [(receipt, verdict)]
            )[0]

        self.assertEqual(test()[0]["execution_stamp_ns"], 9)
        self.assertFalse(test(receipt=2 * 10**9))
        self.assertFalse(test(signed=set()))
        self.assertFalse(
            test(entries={4: dict(ros_ns=1200000000, identity=("B", "A", 3, 7))})
        )
        self.assertFalse(
            test(entries={4: dict(ros_ns=1200000000, identity=("B", "B", 4, 7))})
        )
        self.assertIsNone(
            active_tenure(trace, dict(ev, selected_sensor_id=1), 5 * 10**9)
        )

    def test_source_echo_uses_target_cell_and_a_measured_hit(self):
        region = {grid_index([0.2, 0, 0.5])}
        self.assertEqual(
            ray_match((0.2, 0, 0.5, 0, 0, 0.5, 1, 3), region)[2], "hit_endpoint"
        )
        self.assertEqual(
            ray_match((0.4, 0, 0.5, 0, 0, 0.5, 1, 3), region)[2],
            "free_traverse_from_measured_hit",
        )
        self.assertIsNone(ray_match((0.2, 0, 0.5, 0, 0, 0.5, 0, 3), region))
        self.assertIsNone(ray_match((0.2, 0.1, 0.5, 0, 0.1, 0.5, 1, 3), region))

    def test_wire_field_order_and_native_sensor_capture_time(self):
        from sensor_msgs.msg import PointField as F
        from sensor_msgs.point_cloud2 import create_cloud
        from std_msgs.msg import Header

        layout = [
            ("x", 0, F.FLOAT32),
            ("y", 4, F.FLOAT32),
            ("z", 8, F.FLOAT32),
            ("sensor_id", 12, F.INT32),
            ("origin_x", 16, F.FLOAT32),
            ("origin_y", 20, F.FLOAT32),
            ("origin_z", 24, F.FLOAT32),
            ("hit", 28, F.UINT8),
            ("source_stamp_sec", 29, F.UINT32),
            ("source_stamp_nsec", 33, F.UINT32),
        ]
        msg = create_cloud(
            Header(),
            [F(name=n, offset=o, datatype=t, count=1) for n, o, t in layout],
            [
                (0.2, 0, 0.5, 3, 0, 0, 0.5, 1, 10, 7),
                (0.4, 0, 0.5, 1, 0, 0, 0.5, 1, 9, 100),
                (0.2, 0, 0.5, 4, 0, 0, 0.5, 0, 10, 9),
            ],
        )
        region = {grid_index([0.2, 0, 0.5])}
        sensors = {3: 10_000_000_007, 1: 9_000_000_100, 4: 10_000_000_009}
        all_hits = measured_packet_hits(msg, region, sensors, 8 * 10**9, 11 * 10**9)
        self.assertEqual(
            {h[0] for h in all_hits},
            {"hit_endpoint", "free_traverse_from_measured_hit"},
        )
        later = measured_packet_hits(msg, region, sensors, 10**10, 11 * 10**9)
        self.assertEqual(
            later, [("hit_endpoint", 3, grid_index([0.2, 0, 0.5]), sensors[3])]
        )
        self.assertFalse(measured_packet_hits(msg, region, {}, 8 * 10**9, 11 * 10**9))

    def test_joint_motion_requires_matching_live_tracker_and_measured_delta(self):
        import io
        from zipfile import ZipFile

        fixture = io.BytesIO()
        with ZipFile(fixture, "w") as z:
            header = ["field.header.stamp"] + [
                "field." + v + str(k)
                for v in ("position", "velocity")
                for k in range(7)
            ]
            rows = [
                [t] + [q] * 7 + [dq] * 7
                for t, q, dq in [
                    (11, 0.0, 0.4),
                    (16, 0.2, 0.4),
                    (21, 0.3, 0),
                    (24, 0.31, 0.002),
                    (26, 0.32, 0.2),
                ]
            ]
            z.writestr(
                "run/joint_states.csv",
                "\n".join(",".join(map(str, r)) for r in [header] + rows) + "\n",
            )
        tracker = [(10, 9), (15, 9), (18, None), (20, 4), (27, 4)]
        row = dict(
            request_id=1,
            commits=[dict(execution_stamp_ns=4, verdict_ros_ns=20)],
            valid_from_ros_ns=10,
            valid_until_ros_ns=28,
        )
        with ZipFile(fixture) as z:
            measured_motion(z, tracker, [row])
        self.assertEqual(row["first_measured_motion_ns"], 26)
        self.assertAlmostEqual(row["measured_q_travel_inf_rad"], 0.02)

    def test_three_callers_agree_and_never_treat_a_proposal_as_a_signed_motion(self):
        with patch.dict(os.environ, {FEATURE: "true"}):
            good = proposal()
            self.assertTrue(certified_distinct_q(good, [0.0] * 7))
            for kind in (CandidateReplacement, ReplacementExecution):
                log, sent, ob = apply(kind, good, Geometry(-0.018, -0.010))
                self.assertEqual(
                    [e for e, _ in log],
                    [
                        "joint_candidate_built",
                        "geometry_passed",
                        "applied_requires_existing_gates",
                    ],
                )
                self.assertIn(
                    "generation_result=applied_requires_existing_gates", sent[0]
                )
                self.assertIn(
                    "mode_epoch=3 query_stamp_ns=22 observation_token=", sent[0]
                )
                self.assertEqual(ob["per_sensor_selected_sensor_id"], 2)
                np.testing.assert_equal(ob["q_vis"], good["q_vis"])
                bad = copy.deepcopy(good)
                del bad["per_sensor_selected_sensor_id"]
                self.assertFalse(certified_distinct_q(bad, [0.0] * 7))
                log, sent, _ = apply(kind, bad, Geometry(-0.018, -0.010))
                self.assertEqual([e for e, _ in log], ["contract_error"])
                self.assertIn(
                    "contract_error_field=per_sensor_selected_sensor_id", sent[0]
                )
                self.assertIn("new_token=none", sent[0])

    def test_no_directions_no_gain_and_mixed_heads(self):
        self.assertEqual(
            classify_proposal(
                {
                    "per_sensor_hybrid": {
                        "proposal_kind": "local_r1_direction",
                        "candidates": [],
                    }
                }
            )[0],
            "no_direction",
        )
        d = proposal(-0.02, -0.02)
        self.assertEqual(classify_proposal(d)[0], "direction_no_progress")
        d["per_sensor_hybrid"]["candidates"].append(
            dict(sensor_id=0, q=[0.0] * 7, start_margin_m=-0.2, target_margin_m=-0.1)
        )
        self.assertEqual(
            classify_proposal(d)[0:4:3],
            ("rejected_direction", "selected_direction_no_progress"),
        )
        d["per_sensor_selected_sensor_id"] = True
        self.assertEqual(classify_proposal(d)[0], "contract_error")

    def test_accepted_view_and_hard_geometry(self):
        pose = proposal()
        pose["per_sensor_hybrid"] = {
            "accepted": True,
            "selected_q_vis": pose["q_vis"],
            "selected_sensor_id": 2,
            "selected_joint_mask": [1.0] * 7,
            "selected_sensor_frame": "sensor",
            "selected_rank": 1,
        }
        self.assertEqual(replacement_target(pose)[0]["kind"], "accepted_view")
        pose["per_sensor_hybrid"]["accepted"] = False
        self.assertEqual(classify_proposal(pose)[0], "rejected_view")
        candidate = replacement_target(proposal())[0]
        for g, reason in [
            (Geometry(-0.3, -0.10), "conservative_fov"),
            (Geometry(-0.02, -0.025), "selected_direction_no_progress"),
            (Geometry(-0.018, -0.01, True), "external_occupied_occlusion"),
            (Geometry(-0.018, -0.01, False, True), "primitive_self_occlusion"),
        ]:
            verdict = local_step_geometry(g, [[0, 0, 0.4]], candidate, -0.02)
            self.assertEqual(verdict["reject_reason"], reason)
            self.assertFalse(verdict["accepted"])


if __name__ == "__main__":
    unittest.main()
