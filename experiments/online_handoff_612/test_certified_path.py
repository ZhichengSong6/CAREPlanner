"""H3 geometric shape, G5 replay, certificate ownership and brake-deadline regressions."""

import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
import os
import sys

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts")
)

import numpy as np
from certified_path_contract import (
    path_record,
    segments,
    verify_segment,
)
from certified_path_runtime import Executor, message, ros_time
from certified_path_search import PathSearch


class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["CARE_CERTIFIED_REPLAY_ROOT"])
        rt = root / ".runtime_tmp/c617g5finalclutter1/baseline/fixed/runtime"
        s = root / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
        cls.urdf = rt / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        cls.search = PathSearch(
            cls.urdf,
            s / "612_round7/g1/brake_start_envelope.json",
            s / "612_round5/e1/tracking_envelope.json",
        )
        cls.table = cls.search.table
        cls.path = [np.zeros(7), np.eye(7)[2] * 0.4]
        cls.record = path_record(cls.path, 100, "a" * 64, cls.table.sha256)

    def test_one_axis_prefixes_and_fallbacks(self):
        pieces = segments(self.path, self.table)
        self.assertGreater(len(pieces), 1)
        end = None
        for s in pieces:
            desc = dict(s, path_id=self.record["path_id"])
            traj = message(s["points"], 100)
            self.assertLessEqual(verify_segment(self.record, desc, traj), 1e-6)
            qs = np.asarray([p.positions for p in traj.points])
            np.testing.assert_array_equal(
                qs[:, [0, 1, 3, 4, 5, 6]], np.zeros((len(qs), 6))
            )
            if end is not None:
                np.testing.assert_allclose(qs[0], end, atol=1e-13)
            end = next(q for t, q, v, a in s["points"] if np.isclose(t, s["prefix_s"]))
        np.testing.assert_allclose(end, self.path[-1], atol=1e-13)

    def test_wrong_token_off_edge_and_forged_tail(self):
        s = segments(self.path, self.table)[0]
        desc = dict(s, path_id=self.record["path_id"])
        tr = message(s["points"], 100)
        for i in (0, 4):
            changed = copy.deepcopy(tr)
            changed.points[-1].positions[i] = 2e-6
            with self.assertRaises(ValueError):
                verify_segment(self.record, desc, changed)
        changed = copy.deepcopy(tr)
        changed.points[1].velocities[0] = 0.02
        with self.assertRaises(ValueError):
            verify_segment(self.record, desc, changed)
        with self.assertRaises(ValueError):
            verify_segment(self.record, dict(desc, path_id="b" * 64), tr)

    def test_unsupported_full_speed_phase_returns_a_named_refusal(self):
        import time
        from unittest.mock import patch
        from unified_margin import LINKS

        filled = dict(r_m=0.01)
        bins = {
            link: dict(
                max_calibrated_speed_mps=0.1,
                phases=dict(hold=[filled, None], start=[filled, filled]),
            )
            for link in LINKS
        }
        bins[LINKS[1]]["phases"]["start"][1] = None
        table = SimpleNamespace(edges=(0.01, 0.1), rows=bins, sha256="a" * 64)
        root = Path(os.environ["CARE_CERTIFIED_REPLAY_ROOT"])
        study = root / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
        with patch("phase_envelope.PhaseEnvelope.load", return_value=table):
            search = PathSearch(
                self.urdf,
                None,
                study / "612_round5/e1/tracking_envelope.json",
                "fixture",
            )
        state = np.zeros(np.prod(search.cert.dims), dtype=np.uint8)
        with patch.object(
            search.cert,
            "check",
            side_effect=AssertionError("unsupported domain evaluated"),
        ):
            route, result = search.run(
                self.path[0], [self.path[1]], 10, state, None, time.monotonic() + 1.0
            )
        self.assertIsNone(route)
        self.assertEqual(result["reason"], "certified_phase_without_evidence")
        self.assertEqual(
            result["missing_phase_bins"],
            [dict(link=LINKS[1], phase="start", speed_bin=1)],
        )

    def test_replays_do_not_sign_a_global_speed_infeasible_start(self):
        from audit_mount_envelope import open_bag
        from slow_motion_attribution import archive_case, read
        from zipfile import ZipFile
        import time

        root = Path(os.environ["CARE_CERTIFIED_REPLAY_ROOT"])
        base = (
            root
            / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round7"
        )
        for i in range(1, 4):
            tag = "c617g5finalclutter" + str(i)
            session = read(base / "g5" / (tag + "_viewpoint.json"))["sessions"][0]
            stamp = session["frontier_stamp_ns"]
            _, archive, _ = archive_case(root, tag)
            with ZipFile(archive) as z, open_bag(
                z.read("run/geometry_observations.bag")
            ) as bag:
                state = next(
                    self.search.grid.states_from_grid(m)
                    for _, m, _ in bag.read_messages(topics=[self.search.grid.GRID])
                    if m.header.stamp.to_nsec() == stamp
                )
            route, reason = self.search.run(
                session["measured_q"],
                [self.path[-1]],
                stamp,
                state,
                lambda *a: self.fail("Precheck should stop before querying GCDF"),
                time.monotonic() + 1,
            )
            self.assertIsNone(route)
            self.assertEqual(reason["reason"], "start_infeasible")
            self.assertEqual(reason["witness"]["reason"], "outside_grid")

    def test_checked_path_on_open_fixture_and_occupied_gcdf_refusal(self):
        import time
        from unittest.mock import patch

        # This open-map fixture exercises the positive path of the search.
        # The archived G5 trials above always use their frozen G2 calibration.
        floors = np.full_like(self.search.margins, 0.006)
        floors[0] = 0.0
        state = np.ones(int(np.prod(self.search.cert.dims)), dtype=np.uint8)
        state[0] = 2
        calls = []

        def clear(q, cells, deadline):
            calls.append(len(q))
            return None

        with patch.object(self.search, "margins", floors):
            route, info = self.search.run(
                self.path[0], [self.path[-1]], 100, state, clear, time.monotonic() + 1
            )
            self.assertEqual(info["reason"], "direct")
            np.testing.assert_array_equal(route["vertices"], self.path)
            self.assertGreaterEqual(sum(calls), 41)

            def refuse(q, cells, deadline):
                raise RuntimeError("gcdf_refused_fixture")

            with self.assertRaisesRegex(RuntimeError, "gcdf_refused_fixture"):
                self.search.run(
                    self.path[0],
                    [self.path[-1]],
                    100,
                    state,
                    refuse,
                    time.monotonic() + 1,
                )

    def test_multiedge_never_cuts_corner(self):
        vertices = self.path + [self.path[-1] + np.eye(7)[5] * 0.12]
        record = path_record(vertices, 101, "a" * 64, self.table.sha256)
        for piece in segments(vertices, self.table):
            self.assertLessEqual(
                verify_segment(
                    record,
                    dict(piece, path_id=record["path_id"]),
                    message(piece["points"], 101),
                ),
                1e-6,
            )

    def test_same_map_timestamp_and_different_state_changes_identity(self):
        self.assertNotEqual(
            self.record["path_id"],
            path_record(self.path, 100, "b" * 64, self.table.sha256)["path_id"],
        )

    def test_signed_successor_lease_and_deadline(self):
        import threading
        from unittest.mock import patch

        part = segments(self.path, self.table)[1]
        s = dict(
            part,
            path_id=self.record["path_id"],
            raw_ns=20,
            predecessor_ns=60,
            handoff_ns=100000000,
            token="bound",
            segment=1,
        )
        ex = Executor.__new__(Executor)
        ex.lock = threading.RLock()
        ex.owner = SimpleNamespace(_last_execution_stamp_ns=60)
        ex.active = dict(
            desc=s,
            record=self.record,
            phase="waiting_for_review",
            step=1,
            token="bound",
            path_id=s["path_id"],
        )
        ex.emit = lambda *a, **kw: None
        tr = message(part["points"], 20)
        with patch("certified_path_runtime.rospy.Timer") as timer:
            self.assertEqual(
                ex.handoff(s, tr, ros_time(90000000), True, lambda: None), "waiting"
            )
            self.assertEqual(
                ex.handoff(s, tr, ros_time(100000000), True, lambda: None), ""
            )
            self.assertEqual(timer.call_count, 1)
            self.assertEqual(
                ex.handoff(s, tr, ros_time(110000000), True, lambda: None),
                "certified_path_handoff_missed",
            )
            ex.owner._last_execution_stamp_ns = 61
            self.assertEqual(
                ex.handoff(s, tr, ros_time(100000000), True, lambda: None),
                "certified_path_predecessor_changed",
            )


if __name__ == "__main__":
    unittest.main()
