import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from run_round9_directed import digest, prediction_receipt


class PredictionRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        out = self.root / "i4/directed_predictions"
        out.mkdir(parents=True)
        frozen = self.root / "i2/final/profiles"
        frozen.mkdir(parents=True)
        name = "c617g5finalclutter1_16937.json"
        self.spec = self.root / "q1_star.json"
        self.spec.write_text(
            json.dumps(dict(q1_star=[0] * 7, suggested_cell=dict(flat=16937)))
        )
        self.curve = frozen / name
        state_sha = hashlib.sha256(bytes(20000)).hexdigest()
        self.curve.write_text(
            json.dumps(
                dict(
                    path_id="path",
                    map_ns=3,
                    map_sha256=state_sha,
                    envelope_sha256="table",
                    vertices=[[0.1] * 7, [0] * 7],
                )
            )
        )
        self.pred = out / name
        ledger = out / "packets"
        ledger.write_bytes(b"physical source")
        maps = out / "maps.npz"
        init = np.zeros(20000, dtype=np.uint8)
        end = init.copy()
        end[16937] = 1
        times = np.full((1, 20000), np.nan)
        times[0, 16937] = 2.0
        np.savez(
            maps,
            initial=init,
            at_end_of_window=end[None, :],
            first_known_by_cell_s=times,
        )
        self.data = dict(
            tag="c617g5finalclutter1",
            target_flat=16937,
            maps=maps.name,
            maps_sha256=digest(maps),
            packet_ledger=ledger.name,
            packet_ledger_sha256=digest(ledger),
            rule_order=["native25"],
            first_target_writes=dict(
                native25=dict(first_predicted_fused_s=2.0, first_source_s=1.99)
            ),
            final_target_by_rule=[1],
            source_clock_sha256="clock",
            physical_heads=8,
            source_head_frames=80,
            initial_map_sha256=state_sha,
            complete_endpoint_view=True,
            complete_endpoint_view_fused_s=3.0,
            fused_packets=10,
            horizon_s=20,
            motion_prefix_duration_s=2.8,
            source_curve=dict(
                file=name,
                sha256=digest(self.curve),
                map_sha256=state_sha,
                map_ns=3,
                path_id="path",
                envelope_sha256="table",
                qualification=dict(service_certified=True, library_sha256="lib"),
            ),
        )

    def freeze(self):
        self.pred.write_text(json.dumps(self.data))
        return prediction_receipt(self.root, "c", 1, self.spec, "table", "lib")

    def test_precomputed_native_fusion_clock_not_individual_sensor(self):
        self.assertEqual(self.freeze()["first_predicted_fused_s"], 2.0)

    def test_prediction_must_belong_to_final_curve(self):
        self.data["source_curve"]["sha256"] = "earlier development profile"
        with self.assertRaises(ValueError):
            self.freeze()

    def test_unknown_to_known_cannot_be_labelled_no_write(self):
        self.data["first_target_writes"]["native25"] = None
        with self.assertRaises(ValueError):
            self.freeze()

    def test_incomplete_physical_clock_cannot_establish_absence(self):
        self.data["complete_endpoint_view"] = False
        with self.assertRaises(ValueError):
            self.freeze()


class DirectedMeasurementTest(unittest.TestCase):
    def setUp(self):
        from score_round9_directed import curve_hash

        z = [0.0] * 7
        end = [0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        part = dict(
            index=0,
            edge=0,
            final=True,
            prefix_s=0.1,
            brake_end_s=0.15,
            points=[[0.0, z, z, z], [0.1, end, z, z], [0.2, end, z, z]],
        )
        self.rec = dict(
            vertices=[z, end],
            map_ns=100,
            map_sha256="a" * 64,
            envelope_sha256="b" * 64,
            segments=[part],
        )
        self.rec["path_id"] = curve_hash(self.rec)
        self.forecast = dict(predicted_write=True, first_predicted_fused_s=2.0)

    def test_changed_ros_stamp_can_prove_same_full_curve(self):
        from score_round9_directed import curve_hash, profile_test

        newer = dict(self.rec, map_ns=101)
        newer["path_id"] = curve_hash(newer)
        del newer["segments"]
        self.assertTrue(profile_test(self.rec, newer, {}, 1)["matched"])

    def test_different_source_map_and_changed_timing_are_distinguished(self):
        from copy import deepcopy
        from score_round9_directed import curve_hash, profile_test

        changed = deepcopy(self.rec)
        changed["map_sha256"] = "c" * 64
        changed["path_id"] = curve_hash(changed)
        r = profile_test(self.rec, changed, {}, 1)
        self.assertFalse(r["matched"])
        self.assertTrue(r["curve"]["matched"])
        changed = deepcopy(self.rec)
        changed["segments"][0]["prefix_s"] += 0.005
        changed["path_id"] = curve_hash(changed)
        r = profile_test(self.rec, changed, {}, 1)
        self.assertFalse(r["matched"])
        self.assertGreater(r["curve"]["max_time_s"], 0.0049)

    def test_later_proof_does_not_own_an_earlier_transition(self):
        from score_round9_directed import first_write

        history = [(100, 0), (200, 0), (250, 1), (300, 1)]
        make = lambda t: dict(replay=dict(qualified=True), evidence=dict(map_ns=t))
        known, proof, start = first_write(history, 150, 300, [make(280)])
        self.assertEqual(known["stamp_ns"], 250)
        self.assertEqual(proof, [])
        self.assertTrue(start)
        self.assertEqual(
            first_write(history, 150, 300, [make(230), make(280)])[1], [make(230)]
        )
        self.assertFalse(first_write(history, 250, 300, [make(280)])[2])

    def test_partial_negative_and_motion_without_owner_never_qualify(self):
        from score_round9_directed import decide, verified_negative

        no = dict(predicted_write=False, first_predicted_fused_s=None)
        self.assertFalse(
            verified_negative({}, [(10, 0)], 10, 180_000_000, 1_000_000_000)
        )
        self.assertFalse(
            decide("c", no, True, False, None, 10, 5, False, True, True)["O4"]
        )
        self.assertFalse(
            decide("c", no, True, False, None, None, 5, True, True, True)["O4"]
        )
        self.assertTrue(
            decide("c", no, True, False, None, 10, 5, True, True, True)["O4"]
        )

    def test_success_uses_real_signed_clock_and_predeclared_time(self):
        from score_round9_directed import decide

        cmd = 1_000_000_000
        signed = 900_000_000
        query = lambda t, sign, src: decide(
            "b", self.forecast, src, True, t, cmd, sign, False, True, False
        )
        self.assertTrue(query(3_500_000_000, signed, True)["O5"])
        self.assertFalse(query(3_500_000_001, signed, True)["O5"])
        self.assertFalse(query(3_000_000_000, signed - 1, True)["O5"])
        self.assertFalse(query(3_000_000_000, signed, False)["O5"])
        self.assertFalse(query(None, signed, True)["O5"])
        c = decide(
            "c",
            self.forecast,
            True,
            True,
            3_000_000_000,
            cmd,
            signed,
            False,
            True,
            False,
        )
        self.assertTrue(c["O4"])
        self.assertFalse(c["mission_success"])

    def test_actual_raw_signed_full_review_and_timed_profile_share_identity(self):
        import rospy
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from certified_path_contract import JOINTS, trajectory_digest
        from score_round9_directed import bound_parts

        rec = self.rec
        raw, exe = 100, 200
        token = "original_viewpoint_owner"
        pid = rec["path_id"]
        t = JointTrajectory()
        t.joint_names = list(JOINTS)
        part = rec["segments"][0]
        for tm, q, v, a in part["points"]:
            t.points.append(
                JointTrajectoryPoint(
                    positions=q,
                    velocities=v,
                    accelerations=a,
                    time_from_start=rospy.Duration.from_sec(tm),
                )
            )
        shared = dict(
            path_id=pid,
            token=token,
            segment=0,
            raw_ns=raw,
            curve_sha256=trajectory_digest(t),
        )
        event = [
            dict(
                event="path_bound",
                token=token,
                segments=1,
                record={k: v for k, v in rec.items() if k != "segments"},
            ),
            dict(event="timed_profile", path_id=pid, token=token, record=rec),
            dict(event="submitted", edge=0, prefix_s=0.1, brake_end_s=0.15, **shared),
            dict(event="committed", signed_ns=195, execution_ns=exe, **shared),
        ]
        verdict = dict(
            committed="1",
            result="safe",
            unified_check="pass",
            unified_envelope_sha256=rec["envelope_sha256"],
            audited_trajectory_stamp_ns="171",
        )
        bounds, parts = bound_parts(
            event,
            {exe: t},
            {(raw, exe): [verdict]},
            {exe: dict(t_ns=209)},
            rec["envelope_sha256"],
        )
        self.assertEqual(bounds[(token, pid)]["record"], rec)
        self.assertEqual(parts[0]["audited_trajectory_stamp_ns"], 171)
        self.assertEqual(parts[0]["path_error_rad"], 0.0)
        self.assertEqual(parts[0]["applied"]["t_ns"], 209)
        self.assertFalse(
            bound_parts(
                event, {exe: t}, {(raw + 1, exe): [verdict]}, {}, rec["envelope_sha256"]
            )[1][0]["audit_valid"]
        )
        self.assertFalse(
            bound_parts(
                event,
                {exe: t},
                {(raw, exe): [dict(verdict, unified_check="state_evidence")]},
                {},
                rec["envelope_sha256"],
            )[1][0]["audit_valid"]
        )


class BlindClockTest(unittest.TestCase):
    def test_duplicate_fused_stamps_keep_original_native_payload_order(self):
        from blind_directed_prediction import source_order

        frame = dict(head=2, source_ns=103, fused_ns=109)
        a = dict(frame, raw_sha256="aa")
        b = dict(frame, raw_sha256="bb")
        self.assertEqual(sorted([b, a], key=source_order)[0], a)

    def setUp(self):
        from types import SimpleNamespace
        from blind_directed_prediction import forecast

        self.sim = forecast

        def frames(q):
            return q[:, 0], np.zeros((len(q), 8))

        def raster(cam, ray):
            return (np.array([int(ray >= 0.45)]), None, None)

        self.scene = SimpleNamespace(
            optics=SimpleNamespace(
                frames=frames, rays=lambda body, cam: body, map_rays=raster
            )
        )
        self.curve = lambda record: SimpleNamespace(
            total=0.5,
            sample=lambda t: (np.repeat(np.asarray(t)[:, None], 7, axis=1), None),
        )
        self.origin = 1_000_000_000
        self.clock = [
            dict(
                head=i,
                source_ns=self.origin + i * 100_000_000,
                fused_ns=self.origin + i * 100_000_000 + 5_000_000,
                raw_sha256="opaque physical receiver digest",
                adapted_sha256="opaque adapted digest",
            )
            for i in range(8)
        ]

    def run_source(self, window=1_000_000_000, missing=(), initial=0):
        return self.sim(
            self.scene,
            {},
            0,
            self.clock,
            self.origin,
            self.origin + window,
            missing,
            initial,
            self.curve,
            lambda scene, body, camera, cell: [dict(geometry_only=True)],
        )

    def test_first_write_uses_fusion_clock_without_looking_at_online_ranges(self):
        result = self.run_source()
        self.assertTrue(result["available"])
        self.assertEqual(result["first_predicted_fused_s"], 0.505)
        self.assertEqual(result["first_predicted_source_s"], 0.5)
        self.assertEqual(result["first_source_witnesses"][0]["head"], 5)

    def test_censored_clocks_are_not_a_no_write_prediction(self):
        result = self.run_source(410_000_000)
        self.assertFalse(result["available"])
        self.assertIsNone(result["predicted_write"])
        self.assertFalse(
            self.run_source(missing=[self.origin + 400_000_000])["available"]
        )
        self.assertFalse(self.run_source(initial=1)["available"])
