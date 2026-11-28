#!/usr/bin/env python3
"""One native lease, an immutable upper observation, and real physical ToF receipts."""

import hashlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src/care_visibility_cdf/scripts")
)
from local_observation_chain import (
    LocalObservationChain,
    choose_cell,
    encode,
    env_cell,
    select_step,
    wire_values,
)
from local_chain_rays import cell_center, cell_key, raw_cloud, ray_counts

CELL = (17, 20, 11)
POINT = cell_center(CELL)
TOKEN = "care_obs_v1_1_real"


class Tensor:
    def __init__(self, x):
        self.x = np.asarray(x)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.x


class Geometry:
    def __init__(self):
        self.q_min_np = np.full(7, -3.0)
        self.q_max_np = np.full(7, 3.0)
        self.sensor_masks = [Tensor([1, 1, 1, 0, 0, 0, 0]) for _ in range(8)]
        self.base = -0.1
        self.scale = 0.25
        self.ok = False
        self.calls = []

    def _fov_objective(self, points, q, sid):
        assert len(points) == 8
        return self.base + self.scale * q[0]

    def _candidate_geometry(self, points, q, sid, minimum_conservative_g):
        self.calls.append(minimum_conservative_g)
        return dict(
            accepted=self.ok,
            reject_reason="accepted" if self.ok else "conservative_fov",
            any_primitive_self_occluded=False,
            external_occlusion=None,
        )


def robot():
    source = SimpleNamespace(
        _per_sensor_runtime=Geometry(),
        _progressive_shared_lock=threading.Lock(),
        device="cpu",
        _trace_published_target=dict(
            observation_token=TOKEN, region_token="real_region"
        ),
        _trace_measured=(np.zeros(7), 1.0),
    )

    def view(p, t, excluded):
        q = t.x[0].copy()
        q[0] += 0.05
        return dict(per_sensor_hybrid=dict(candidates=[dict(sensor_id=1, q=q)]))

    source._local_r1_view = view
    sent = []
    logs = []
    clock = [1.0]
    job = dict(
        request_id=4,
        event=dict(observation_token=TOKEN),
        active_id=1,
        points=np.array([POINT]),
    )
    rt = SimpleNamespace(
        node=source,
        send=sent.append,
        log=lambda e, **d: logs.append((e, d)),
        now=lambda: clock[0],
        lock=threading.RLock(),
        pending=job,
        _release_qp_owner_locked=lambda _: None,
    )
    return (
        LocalObservationChain(rt, CELL),
        job,
        dict(mode_epoch="3", query_stamp_ns="900000000"),
        clock,
        sent,
        logs,
    )


def native(chain, state, **data):
    s = chain.active
    result = chain.event(
        encode(
            dict(
                action="chain_event",
                state=state,
                **s["identity"],
                step=s["step"],
                **data,
            )
        )
    )
    assert result


class StepTests(unittest.TestCase):
    def test_true_active_cell_only(self):
        self.assertEqual(CELL, cell_key([-0.1, 0.05, 0.55]))
        self.assertEqual(CELL, env_cell("17,20,11"))
        self.assertIsNone(choose_cell([POINT], [[0.1, 0, 0.7]], CELL))
        self.assertIsNone(env_cell(None))

    def test_full_geometry_gate_and_bounded_directions(self):
        runtime = Geometry()
        q = np.zeros(7)
        r = dict(sensor_id=1, q=[0.05, 0, 0, 0, 0, 0, 0])
        candidate, _ = select_step(runtime, q, POINT, [r], 0.0)
        self.assertEqual(candidate["reason"], "relative_gain")
        self.assertLess(candidate["target_margin_m"], -0.02)
        r["q"][0] = 0.051
        self.assertIsNone(select_step(runtime, q, POINT, [r], 0.0)[0])
        r["q"][0] = 0.01
        runtime.base = -0.020
        self.assertIsNone(select_step(runtime, q, POINT, [r], 0.0)[0])
        runtime.ok = True
        self.assertEqual(select_step(runtime, q, POINT, [r], 0.0)[0]["fov_checked"], 1)
        runtime._candidate_geometry = lambda *args, **kwargs: dict(
            accepted=False,
            reject_reason="external_occupied_occlusion",
            any_primitive_self_occluded=False,
            external_occlusion=dict(blocked=True),
        )
        self.assertIsNone(select_step(runtime, q, POINT, [r], 0.0)[0])

    def test_far_optical_occlusion_diagnostic_near_requires_complete_view(self):
        runtime = Geometry()
        q = np.zeros(7)
        r = dict(sensor_id=1, q=[0.05, 0, 0, 0, 0, 0, 0])
        runtime._candidate_geometry = lambda *args, **kwargs: dict(
            accepted=False,
            reject_reason="primitive_self_occlusion",
            any_primitive_self_occluded=True,
            external_occlusion=dict(blocked=True),
        )
        c, _ = select_step(runtime, q, POINT, [r], 0.0)
        self.assertGreaterEqual(c["predicted_gain_m"], 0.005)
        self.assertEqual(c["fov_checked"], 0)
        self.assertTrue(c["primitive_self_occluded"])
        self.assertTrue(c["external_occlusion"]["blocked"])
        runtime.base = -0.02
        self.assertIsNone(select_step(runtime, q, POINT, [r], 0.0)[0])

    def test_measured_drift_uses_original_direction_and_preserves_50_mrad_bound(self):
        runtime = Geometry()
        old = np.zeros(7)
        live = np.array([-0.000052] + [0.0] * 6)
        candidate, _ = select_step(
            runtime,
            live,
            POINT,
            [dict(sensor_id=1, q=[0.05] + [0.0] * 6)],
            0.0,
            direction_origin=old,
        )
        self.assertIsNotNone(candidate)
        self.assertLessEqual(candidate["q"][0] - live[0], 0.05)
        # Real directed window moved another 0.414 mrad opposite the R1 direction
        # after the seed sample and before native planning.
        self.assertLess(abs(candidate["q"][0]-(live[0]-.000414)),.05)
        self.assertAlmostEqual(candidate["target_margin_m"],runtime._fov_objective(
            np.zeros((8,3)),np.asarray(candidate["q"]),1))

    def advance(self, chain, clock, sent, amount=0.0):
        torch = SimpleNamespace(as_tensor=lambda x, **kw: Tensor(x), float32=np.float32)
        with patch.dict(sys.modules, torch=torch):
            self.assertTrue(chain.poll())
        request = wire_values(sent[-1])
        self.assertEqual(request["action"], "chain_step")
        i = int(request["step"])
        stamps = dict(
            raw_candidate_stamp_ns=round((clock[0] + 0.01) * 1e9),
            audited_trajectory_stamp_ns=round((clock[0] + 0.02) * 1e9),
            execution_stamp_ns=round((clock[0] + 0.03) * 1e9),
        )
        native(chain, "accepted")
        native(chain, "committed", **stamps)
        clock[0] += 0.1
        done = round(clock[0] * 1e9)
        # A different execution receipt must not complete this motion.
        wrong = dict(stamps, execution_stamp_ns=42)
        native(chain, "completed", completed_stamp_ns=done, **wrong)
        self.assertEqual(chain.active["state"], "await_completed")
        native(chain, "completed", completed_stamp_ns=done, **stamps)
        old = chain.node._trace_measured[0]
        chain.node._trace_measured = (old + np.array([amount] + [0] * 6), clock[0])
        chain.poll()
        self.assertEqual(wire_values(sent[-1])["action"], "chain_feedback")
        self.assertEqual(wire_values(sent[-1])["step"], str(i))

    def test_two_real_low_gains_stop_even_if_native_ready_repeats(self):
        c, p, g, t, sent, _ = robot()
        self.assertTrue(c.try_start(p, g, p["points"]))
        for _ in range(2):
            self.advance(c, t, sent)
            native(c, "ready")
        self.assertEqual(wire_values(sent[-1])["action"], "chain_stop")
        self.assertEqual(wire_values(sent[-1])["reason"], "no_progress")
        self.assertEqual([m for m in sent if "action=reserve" in m], [])

    def test_six_real_completed_steps_and_same_observation_token(self):
        c, p, g, t, sent, _ = robot()
        self.assertTrue(c.try_start(p, g, p["points"]))
        upper = c.node._trace_published_target.copy()
        for _ in range(6):
            self.advance(c, t, sent, 0.05)
            native(c, "ready")
        self.assertEqual(wire_values(sent[-1])["reason"], "step_limit")
        self.assertEqual(c.node._trace_published_target, upper)
        steps = [wire_values(a) for a in sent if a.startswith("action=chain_step ")]
        self.assertEqual([s["step"] for s in steps], list("123456"))
        self.assertEqual({s["request_id"] for s in steps}, {"4"})
        self.assertEqual({s["observation_token"] for s in steps}, {TOKEN})
        self.assertEqual({s["sensor_id"] for s in steps}, {"1"})

    def test_real_json_logger_preserves_the_queued_step_and_seed(self):
        chain,p,grant,clock,sent,_ = robot()
        records = []
        chain.runtime.log = lambda e, **fields: records.append(json.dumps(dict(event=e, **fields),allow_nan=False))
        self.assertTrue(chain.try_start(p,grant,p["points"]))
        self.advance(chain,clock,sent,0.05)
        row = next(r for r in map(json.loads,records) if r["event"]=="local_chain_sent_chain_step")
        self.assertEqual(row["seed_q"],[0.0]*7)
        self.assertFalse(any("action=chain_stop" in m for m in sent))

    def test_step_starts_and_expiry_use_the_exact_sensor_clock(self):
        c, p, g, t, sent, logs = robot()
        c.try_start(p, g, p["points"])
        self.assertEqual(
            next(r for k, r in logs if k == "local_chain_opened")[
                "step_started_ros_ns"
            ],
            1_000_000_000,
        )
        self.advance(c, t, sent, 0.05)
        native(c, "ready")
        ready = next(r for k, r in logs if k == "local_chain_native_ready")
        self.assertEqual(
            (ready["active_step"], ready["step_started_ros_ns"]), (2, 1_100_000_000)
        )
        t[0] = 1.2
        c.node._trace_published_target = dict(
            observation_token="changed", region_token="other"
        )
        c.publication(dict(id=2, points=[POINT]), c.node._trace_published_target)
        c.poll()
        t[0] = 1.25
        native(c, "stopped", reason="token_invalid")
        final = next(r for k, r in logs if k == "local_chain_finished")
        self.assertEqual(final["token_invalidated_ros_ns"], 1_200_000_000)
        self.assertEqual(final["activity_ended_ros_ns"], 1_200_000_000)

    def test_rejection_or_token_loss_produces_no_successor(self):
        c, p, g, _, sent, _ = robot()
        c.try_start(p, g, p["points"])
        native(c, "rejected", reason="final_vbc")
        self.assertIsNone(c.active)
        self.assertFalse(c.poll())
        self.assertEqual(sent, [])
        c, p, g, _, sent, _ = robot()
        c.try_start(p, g, p["points"])
        c.node._trace_published_target = dict(observation_token="other")
        self.assertTrue(c.poll())
        self.assertEqual(wire_values(sent[-1])["reason"], "token_invalid")
        self.assertFalse(any(x.startswith("action=chain_step") for x in sent))


class PhysicalReturns(unittest.TestCase):
    def packet(
        self,
        stamp,
        typespec=(
            ("sensor_id", 5),
            ("y", 7),
            ("x", 7),
            ("hit", 2),
            ("z", 7),
            ("origin_x", 7),
            ("origin_y", 7),
            ("origin_z", 7),
            ("source_stamp_nsec", 6),
            ("source_stamp_sec", 6),
        ),
    ):
        d = np.dtype(
            [(k, {2: "u1", 5: "<i4", 6: "<u4", 7: "<f4"}[t]) for k, t in typespec]
        )
        a = np.zeros(4, dtype=d)
        for i, (head, hit, p) in enumerate(
            [(2, 1, POINT), (1, 1, POINT + [0.15, 0, 0]), (1, 0, POINT), (2, 2, POINT)]
        ):
            a["sensor_id"][i] = head
            a["hit"][i] = hit
            for j, k in enumerate("xyz"):
                a[k][i] = p[j]
                a["origin_" + k][i] = (POINT + [-0.2, 0, 0])[j]
        a["source_stamp_sec"] = 1
        a["source_stamp_nsec"] = 5
        return SimpleNamespace(
            header=SimpleNamespace(
                frame_id="base_link", stamp=SimpleNamespace(to_nsec=lambda: stamp)
            ),
            data=a.tobytes(),
            width=4,
            height=1,
            point_step=d.itemsize,
            row_step=4 * d.itemsize,
            is_bigendian=False,
            fields=[
                SimpleNamespace(name=k, datatype=t, count=1, offset=d.fields[k][1])
                for k, t in typespec
            ],
        )

    def test_original_head_hit_traversal_and_invalid_returns(self):
        m = self.packet(1000000009)
        s = ray_counts(raw_cloud(m), 1, CELL)
        self.assertEqual(
            (
                s["source_hits"],
                s["selected_hits"],
                s["free_traversals"],
                s["selected_free_traversals"],
            ),
            (1, 0, 1, 1),
        )
        self.assertEqual(s["source_rays"], 3)

    def test_hash_and_head_source_time_required_for_real_echo(self):
        c, p, g, t, sent, logs = robot()
        c.try_start(p, g, p["points"])
        t[0] = 1.001
        bag = self.packet(1000000009)
        s0 = hashlib.sha256(bag.data).hexdigest()

        def meta(h, seconds="1"):
            return SimpleNamespace(
                data=json.dumps(
                    dict(
                        fused_stamp_sec=1,
                        fused_stamp_nsec=9,
                        ray_data_sha256=h,
                        sources=[
                            dict(
                                sensor_id=i,
                                source_stamp_sec=seconds,
                                source_stamp_nsec=5,
                                tf_request_stamp_sec=seconds,
                                tf_request_stamp_nsec=5,
                            )
                            for i in [1, 2]
                        ],
                    )
                )
            )

        c.raw.cloud(bag)
        c.raw.provenance(meta("bad"))
        self.assertFalse(sent)
        c.raw.provenance(meta(s0))
        self.assertEqual(wire_values(sent[-1])["action"], "chain_echo")
        self.assertEqual(wire_values(sent[-1])["hit_sensor_id"], "2")
        hit = next(r for e, r in logs if e == "local_chain_raw_endpoint_hit")
        self.assertEqual(hit["raw_witness"]["raw_row"], 0)
        self.assertEqual(cell_key(hit["raw_witness"]["endpoint"]), CELL)


if __name__ == "__main__":
    unittest.main()
