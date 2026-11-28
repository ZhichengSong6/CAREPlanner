#!/usr/bin/env python3
import copy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments/online_handoff_612"))
import audit_chain_window as a
import test_phase_e_local_observation_chain as example
from replay_chain_offer import prefix_text

CELL = example.CELL
TOKEN = "care_obs_v1_3_abc"
KEY = (1, 3, 10, TOKEN, 3, CELL)


def collect(expire=False, matching=True):
    epoch = 10**9
    packet = example.PhysicalReturns().packet(epoch + 9)
    bag = NS(
        read_messages=lambda topics: [(a.RAW, packet, NS(to_nsec=lambda: epoch + 12))]
        * 2
    )
    source = dict(
        base_frame="base_link",
        sources=[
            dict(
                sensor_id=h,
                source_stamp_sec=1,
                source_stamp_nsec=5,
                tf_request_stamp_sec=1,
                tf_request_stamp_nsec=5,
                ray_count=2,
                source_frame=a.DEFAULT_SENSOR_FRAMES[h],
            )
            for h in (1, 2)
        ],
    )
    proof = {
        (epoch + 9, a.sha(packet.data) if matching else "wrong"): (epoch + 10, source)
    }
    live = dict(
        stage="scheduled",
        ros_s=1.0,
        monotonic_s=1.0,
        fields=dict(observation_token=TOKEN, obligation_id=3, points=[example.POINT]),
    )
    end = dict(
        stage="unscheduled",
        ros_s=(epoch + 8) * 1e-9,
        monotonic_s=1.1,
        fields=dict(observation_token=TOKEN),
    )
    table = a.Schedules([live, end] if expire else [live])
    chain = {
        KEY: dict(
            identity_in_native_grant_and_published_target=True, endpoint_witnesses=[]
        )
    }
    st = dict(
        step=1,
        start_ros_ns=epoch,
        end_ros_ns=epoch + 20,
        selected_head=1,
        counts_all_selected=dict.fromkeys(a.RAY_COUNTS, 0),
        per_head={},
        verified_source_frames=0,
        endpoint_witnesses=[],
    )
    raw = a.collect_rays(
        bag, proof, table, chain, [(KEY, st)], CELL, (epoch, epoch + 50)
    )
    return raw, st


class ChainWindowAudit(unittest.TestCase):
    def test_prefix_receipt_recreates_native_bytes(self):
        prefix = {"field.session": "f" * 32, "field.revision": "1", "field.prefix_s": "0.25",
                  "field.brake_dt_s": "0.05", "field.brake_steps": "20"}
        prefix.update({"field.acceleration" + str(i): "0.5" for i in range(7)})
        self.assertEqual(prefix_text(prefix), '{"schema":1,"session":"' + "f" * 32 +
                         '","revision":1,"prefix_s":0.25,"brake_dt_s":0.050000000000000003,'
                         '"brake_steps":20,"acceleration":[0.5,0.5,0.5,0.5,0.5,0.5,0.5]}')

    def test_off_head_echo_free_crossing_and_repeated_fusion(self):
        r, s = collect()
        self.assertEqual(s["counts_all_selected"]["source_hits"], 1)
        self.assertEqual(s["counts_all_selected"]["selected_hits"], 0)
        self.assertEqual(s["counts_all_selected"]["selected_free_traversals"], 1)
        self.assertEqual(len(r["endpoint_packets_in_live_target_tokens"]), 1)
        self.assertEqual(s["verified_fused_packets"], 1)

    def test_retired_token_and_bad_hash_do_not_get_credit(self):
        for expire, matching in [(True, True), (False, False)]:
            r, s = collect(expire, matching)
            self.assertEqual(r["endpoint_packets_in_live_target_tokens"], [])
            self.assertEqual(s["counts_all_selected"]["source_hits"], 0)

    def test_one_native_raw_and_safe_receipt_need_matching_bag_and_token(self):
        v = dict(
            raw_candidate_stamp_ns="10",
            audited_trajectory_stamp_ns="12",
            execution_stamp_ns="14",
            result="safe",
            committed="1",
        )
        event = dict(
            state="committed",
            raw_candidate_stamp_ns="10",
            audited_trajectory_stamp_ns="12",
            execution_stamp_ns="14",
            plan_seq="1",
        )
        n = dict(
            events={(KEY, 1): [(14, event)]},
            raw={10},
            raw_tokens={10: {TOKEN}},
            verification={10: [(14, v)]},
            admission={},
            audit_exec={(12, 14)},
            tracker={},
        )
        w = dict(signed={14: dict(receipt_ns=15)}, audit={12: dict(receipt_ns=13)})

        def signed(native):
            return a.prove_signatures(KEY, 1, native, w, 0, 20, 20)[
                "verified_safe_commits"
            ]

        self.assertEqual(len(signed(n)), 1)
        for updates in (
            {"raw_tokens": {10: {"other"}}},
            {"audit_exec": set()},
            {"verification": {}},
        ):
            other = copy.deepcopy(n)
            other.update(updates)
            self.assertFalse(signed(other))


if __name__ == "__main__":
    unittest.main()
