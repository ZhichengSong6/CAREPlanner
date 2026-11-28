#!/usr/bin/env python3
from io import BytesIO
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from std_msgs.msg import String

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src/care_visibility_cdf/scripts")
)
from grant_phase_timing import attach, phases

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from score_grant_contention import breakdown


class Timing(unittest.TestCase):
    def test_blocking_acquires_and_overlapping_tick_coverage_are_separate(self):
        event = dict(
            request_id=1,
            first_mono_s=2.1,
            receiver_to_first_s=0.1,
            native_to_first_s=0.12,
            lock_wait_s=0.09,
        )
        base, _ = breakdown(event)
        self.assertFalse(base["has_separate_acquire_trace"])
        self.assertNotIn("blocking_owner_acquire_ms", base)
        event["actual_lock_acquisitions"] = [
            dict(
                lock="replacement",
                start=1.995,
                end=2.040,
                acquired=True,
                holder=["handler"],
            ),
            dict(lock="seed_gate", start=2.03, end=2.05, acquired=True, holder=[]),
            dict(
                lock="replacement",
                start=2.04,
                end=2.06,
                acquired=False,
                holder=["logger"],
            ),
        ]
        record, events = breakdown(event)
        self.assertAlmostEqual(record["blocking_acquire_union_ms"], 50.0)
        self.assertAlmostEqual(record["remaining_reported_wait_ms"], 40.0)
        self.assertAlmostEqual(record["blocking_owner_acquire_ms"], 40.0)
        self.assertEqual(len(events), 3)

    def test_four_parts_and_service_time_close_on_both_paths(self):
        row = dict(
            deserialize_mono_s=1.0,
            deserialize_unix_ns=100010000000,
            callback_mono_s=1.002,
            deadline_wall_ns=110000000000,
            waits=[(1.003, 1.009), (1.005, 1.007)],
        )
        s = phases(row, 1.06)
        self.assertAlmostEqual(s["tick_phase_wall_s"], 0.0)
        self.assertAlmostEqual(s["lock_wait_s"], 0.006)
        row.update(callback_return_s=1.008, first_tick_s=1.028)
        s = phases(row, 1.06)
        self.assertAlmostEqual(s["tick_phase_wall_s"], 0.019)
        parts = [
            "ros_transport_s",
            "receiver_queue_s",
            "tick_phase_wall_s",
            "lock_wait_s",
            "handler_work_s",
        ]
        self.assertAlmostEqual(sum(s[k] for k in parts), s["native_to_first_s"])

    def test_native_ros_string_wire_compatibility(self):
        received = []
        runtime = NS(
            process=lambda: None,
            log=lambda e, **v: None,
            lock=threading.RLock(),
            seed_gate=NS(lock=threading.Lock()),
            receive=lambda value: received.append(value),
        )
        typ, callback = attach(runtime, String, None)
        raw = String(data="request_id=2 granted=1 deadline_wall_ns=115000000000")
        buffer = BytesIO()
        raw.serialize(buffer)
        sample = typ().deserialize(buffer.getvalue())
        callback(sample)
        self.assertEqual(received, [raw.data])
        self.assertEqual(typ._md5sum, String._md5sum)
        self.assertGreater(sample._grant_wire_mono, 0.0)


if __name__ == "__main__":
    unittest.main()
