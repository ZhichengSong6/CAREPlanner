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


class Timing(unittest.TestCase):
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
