import unittest

from c3_admission_latency import measured_intervals
from round11_dual_clock import ClockPairs


class StageLatencyTest(unittest.TestCase):
    def test_owner_matched_retry_keeps_stage_and_gpu_queue_distinct(self):
        clock = ClockPairs(
            [dict(clock_ns=10**6 * i, monotonic_ns=2 * 10**6 * i) for i in range(3, 91)]
        )

        def ev(t, stage, seq="1", digest="payload"):
            return t * 10**6, dict(
                session="s",
                sequence=seq,
                raw_candidate_stamp_ns="1",
                receiver_boot_id="b",
                payload_sha256=digest,
                admission_stage=stage,
            )

        events = [
            ev(1, "gcdf", "cross"),
            ev(4, "terminal", "cross"),
            ev(2, "gcdf", "outside_clock"),
            ev(5, "terminal", "outside_clock"),
            ev(10, "gcdf"),
            ev(11, "gcdf"),
            ev(25, "vbc"),
            ev(29, "terminal", "foreign"),
            ev(32, "gcdf"),
            ev(32, "vbc"),
            ev(39, "terminal"),
            ev(52, "gcdf", "open"),
            ev(53, "terminal", "open", digest=""),
        ]
        r = measured_intervals(events, clock, 2 * 10**6, 60 * 10**6)
        self.assertEqual(r["stats"]["gcdf"]["reviews"], 3)
        self.assertEqual(r["stats"]["gcdf"]["elapsed_sim_ms"]["p50"], 3)
        self.assertEqual(r["stats"]["gcdf"]["interpolated_wall_ms"]["n"], 2)
        self.assertAlmostEqual(r["stats"]["gcdf"]["interpolated_wall_ms"]["max"], 30)
        self.assertEqual(
            (
                r["stats"]["gcdf"]["crossing_boundaries"],
                r["stats"]["gcdf"]["open_at_evidence_end"],
            ),
            (1, 1),
        )
        self.assertEqual(r["stats"]["vbc"]["reviews"], 2)
        self.assertEqual(r["statuses_without_authenticated_identity"], {"terminal": 1})


if __name__ == "__main__":
    unittest.main()
