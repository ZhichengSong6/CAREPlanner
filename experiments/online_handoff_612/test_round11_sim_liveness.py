from pathlib import Path
import tempfile
import unittest

from audit_final_failure_recovery import silent_coverage
from historical_liveness import recorded_state_runs
from round11_sim_liveness import SimulationInterval, disposition_stamps


class SimulationLiveness(unittest.TestCase):
    def test_robot_seconds_do_not_scale_with_host_rate(self):
        clock = SimulationInterval(10_000_000_000, 15_000_000_000)
        for wall_rate in (0.5, 1.0):
            times = [
                10 + round(wall_rate * (t / wall_rate), 8)
                for t in (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5)
            ]
            confirmed, possible = recorded_state_runs(
                clock, times, [True] * len(times), 0.5, ros_freshness=True
            )
            low, high = silent_coverage(clock, [1.0], [[4.0, 5.0]], confirmed, possible)
            self.assertEqual(low, [(3.0, 4.0)])
            self.assertEqual(high, low)

    def test_legacy_intent_uses_its_own_ros_log_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "outputs/cdf_model_ab/test_ros_logs/node"
            d.mkdir(parents=True)
            (d / "rosout.log.1").write_text(
                "12.345000000 WARN /planner [file] [topics: /rosout] [TASK_DISPOSITION] state=blocked stage=intent wall_ns=27021 mode_epoch=2\n"
            )
            self.assertEqual(
                disposition_stamps(
                    root,
                    "test",
                    [dict(wall_ns="27021"), dict(wall_ns="10001", ros_ns="5000")],
                ),
                {"27021": 12345000000, "10001": 5000},
            )


if __name__ == "__main__":
    unittest.main()
