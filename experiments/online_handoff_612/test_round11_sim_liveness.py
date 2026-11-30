from pathlib import Path
import tempfile
import unittest

from audit_final_failure_recovery import silent_coverage
from historical_liveness import recorded_state_runs
from round11_sim_liveness import SimulationInterval, disposition_stamps, named_transitions, readiness_intervals


class SimulationLiveness(unittest.TestCase):
    def test_readiness_clock_uses_actuator_ack_and_name_lifetime(self):
        sim = SimulationInterval(10_000_000_000, 14_000_000_000)
        samples = [(10 + i * .05, True) for i in range(81)]
        out = [(0, 4)]
        # A verified signature might still be travelling in the second half-second.
        result = readiness_intervals(sim, samples, samples, out, out,
                                     [(1.5, True), (3.0, False)], [(0.25, 0.80)])
        self.assertEqual(result["confirmed_spans_sim_s"], [[3.0, 4.0]])
        self.assertEqual(result["possible_spans_sim_s"], [[0.0, 1.5], [3.0, 4.0]])

    def test_names_on_the_same_tick_preserve_both_possible_orders(self):
        sim = SimulationInterval(0, 3_000_000_000)
        samples = [(i * .05, True) for i in range(61)]
        result = readiness_intervals(sim, samples, samples, [(0.,3.)], [(0.,3.)],
                                     [(0.3, False), (0.3, True)], [])
        self.assertEqual(result["confirmed_episodes"], 0)
        self.assertEqual(result["possible_intervals"], 1)

    def test_ledger_keeps_prearm_names_and_their_native_ros_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "outputs/cdf_model_ab/test_ros_logs/latest"
            d.mkdir(parents=True)
            (d / "rosout.log").write_text(
                "3.510 WARN [topics: /rosout] [REPLAN_LADDER] state=replan_exhausted wall_ns=73021\n"
                "4.634 INFO [topics: /rosout] [TASK_DISPOSITION] state=task_planning stage=intent wall_ns=83110\n"
            )
            self.assertEqual(named_transitions(root, "test"), ([(3510000000, True),(4634000000, False)],True))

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
