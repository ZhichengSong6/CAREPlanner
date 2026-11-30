import unittest

from round11_dual_clock import ClockPairs
from round11_recovery_clock import project


class RealClockRecovery(unittest.TestCase):
    def test_a_slow_clock_uses_the_robot_second_after_the_owned_refusal(self):
        clock = ClockPairs(
            [
                dict(clock_ns=t * 500000000, monotonic_ns=t * 1000000000)
                for t in range(20)
            ]
        )
        event = dict(
            raw=200,
            audit=203,
            scope="final_verification",
            block="vbc",
            at_wall_s=[2.0, 2.0],
            applied=dict(t_ns=1850000000),
            held_name=None,
            status="late",
        )
        result = project(clock, 0, 0, {"rows": [event]})
        self.assertEqual(result["confirmed"], 1)
        self.assertEqual(result["rows"][0]["applied_delay_sim_s"], [0.85, 0.85])
        self.assertEqual(result["rows"][0]["original_status"], "late")

    def test_unrelated_or_unmeasured_motion_does_not_qualify(self):
        clock = ClockPairs(
            [
                dict(clock_ns=t * 1000000000, monotonic_ns=t * 1000000000)
                for t in range(20)
            ]
        )
        event = dict(
            raw=200,
            audit=203,
            scope="solver",
            block="duplicate",
            at_wall_s=[2.0, 2.0],
            applied=None,
            held_name=None,
            status="no_owned_response",
        )
        missed = project(clock, 0, 0, {"rows": [event]})
        self.assertEqual(missed["confirmed"], 0)
        self.assertEqual(missed["unknown"], 0)
        event.update(
            held_name=dict(
                state="replan_lower_speed", delay_lower_s=0.0, delay_upper_s=0.0
            )
        )
        self.assertEqual(project(clock, 0, 0, {"rows": [event]})["confirmed"], 1)


if __name__ == "__main__":
    unittest.main()
