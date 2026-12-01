"""Convert event times using only this window's true /clock-and-monotonic pairs."""

import bisect
import csv
from pathlib import Path


def registered_cutoff(clock, duration_s=60.):
    """Bounds at arm+60 actual simulated seconds using the contemporaneous physical clock samples."""
    lo = int(clock["arm_clock_ns"])
    end = lo + round(duration_s*1e9)
    if clock.get("clock_domain") != "sim" or round(clock["target_sim_duration_s"] * 1.e9) != end-lo:
        raise ValueError("Different declared clock or simulation horizon")
    if clock.get("cutoff_ros_ns") != end or not clock.get("cutoff_bracket"):
        return None
    left, right = clock["cutoff_bracket"]
    origin = int(clock["arm_monotonic_ns"])
    if not left[0] <= end <= right[0] or right[1] < left[1] or left[1] <= origin:
        raise ValueError("Invalid native clock boundary measurements")
    low_s, high_s = (left[1] - origin)*1.e-9, (right[1] - origin)*1.e-9
    return dict(exact_elapsed_sim_s=duration_s, wall_s_interval=[low_s, high_s],
                rtf_interval=[duration_s/high_s,duration_s/low_s], source="arm and bracketing native /clock receipts")


class ClockPairs:
    def __init__(self, samples):
        points = sorted((int(r["clock_ns"]), int(r["monotonic_ns"])) for r in samples)
        if len(points) < 2:
            raise ValueError("Wall/ROS anchors missing")
        self.ros = []
        self.wall = []
        for r, w in points:
            if self.ros and r == self.ros[-1]:
                continue
            if self.wall and w <= self.wall[-1]:
                raise ValueError("Ambiguous or nonmonotonic clock measurement")
            self.ros.append(r)
            self.wall.append(w)

    @classmethod
    def load(cls, file):
        with Path(file).open() as f:
            return cls(csv.DictReader(f))

    def wall_ns(self, t):
        i = bisect.bisect_left(self.ros, t)
        if i < len(self.ros) and self.ros[i] == t:
            return self.wall[i], 0
        if i == 0 or i == len(self.ros):
            raise ValueError("Task boundary is outside the actual /clock evidence")
        d = self.ros[i] - self.ros[i - 1]
        w = (
            self.wall[i - 1]
            + (t - self.ros[i - 1]) * (self.wall[i] - self.wall[i - 1]) / d
        )
        return round(w), d

    def sim_bounds_ns(self, monotonic):
        """Bound a host event with the neighboring actual /clock receipts."""
        i = bisect.bisect_left(self.wall, monotonic)
        if i < len(self.wall) and self.wall[i] == monotonic:
            return self.ros[i], self.ros[i]
        if i == 0 or i == len(self.wall):
            raise ValueError("Host event is outside the recorded clock")
        return self.ros[i - 1], self.ros[i]

    def interval(self, a, b):
        start, ga = self.wall_ns(a)
        end, gb = self.wall_ns(b)
        return dict(
            ros_s=(b - a) * 1e-9,
            wall_s=(end - start) * 1e-9,
            paired_rtf=(b - a) / (end - start),
            start_bracket_ros_ns=ga,
            end_bracket_ros_ns=gb,
        )
