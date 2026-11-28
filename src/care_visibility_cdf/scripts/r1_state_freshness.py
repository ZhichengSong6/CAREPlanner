"""Time a measured joint message on its callback and on the R1 generation thread."""

from collections import deque


class JointArrivalClock:
    def __init__(self):
        self.samples = deque(maxlen=32)

    def observe(self, header_s, ros_s, wall_s):
        previous = self.samples[-1] if self.samples else None
        interval = wall_s - previous[2] if previous else None
        rate = (
            (ros_s - previous[1]) / interval
            if interval is not None and interval > 0
            else None
        )
        self.samples.append((header_s, ros_s, wall_s, interval, rate))

    def at_generation(self, header_s, ros_s, wall_s):
        detail = dict(
            header_ros_s=header_s,
            generation_ros_s=ros_s,
            generation_wall_s=wall_s,
            state_age_ros_s=ros_s - header_s if header_s is not None else None,
        )
        # The selected seed can be a thread-local override. Only use an arrival
        # with the very same header stamp to attribute the freshness decision.
        sample = next(
            (s for s in reversed(self.samples.copy()) if s[0] == header_s), None
        )
        if sample:
            header, arrival_ros, arrival_wall, interval, rate = sample
            elapsed = wall_s - arrival_wall
            detail.update(
                callback_ros_s=arrival_ros,
                callback_wall_s=arrival_wall,
                header_age_at_callback_s=arrival_ros - header,
                callback_interval_wall_s=interval,
                clock_rate_at_callback=rate,
                time_since_callback_wall_s=elapsed,
                clock_rate_to_generation=(ros_s - arrival_ros) / elapsed
                if elapsed > 0
                else None,
            )
        return detail
