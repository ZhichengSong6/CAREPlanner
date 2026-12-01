"""Bounded transport-order barrier; never accept evidence ahead of the ROS clock."""
import time


def ordered_clock(source_ns,read_ros,read_wall=time.monotonic,sleep=time.sleep,budget_s=.020):
    before=read_ros();now=before;begin=read_wall()
    while now<source_ns and read_wall()-begin<budget_s:
        sleep(.0002)
        following=read_ros()
        if following<now:return following,'clock_rewind'
        now=following
    return now,'ready' if now>=source_ns else 'clock_pending'
