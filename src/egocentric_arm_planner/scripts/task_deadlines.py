"""Clock selection for task leases. Profiling and CPU budgets keep their wall clock."""
import os
import time


def simulation_deadlines():
    return os.environ.get("CARE_SIM_CLOCK_DEADLINES") == "true"


def task_now(ros_now=None):
    if not simulation_deadlines():
        return time.monotonic()
    if ros_now is None:
        import rospy
        return rospy.Time.now().to_sec()
    return ros_now()


def grant_remaining(grant, ros_now):
    """Use the issuer's absolute expiry, including time spent in transport."""
    if simulation_deadlines():
        if grant.get("lease_timing") != "sim_v1":
            raise ValueError("replacement grant clock mismatch")
        return int(grant["deadline_ns"]) * 1e-9 - ros_now()
    if grant.get("lease_timing") != "wall_v2":
        raise ValueError("replacement grant clock mismatch")
    return int(grant["deadline_wall_ns"]) * 1e-9 - time.time()
