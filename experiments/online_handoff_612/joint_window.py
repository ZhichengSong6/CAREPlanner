"""Select the inclusive task interval on the integer ROS clock."""


def select_joint_window(states, start_ns, end_ns):
    # Convert to seconds only after the exact comparison used by the native recorder.
    selected = [(stamp / 1e9, q) for stamp, q in states if start_ns <= stamp <= end_ns]
    initial = next(q for stamp, q in reversed(states) if stamp <= start_ns)
    return selected, initial
