"""Exercise the candidate reviewer with the exact private ROS and Python module search path."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


def check(runtime, scripts=None):
    scripts = scripts or runtime / "src/egocentric_arm_planner/scripts"
    sys.path.insert(0, str(scripts.resolve()))
    result = {}
    for name in ("optimized_trajectory_continuity_node", "c4_4_verified_regime_manager_node"):
        module = importlib.import_module(name)
        actual = Path(module.__file__).resolve()
        if actual != (scripts / (name + ".py")).resolve():
            raise ValueError("Reviewer resolved to a different source: " + str(actual))
        result[name] = hashlib.sha256(actual.read_bytes()).hexdigest()
    for name in ("handoff_schedule", "candidate_admission", "task_deadlines"):
        if name in sys.modules:
            actual = Path(sys.modules[name].__file__).resolve()
            if actual != (scripts / (name + ".py")).resolve():
                raise ValueError("Imported private helper resolved outside the selected version")
            result[name] = hashlib.sha256(actual.read_bytes()).hexdigest()
    if os.getenv("CARE_KNOWN_GROUND_ENABLED") == "true":
        from known_ground import KnownGround
        from round11_known_ground import ground_mode

        physical = runtime / "src/arm_description/urdf/Arm.urdf"
        ground = Path(os.environ["CARE_KNOWN_GROUND_FILE"])
        witness = ground_mode(os.environ)
        import numpy as np
        q = np.zeros(7)
        py = KnownGround(str(physical), str(ground), backend="python")
        native = KnownGround(str(physical), str(ground), backend="native")
        a, b = py.clearance(q), native.clearance(q)
        if abs(a[0] - b[0]) > 1e-9 or native._native.calls < 1 or not witness["enabled"]:
            raise ValueError("Ground consumers do not agree on the registered physical arm")
        result["ground"] = dict(geometry_sha256=hashlib.sha256(ground.read_bytes()).hexdigest(),
                                physical_urdf_sha256=hashlib.sha256(physical.read_bytes()).hexdigest(),
                                python_clearance_m=float(a[0]), native_clearance_m=float(b[0]),
                                native_calls=native._native.calls, moving_and_fixed_bodies=len(py.bodies))
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)))
