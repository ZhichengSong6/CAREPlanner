"""Exercise the candidate reviewer with the exact private ROS and Python module search path."""

import hashlib
import importlib
import json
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
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)))
