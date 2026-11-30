"""Run the already registered B or C5 experiments serially, retaining each failed preflight."""

import argparse
import fcntl
import json
from pathlib import Path
import sys

from run_round11_b import run
from run_round8_regression import STUDY, load, save


def selected_rows(rows, cohort):
    if cohort == "modern":
        groups = ("B2", "B3", "B4", "B5", "B6")
    elif cohort == "modern-ground-off":
        groups = ("B2", "B4", "B5")
    elif cohort == "modern-ground-on":
        groups = ("B3", "B6")
    elif cohort == "released":
        groups = ("B0", "B0s", "B1")
    elif cohort == "c5r":
        groups = ("C5r",)
    else:
        groups = ("C5",)
    selected = [r for r in rows if r["group"] in groups]
    return sorted(selected, key=lambda r: (
        r["kind"] == "development", r["repeat"], groups.index(r["group"]), r["case"], r["scene"],
    ))


def run_cohort(root, cohort, wait_for_series=False):
    stage = cohort if cohort in ("c5", "c5r") else "b"
    folder = root / STUDY / "612_round11" / stage
    specs = selected_rows(load(folder / "preregistration.json")["rows"], cohort)
    if not specs:
        raise ValueError("No registered trials for cohort " + cohort)
    status = folder / (cohort + "_series.json")
    with (folder.parent / "gazebo_series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if wait_for_series else fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = []
        for row in specs:
            save(status, dict(cohort=cohort, completed=done, current=row, total=len(specs)))
            result = run(root, (stage, row["group"], row["case"], row["scene"], row["repeat"]))
            print(json.dumps({k:result.get(k) for k in ("tag", "valid", "armed", "rtf", "reason")}), flush=True)
            if not result["valid"]:
                save(status, dict(cohort=cohort, completed=done, current=row, total=len(specs), failed=result))
                return 2
            done.append(result["tag"])
        save(status, dict(cohort=cohort, completed=done, current=None, total=len(specs)))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--wait-for-series", action="store_true")
    p.add_argument("cohort", choices=("modern", "modern-ground-off", "modern-ground-on", "released", "c5"))
    args = p.parse_args()
    sys.exit(run_cohort(args.workspace.resolve(), args.cohort, args.wait_for_series))
