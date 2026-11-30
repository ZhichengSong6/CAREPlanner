"""Run the nine explicitly approved frozen phase-E diagnostic windows."""

import argparse
import fcntl
import json
import os
from pathlib import Path

from run_round11_b import run
from run_round8_regression import STUDY, digest, immutable, load, save
from score_round11_b import score


def series(workspace, wait_for_series=False):
    # The frozen shell uses arithmetic under nounset and expects Conda's
    # normal inactive marker, even from a system Python launcher.
    os.environ.setdefault("CONDA_SHLVL", "0")
    previous = workspace / STUDY / "612_round11"
    current = workspace / STUDY / "612_round12/d"
    current.mkdir(parents=True, exist_ok=True)
    old_pr = previous / "b/preregistration.json"
    rows = [r for r in load(old_pr)["rows"] if
            (r["group"], r["case"]) in (("B0","014"),("B1","014"),("B0","010"))]
    if len(rows) != 9:
        raise ValueError("Unexpected frozen phase-E population")
    immutable(current/"preregistration.json",
              dict(rows=rows,historical_preregistration_sha256=digest(old_pr),
                   source_mode="released_1227",role="round12 frozen historical diagnosis"))
    scope = previous / "b/phase_e_scope_decision.json"
    if scope.is_file():
        if load(scope)["approved_mode"] != "released_1227":
            raise ValueError("Existing historical registry refers to a different map source")
    else:
        immutable(scope, dict(approved_mode="released_1227",
                  source="Round 12 section D explicitly selects frozen phase-E defaults",
                  scope="Round 12 historical diagnostic windows"))
    completed = []
    with (previous/"gazebo_series.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX if wait_for_series else fcntl.LOCK_EX|fcntl.LOCK_NB)
        for row in sorted(rows,key=lambda r:(r["repeat"],r["case"]!="014",r["group"])):
            for attempt in range(3):
                save(current/"progress.json",dict(completed=completed,active=row,attempt=attempt+1))
                result=run(workspace,("b",row["group"],row["case"],row["scene"],row["repeat"]))
                print(json.dumps({k:result.get(k) for k in ("tag","valid","rtf","reason")}),flush=True)
                if result["valid"]:
                    if result["recorded_source_mode"]!="released_1227" or result["native_locked_prior_cells"]!=[1227]:
                        raise ValueError("Unexpected effective historical prior")
                    completed.append(result)
                    break
                if result["reason"] not in ("low_rtf","not_armed","startup_without_task_receipt","incomplete_physics_contact_capture"):
                    raise ValueError("Historical run failed under different inputs: "+str(result["reason"]))
            else:
                raise ValueError("Historical launch attempts exhausted for "+str(row))
        save(current/"progress.json",dict(completed=completed,active=None))
    for item in completed:
        score(workspace,previous/"b",item)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace",type=Path)
    cli.add_argument("--wait-for-series",action="store_true")
    args=cli.parse_args()
    series(args.workspace,args.wait_for_series)
