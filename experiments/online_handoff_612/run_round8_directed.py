"""Run one bounded H5 physical observation on the frozen case014 graph and inspect its full contact journal."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from run_baseline import run
from score_world_contacts import contacts_reader, score
from slow_motion_attribution import STUDY


def attempt(root, tag, target):
    prior = root / STUDY / "612_round7"
    dest = root / STUDY / "612_round8"
    spec = (
        prior / "g4/exploration/height_clutter_6171403"
        if target == 16937
        else dest / "h5/target20623"
    ) / "q1_star.json"
    env = prior / "g1/brake_start_envelope.json"
    tmp = root / ".runtime_tmp"
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        CARE_CALIBRATION_CONTROLLER="true",
        CARE_CALIBRATION_CONTROLLER_RECORD=str(env),
        CARE_ORACLE_READY_START="true",
        CARE_ORACLE_STEP_FILE=str(spec),
        CARE_ORACLE_STEP_SHA256=hashlib.sha256(spec.read_bytes()).hexdigest(),
        CARE_REPLAN_LADDER="true",
        CARE_LIVENESS_WATCHDOG="true",
        CARE_SPEED_CAP_FROM_ENVELOPE="true",
        CARE_CERTIFIED_PATH_EXEC="true",
        CARE_FULL_WORLD_CONTACTS="true",
        CARE_WORLD_CONTACT_ROOT=str(dest / "contacts"),
        CARE_WORLD_CONTACT_PLUGIN=str(tmp / "libc618_contact_journal.so"),
    )
    receipt = run(
        root,
        tag,
        "clutter",
        "oracle_step",
        tmp / "c618_h3_final_planner/local_sparse_scp_planner_node",
        tmp / "c618_h5_snapshot",
        tmp / "c618_h6_safety_native",
        root / STUDY / "612_round5/e1/tracking_envelope.json",
        unified_envelope=env,
    )
    msg, sha = contacts_reader(dest / "contacts")
    record = score(root, dest / "contacts", tag, msg, sha)
    (dest / "contacts" / tag / "window.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(
        "CONTACT",
        tag,
        record["observed_ticks"],
        record["expected_ticks"],
        record["whole_window_source_verified"],
        flush=True,
    )
    if not record["whole_window_source_verified"]:
        raise ValueError("incomplete_full_physics_record")
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--target", type=int, choices=(16937, 20623), required=True)
    a = cli.parse_args()
    print(attempt(a.workspace.resolve(), a.tag, a.target), flush=True)
