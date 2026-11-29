"""Join each frozen service response to independent native final-gate receipts by curve."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from calibrate_tracking_envelope import save_json
from slow_motion_attribution import read


def score(store, library, revision):
    checkout = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(checkout / "src/egocentric_arm_planner/scripts"))
    from certified_path_runtime import message
    from certified_path_contract import trajectory_digest

    base = store / "final"
    service = read(base / "certificate_results.json")
    if hashlib.sha256(library.read_bytes()).hexdigest() != service["native_sha256"]:
        raise ValueError("Native preview library changed since service replay")
    groups = {}
    for path in sorted((base / "profiles").glob("*.json")):
        rec = read(path)
        parts = rec["segments"]
        if any(part["index"] != i for i, part in enumerate(parts)):
            raise ValueError("Discontinuous certificate numbering")
        groups[rec["path_id"]] = dict(
            map=rec["map_sha256"],
            table=rec["envelope_sha256"],
            path=path,
            knots=[
                trajectory_digest(message(p["points"], rec["map_ns"])) for p in parts
            ],
        )
    native = {}
    for path in sorted((base / "native_signing").glob("*/signing.jsonl")):
        for line in path.open():
            row = json.loads(line)
            key = row["tag"], row["target"], row["repetition"], row["segment"]
            if key in native:
                raise ValueError("Duplicated final gate receipt")
            native[key] = row
    paired = []
    keys = set()
    for call in service["calls"]:
        tag, goal, rep = call["tag"], call["target"], call["repetition"]
        key = tag, goal, rep
        if key in keys:
            raise ValueError("Duplicated service response")
        keys.add(key)
        record = groups.get(call["path_id"])
        absent = 0
        bad = 0
        if record:
            for i, curve in enumerate(record["knots"]):
                row = native.get((*key, i))
                if row is None:
                    absent += 1
                elif (
                    row["map_sha256"] != record["map"]
                    or row["path_id"] != call["path_id"]
                    or row["curve_sha256"] != curve
                    or not row["approved"]
                    or row["native_vbc"]["unified_envelope_sha256"] != record["table"]
                ):
                    bad += 1
        paired.append(
            dict(
                tag=tag,
                target=goal,
                repeat=rep,
                path_id=call["path_id"],
                service_accepted=call["certified"],
                server_s=call["server_s"],
                wire_s=call["wire_s"],
                prefix_duration_s=call.get("prefix_duration_s"),
                segments=len(record["knots"]) if record else 0,
                absent_signed=absent,
                refused_or_mismatched=bad,
                agreement=bool(record and call["certified"] and absent == bad == 0),
            )
        )
    expected = {
        (tag, goal, r)
        for tag in (f"c617g5finalclutter{i}" for i in (1, 2, 3))
        for goal in (20623, 16937)
        for r in range(1, 7)
    }
    if keys != expected:
        raise ValueError(
            "The 36 registered source/target/repeat calls were not all evaluated"
        )
    table = store / "service_vs_signing.csv"
    with table.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=paired[0].keys())
        w.writeheader()
        w.writerows(paired)
    times = [row["wire_s"] for row in paired]
    target_timing = {
        str(goal): np.percentile(
            [p["wire_s"] for p in paired if p["target"] == goal], [50, 90, 100]
        ).tolist()
        for goal in (20623, 16937)
    }
    gate = dict(
        C1=all(row["agreement"] for row in paired),
        C2=all(row["service_accepted"] for row in paired)
        and np.percentile(times, 90) <= 1.0
        and all(t[1] <= 1.0 for t in target_timing.values()),
        source_revision=revision,
        profiles_dir=str(base / "profiles"),
        envelope_sha256=service["model_sha256"],
        reference_library_sha256=service["native_sha256"],
        checkpoint_sha256=service["checkpoint_sha256"],
        per_target_wire_p50_p90_max_s=target_timing,
        n_calls=len(paired),
        agree=sum(p["agreement"] for p in paired),
        native_signed=len(native),
        native_passed=sum(p["approved"] for p in native.values()),
        missing_segments=sum(p["absent_signed"] for p in paired),
        wire_p50_p90_s=np.percentile(times, [50, 90]).tolist(),
        service_p50_p90_s=np.percentile(
            [row["server_s"] for row in paired], [50, 90]
        ).tolist(),
        scope="Read-only historical snapshots. Native final GCDF, exact VBC, measured-wrist sweep and unified audit; later handoffs use the planned state. No actuator was connected.",
    )
    save_json(store / "gate.json", gate)
    return gate


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--i2", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--source-revision", required=True)
    a = p.parse_args()
    print(
        json.dumps(
            score(a.i2.resolve(), a.library.resolve(), a.source_revision), indent=2
        )
    )
