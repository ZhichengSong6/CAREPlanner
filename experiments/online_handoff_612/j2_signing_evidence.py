"""Match time-optimized observation segments against the original, independently issued final receipts."""

import argparse
import csv
import json
from pathlib import Path

from calibrate_tracking_envelope import save_json, sha
from certified_path_contract import trajectory_digest
from certified_path_runtime import message
from oracle_exploration import STUDY, read


def run(root):
    base = root / STUDY
    out = base / "612_round10/j2/observations"
    original = base / "612_round9/i2/final"
    records = []
    for path in sorted((out / "profiles").glob("*.json")):
        old = original / "profiles" / path.name
        if sha(path) != sha(old):
            raise ValueError(
                "Changed optimized curve requires fresh independent signing: "
                + path.name
            )
        tag, target = path.stem.split("_")
        profile = read(path)
        native = original / "native_signing" / tag / "signing.jsonl"
        receipts = [json.loads(l) for l in native.read_text().splitlines()]
        curves = {
            p["index"]: trajectory_digest(message(p["points"], profile["map_ns"]))
            for p in profile["segments"]
        }
        counted = set()
        for row in receipts:
            if str(row["target"]) != target:
                continue
            key = (row["repetition"], row["segment"])
            if key in counted:
                raise ValueError("Duplicate independent signing receipt")
            counted.add(key)
            matched = (
                row["path_id"] == profile["path_id"]
                and row["map_sha256"] == profile["map_sha256"]
                and row["curve_sha256"] == curves[row["segment"]]
                and row["native_vbc"]["unified_envelope_sha256"]
                == profile["envelope_sha256"]
            )
            passed = (
                row["approved"]
                and row["final_gcdf"]
                and row["wrist_clear"]
                and row["native_vbc"]["unified_check"] == "pass"
                and not row["native_vbc"]["violation"]
            )
            records.append(
                dict(
                    tag=tag,
                    target=target,
                    repeat=key[0],
                    segment=key[1],
                    path_id=profile["path_id"],
                    curve_sha256=row["curve_sha256"],
                    identity=matched,
                    agree=bool(passed and matched),
                )
            )
        if counted != {(rep, i) for rep in range(1, 7) for i in curves}:
            raise ValueError("Missing segments or repetitions in the original receipts")
    if len(records) != 1314:
        raise ValueError("Incomplete two-target six-profile replay")
    with (out / "signing_pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    save_json(
        out / "signing_evidence.json",
        dict(
            segments=len(records),
            agree=sum(r["agree"] for r in records),
            source="R10 curves identically regenerated; R9 independent signed transactions on the same frozen maps",
            windows=3,
            unique_target_geometries=2,
            registered_profiles=6,
            repetitions_per_profile=6,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    run(p.parse_args().workspace.resolve())
