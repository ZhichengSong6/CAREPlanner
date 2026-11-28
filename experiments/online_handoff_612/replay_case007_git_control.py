"""Replay the original CASE007 lost-delivery test with the authentic last pre-admission Git pair."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
PATH = "src/egocentric_arm_planner/scripts"
# Both files come from the same committed tree. This tree is the direct parent of the
# first snapshot that introduces candidate_admission in this source lineage.
PRE = "b8e234e10f64f9e812cb1c60643d2e1b544a741e"
FIRST = "7aa1eaa49f146645482b87578a5d7409b3f20ac9"
FILES = {
    "optimized_trajectory_continuity_node.py": "84c2be96e06a23e9dc4a3876fe6199c3dd68b1bb",
    "probe_single_flight_gate_node.py": "d09c8a415b97f81ccf16dc9fb10cefc6fccbba82",
}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def extract(dest):
    if git("rev-parse", FIRST + "^").decode().strip() != PRE:
        raise ValueError("History ancestry mismatch")
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, oid in FILES.items():
        spec = PRE + ":" + PATH + "/" + name
        actual = git("rev-parse", spec).decode().strip()
        if actual != oid:
            raise ValueError("Unexpected committed control blob")
        data = git("show", spec)
        if (
            hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            != oid
        ):
            raise ValueError(spec)
        (dest / name).write_bytes(data)
        records[name] = dict(
            tree=PRE,
            git_blob=oid,
            sha256=hashlib.sha256(data).hexdigest(),
            source=spec,
            contains_candidate_admission=b"candidate_admission" in data,
        )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if os.getenv("CARE_CASE007_GIT_CONTROL") != "true":
        p.error(
            "Enable CARE_CASE007_GIT_CONTROL=true for historical counterfactual replay"
        )
    a.output.mkdir(parents=True, exist_ok=True)
    dest = a.output / "before_git" / PRE
    sources = extract(dest)
    os.environ["CARE_CASE007_BEFORE_SNAPSHOT"] = str(dest.resolve())
    sys.path.insert(0, str(ROOT / "scripts"))
    from test_phase_e_candidate_admission import AdmissionTests

    suite = unittest.TestSuite([AdmissionTests("test_before_after_same_lost_delivery")])
    with (a.output / "case007_git_control_test.txt").open("w") as f:
        result = unittest.TextTestRunner(stream=f, verbosity=2).run(suite)
    passed = result.wasSuccessful() and not result.skipped and result.testsRun == 1
    summary = dict(
        status="PASS" if passed else "FAIL",
        run=result.testsRun,
        skipped=result.skipped,
        errors=[str(q) for q, _ in result.errors],
        old_pair=sources,
        first_recorded_post_admission_tree=FIRST,
        current_tree=git("rev-parse", "HEAD").decode().strip(),
        current_source_sha256={
            name: hashlib.sha256((ROOT / PATH / name).read_bytes()).hexdigest()
            for name in FILES
        },
        counterfactual=getattr(AdmissionTests, "counterfactual", None),
        fixture_sha256=hashlib.sha256(
            (ROOT / "scripts/fixtures/phase_e_case007_candidate.json").read_bytes()
        ).hexdigest(),
        original_20261010_snapshot_identity="unverified; CASE007 'before' directory and an original hash attestation for these two files were not recovered",
        evidence_scope="Real historical pre-admission Git callbacks and current callbacks on the same recorded input with the same injected first lost delivery. A substitute for the unavailable exact original pair must be named, and cannot identify the physical TCP cause.",
    )
    (a.output / "case007_git_control.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(summary["status"], summary["counterfactual"], flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
