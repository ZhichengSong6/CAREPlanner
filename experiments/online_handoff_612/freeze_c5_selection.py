"""Freeze the registered C5 switches against the three actual B5 empty controls."""

import json
import os
from pathlib import Path
import tempfile

from c_intervention_provenance import file_hash


SOURCE = Path(__file__).resolve().parents[2]


def selection(originals, gate):
    choice = gate.get("margin_is_principal")
    if not isinstance(choice, bool):
        return None
    rows = [
        r
        for r in originals
        if r["spec"]["group"] == "B5" and r["spec"]["kind"] == "main"
    ]
    if not (
        gate["comparable"]
        and gate["scored_windows"] == 3
        and len(rows) == 3
        and all(
            r.get("accepted")
            and r["spec"]["scene"] == "baseline"
            and r["spec"]["case"] == "014"
            for r in rows
        )
        and {r["spec"]["repeat"] for r in rows} == {1, 2, 3}
    ):
        raise ValueError(
            "C5 selection requires the three registered B5 case014 empty controls"
        )
    return sorted(rows, key=lambda r: r["spec"]["repeat"]), {
        "CARE_REQUEST_INVARIANT": "true",
        "CARE_GCDF_REVIEW_PRIORITY": "true",
        "CARE_SOLVER_MARGIN_CONSISTENT": str(choice).lower(),
    }


def freeze(directory, originals, gate):
    selected = selection(originals, gate)
    if selected is None:
        return None
    rows, flags = selected
    out = directory / "c/c5_release.json"
    digests = {}
    for row in rows:
        tag = row["accepted"]["tag"]
        digests[tag] = {
            "registration": row["spec"],
            "native_archive_sha256": row["accepted"]["archive_sha256"],
            "scored_terminals_sha256": file_hash(directory / "c/c4" / (tag + ".json")),
        }
    record = {
        "schema": "care_c5_b5_selection_v1",
        "authorized": True,
        "environment": flags,
        "b5_three_window_failure_diagnosis": gate,
        "source_windows": digests,
        "c5_native_manifest_sha256": file_hash(
            directory / "b/build/G2_H1_cap_C/native.json"
        ),
        "frozen_inputs_sha256": {
            str(p.relative_to(directory.parent)): file_hash(p)
            for p in (
                directory.parent / "612_round9/i1/g2_measured_brake_envelope.json",
                directory / "c5/preregistration.json",
            )
        },
        "source_sha256": {
            str(p.relative_to(SOURCE)): file_hash(p)
            for p in (
                SOURCE / "src/egocentric_arm_planner/scripts/request_invariant.py",
                SOURCE / "src/egocentric_arm_planner/scripts/request_invariant_node.py",
                SOURCE / "experiments/online_handoff_612/c4_rejection_causes.py",
            )
        },
        "scope": "This freezes only the registered scheduling and solver settings for C5. The paired B and C5 task criteria and the final safety reviews are evaluated independently on the actual windows.",
    }
    if not out.is_file():
        with tempfile.NamedTemporaryFile(dir=out.parent, mode="w", delete=False) as f:
            tmp = Path(f.name)
            json.dump(record, f, sort_keys=True, indent=2)
            f.write("\n")
        try:
            os.link(tmp, out)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    saved = json.loads(out.read_bytes())
    # These are the scientific inputs to the selection. Retain the source and
    # binary identities available at freeze time independently of later builds.
    for key in (
        "schema",
        "authorized",
        "environment",
        "b5_three_window_failure_diagnosis",
        "source_windows",
        "frozen_inputs_sha256",
    ):
        if saved.get(key) != record[key]:
            raise ValueError("Conflicting C5 selection evidence: " + key)
    return out
