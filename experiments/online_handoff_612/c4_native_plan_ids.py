"""Bind a solver plan directly from the publisher's rosout, raw wire and admission."""

import json
from pathlib import Path
from zipfile import ZipFile

from c1_hold_timeline import fields, load_messages
from c_intervention_provenance import file_hash


def identities(lines, headers, status):
    plans = {}
    for line in lines:
        if "/local_sparse_scp_planner_node " not in line:
            continue
        tags = (
            "[REPLACEMENT_DIRECTION_RAW] ",
            "[OBSERVATION_WAIT_TASK] ",
            "[VIEWPOINT_SEGMENT] ",
        )
        for marker in tags:
            if marker not in line:
                continue
            row = fields(line.partition(marker)[2])
            raw = row.get("raw_candidate_stamp_ns", row.get("raw_stamp_ns", ""))
            plan = row.get("plan_seq", row.get("plan", ""))
            if not (raw.isdigit() and plan.isdigit()) or int(raw) not in headers:
                continue
            stamp, seq = int(raw), int(plan)
            plans.setdefault(stamp, set()).add(seq)
    owners = {}
    for _, event in status:
        raw = event.get("raw_candidate_stamp_ns", "")
        session = event.get("session")
        tx = event.get("sequence", "")
        if not event.get("admission_stage") or not (
            raw.isdigit() and session and tx.isdigit()
        ):
            continue
        owners.setdefault((session, int(tx)), set()).add(int(raw))
    candidates = []
    for (session, tx), raw in sorted(owners.items()):
        if len(raw) != 1:
            raise ValueError(
                "A physical admission owner identifies multiple raw headers"
            )
        stamp = next(iter(raw))
        sources = plans.get(stamp, set())
        if len(sources) > 1:
            raise ValueError("Two distinct planner IDs claimed the same raw wire")
        candidates.append(
            dict(
                raw_ns=stamp,
                plan=next(iter(sources), None),
                session=session,
                audit_tx=tx,
            )
        )
    return dict(
        timeline={"candidates": candidates},
        raw_header_count=len(headers),
        native_plan_headers=len(plans),
        admissions=len(candidates),
        admissions_without_direct_plan=sum(c["plan"] is None for c in candidates),
        source="Native planner rosout with explicit raw header and plan sequence, exact raw JointTrajectory header, and original admission session/sequence/raw.",
    )


def prepare(runtime, archive, tag, output):
    output.mkdir(parents=True, exist_ok=True)
    dest = output / (tag + ".json")
    if dest.is_file():
        return dest
    logs = runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs")
    paths = sorted(p for p in logs.rglob("rosout.log*") if p.is_file())

    def lines():
        for path in paths:
            with path.open(errors="replace") as f:
                yield from f

    with ZipFile(archive) as z:
        with z.open("run/raw_candidate_trajectory.csv") as f:
            headers = {int(line.split(b",", 3)[2]) for line in f if line[:1].isdigit()}
        status = load_messages(z, "candidate_admission_status")
    doc = identities(lines(), headers, status)
    doc.update(
        tag=tag,
        rosout_sha256={str(p.relative_to(runtime)): file_hash(p) for p in paths},
    )
    if doc["admissions_without_direct_plan"]:
        return None
    dest.write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
    return dest
