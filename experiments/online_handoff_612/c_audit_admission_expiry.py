"""Bound signing time against the authenticated issuer clock using real downstream receipts."""

from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
from zipfile import ZipFile

from c1_hold_timeline import armed_bounds, fields, load_messages, read


def segments(runtime, tag):
    markers = defaultdict(set)
    logs = runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs")
    for path in logs.rglob("rosout.log*"):
        if not path.is_file():
            continue
        with path.open(errors="replace") as stream:
            for line in stream:
                if "[EXECUTION_SEGMENT] execution_stamp_ns=" not in line:
                    continue
                match = re.match(
                    r"([0-9]+\.[0-9]+) \w+ /optimized_trajectory_continuity ", line
                )
                if match:
                    data = fields(line.partition("[EXECUTION_SEGMENT] ")[2])
                    markers[int(data["execution_stamp_ns"])].add(
                        int(Decimal(match[1]) * 10**9)
                    )
    return {owner: min(times) for owner, times in markers.items()}


def assess(messages, track, publish_after, start, stop):
    entries = {}
    statuses_without_identity = 0
    for t, msg in sorted(messages, key=lambda row: row[0]):
        if not msg.get("admission_stage"):
            continue
        fields = (
            "session",
            "sequence",
            "receiver_boot_id",
            "raw_candidate_stamp_ns",
            "payload_sha256",
        )
        key = tuple(msg.get(f) for f in fields)
        if not all(key):
            statuses_without_identity += int(start <= t < stop)
            continue
        entry = entries.setdefault(
            key,
            dict(
                owner=dict(zip(fields, key)),
                source=set(),
                state=set(),
                seen=[],
                commits={},
            ),
        )
        entry["seen"].append(t)
        entry["state"].add(msg["admission_stage"])
        if msg.get("lease_issued_ros_ns") and msg.get("lease_deadline_ros_ns"):
            entry["source"].add(
                (int(msg["lease_issued_ros_ns"]), int(msg["lease_deadline_ros_ns"]))
            )
        if (
            msg.get("committed") == "1"
            and msg.get("result") == "safe"
            and msg.get("execution_stamp_ns")
        ):
            owner = int(msg["execution_stamp_ns"])
            entry["commits"].setdefault(owner, t)
    accepted = defaultdict(list)
    for t, msg in track:
        if (
            msg.get("sample_ros_ns")
            and msg.get("execution_stamp_ns")
            and msg.get("source") == "active_trajectory"
        ):
            accepted[int(msg["execution_stamp_ns"])].append(int(msg["sample_ros_ns"]))
    rows = []
    intersecting = 0
    missing = 0
    inconsistent = 0
    for entry in entries.values():
        if not any(start <= t < stop for t in entry["seen"]) and not any(
            start <= n < stop for n in entry["commits"]
        ):
            continue
        intersecting += 1
        source = entry["source"]
        if not source:
            missing += 1
        if len(source) > 1:
            inconsistent += 1
        issue, end = next(iter(source)) if len(source) == 1 else (None, None)
        for owner, terminal_recorded in entry["commits"].items():
            if not start <= owner < stop:
                continue
            after = publish_after.get(owner)
            tracker = min(accepted[owner], default=None)
            if end is None:
                classification = "missing_issuer_deadline"
            elif owner < issue:
                classification = "signed_token_before_issue"
            elif owner >= end:
                classification = "signed_token_at_or_after_expiry"
            elif after is not None and after < end:
                classification = "publisher_postcommit_before_expiry"
            elif tracker is not None and tracker < end:
                classification = "tracker_active_before_expiry"
            else:
                classification = "actual_signing_not_bracketed_before_expiry"
            rows.append(
                dict(
                    identity=entry["owner"],
                    issued_ros_ns=issue,
                    deadline_ros_ns=end,
                    execution_stamp_ns=owner,
                    same_publisher_postcommit_ros_ns=after,
                    tracker_first_active_ros_ns=tracker,
                    terminal_recorder_ros_ns=terminal_recorded,
                    execution_stamp_slack_ms=None
                    if end is None
                    else (end - owner) * 1e-6,
                    classification=classification,
                )
            )
    counts = {
        k: sum(r["classification"] == k for r in rows)
        for k in (
            "missing_issuer_deadline",
            "signed_token_before_issue",
            "signed_token_at_or_after_expiry",
            "publisher_postcommit_before_expiry",
            "tracker_active_before_expiry",
            "actual_signing_not_bracketed_before_expiry",
        )
    }
    return dict(
        intersecting_admission_owners=intersecting,
        owners_missing_any_issuer_evidence=missing,
        inconsistent_deadlines_for_same_owner=inconsistent,
        statuses_missing_identity=statuses_without_identity,
        signed_tokens_in_window=len(rows),
        signed_by_class=counts,
        records=rows,
        interpretation="The native EXECUTION_SEGMENT is emitted on the issuing node after the actual committed publication. The later active tracker stamp is an independent post-signing witness on its local copy of the same /clock. A header stamp alone is the registered execution identity; a later postcommit log alone cannot prove a late signature. A zero-commit window offers no signing comparison.",
    )


def score(root, stage, tag, out):
    case = stage / "window_inputs" / tag
    if not case.exists():
        case = root / ".runtime_tmp" / tag
    rt = case / "baseline/fixed/runtime"
    (arc,) = rt.glob("*live_" + tag + ".zip")
    window = armed_bounds(stage, tag, read(case / "baseline/runs" / (tag + ".json")))
    with ZipFile(arc) as z:
        report = assess(
            load_messages(z, "candidate_admission_status"),
            load_messages(z, "tracker_summary"),
            segments(rt, tag),
            int(window["start_ros_ns"]),
            int(window["end_ros_ns"]),
        )
    report.update(tag=tag, armed_ros_ns=[window["start_ros_ns"], window["end_ros_ns"]])
    out.mkdir(exist_ok=True, parents=True)
    (out / (tag + ".json")).write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    return report
