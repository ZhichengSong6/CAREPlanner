"""Join unsafe execution rechecks to one physical owner and time-qualified native map evidence."""

from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import replay
from observation_gain import read
from slow_motion_attribution import messages, write_csv


def classify_point(direct, never_possible):
    if direct is not None:
        _, _, _, confidence, visibility, inside, occupancy, last_seen, prior, _ = direct
        if not inside:
            return "native_unknown_outside_grid"
        if occupancy > 0.5:
            return "native_occupied"
        if confidence <= 0.5 and visibility <= 0.5 and prior <= 0.5 and last_seen < 0:
            return "native_unknown"
        return "native_nonunknown_or_recent_source"
    return (
        "unknown_whole_window_from_complete_source" if never_possible else "unresolved"
    )


def explain(stage, tag, expected):
    case = stage / "window_inputs" / tag
    archive = next((case / "baseline/fixed/runtime").glob("*RESULT*.zip"))
    bounds = read(case / "baseline/runs" / (tag + ".json"))["result"][
        "benchmark_window"
    ]
    start, end = bounds["start_ros_ns"], bounds["end_ros_ns"]
    native = read(stage / "o4_native_map" / (tag + ".json"))["complete_possible_inputs"]
    complete = bool(
        native["all_bag_ids_in_emitted"]
        and (
            native["first_unrecorded_published_unique_ray_ros_ns"] is None
            or native["first_unrecorded_published_unique_ray_ros_ns"] > end
        )
    )
    with np.load(stage / "voxel_ledger" / (tag + ".npz")) as f:
        never = (~f["initial_map_known"]) & (
            f["first_tof_known_ros_ns"] == np.iinfo(np.int64).max
        )
    with ZipFile(archive) as z:
        owners = defaultdict(set)
        for _, d in messages(z, "execution_audit_identity"):
            owners[int(d["audit_trajectory_stamp_ns"])].add(
                int(d["execution_stamp_ns"])
            )
        tracker = {
            int(d["sample_ros_ns"]): d for _, d in messages(z, "tracker_summary")
        }
        dates = sorted(tracker)
        seen_bundle = {}
        bad = []
        for t, d in messages(z, "execution_vbc_summary"):
            if "vbc_evidence" not in d:
                if start <= t <= end and d.get("has_violation") == "1":
                    bad.append((t, d, None, False))
                continue
            ev = json.loads(d["vbc_evidence"])
            stamp = int(d["trajectory_stamp_ns"])
            seq = int(ev["bundle_seq"])
            first = seen_bundle.setdefault(stamp, seq)
            if start <= t <= end and d.get("has_violation") == "1":
                bad.append((t, d, ev, first == seq))
    if len(bad) != expected:
        raise ValueError(
            "Execution alarm receipts differ from the nonzero actual window count"
        )
    direct = {}
    wanted = {int(r[1]["trajectory_stamp_ns"]) for r in bad}
    name = "map.jsonl._execution_vbc_audit_trajectory_vbc_selector_node.jsonl.gz"
    with gzip.open(case / "receipts" / name, "rt") as f:
        for row in map(json.loads, f):
            if row.get("truncated"):
                continue
            st = int(row["trajectory_stamp_ns"])
            if st in wanted:
                if st in direct:
                    raise ValueError("Duplicate first map query for one audit")
                direct[st] = (
                    row,
                    {tuple(round(v, 6) for v in pt[:3]): pt for pt in row["points"]},
                )
    result = Counter()
    by_owner = Counter()
    by_state = Counter()
    by_link = Counter()
    point_states = Counter()
    cells = Counter()
    rows = []
    for t, d, ev, is_first in bad:
        audit = int(d["trajectory_stamp_ns"])
        identities = sorted(owners[audit])
        owner = identities[0] if len(identities) == 1 else None
        idx = bisect_right(dates, t) - 1
        frame = tracker[dates[idx]] if idx >= 0 and t - dates[idx] <= 50_000_000 else {}
        tracker_owner = int(frame.get("execution_stamp_ns", 0))
        state = (
            frame.get("execution_state", "unresolved")
            if owner is not None and tracker_owner == owner
            else "unresolved_owner_or_sample"
        )
        by_owner[str(owner)] += 1
        by_state[state] += 1
        map_row, points = direct.get(audit, ({}, {}))
        if map_row and len(points) != int(d.get("swept_voxel_query_count", -1)):
            is_first = False
        recs = []
        for p in (ev or {}).get("violations", []):
            xyz = tuple(round(v, 6) for v in p["point"])
            ids = replay.indices(np.asarray(xyz)[None, :])
            no_source = bool(complete and len(ids) and never[ids[0]])
            actual = points.get(xyz) if is_first else None
            classification = classify_point(actual, no_source)
            point_states[classification] += 1
            by_link[p["sweeping_link"]] += 1
            cells[str(xyz)] += 1
            recs.append(
                dict(
                    cell_m=xyz,
                    link=p["sweeping_link"],
                    native_class=classification,
                    first_query_native_state=None
                    if xyz not in points
                    else points[xyz][3:9],
                    whole_window_never_had_possible_source=no_source,
                    refinement=p.get("refinement_status"),
                    confidence=p.get("confidence"),
                    current_visibility=p.get("current_visibility"),
                    signed_distance_m=p.get("primitive_signed_distance_m"),
                )
            )
        if any(
            x["native_class"]
            in (
                "native_unknown",
                "native_unknown_outside_grid",
                "unknown_whole_window_from_complete_source",
            )
            for x in recs
        ):
            result["unsafe_report_containing_confirmed_unknown"] += 1
        else:
            result["unsafe_report_without_confirmed_unknown"] += 1
        rows.append(
            dict(
                recorder_ns=t,
                audit_trajectory_stamp_ns=audit,
                execution_stamp_ns=owner,
                matching_owner_candidates=json.dumps(identities),
                native_bundle_seq=(ev or {}).get("bundle_seq"),
                matches_retained_first_query=is_first and bool(map_row),
                first_query_map_ns=map_row.get("map_stamp_ns"),
                tracker_sample_ns=dates[idx] if frame else None,
                tracker_state_at_recheck=state,
                tracker_source=frame.get("source"),
                native_violation_count=d.get("violation_count"),
                retained_detail_points=len(recs),
                violation_points=json.dumps(recs),
            )
        )
    outlet = stage / "execution_rechecks"
    outlet.mkdir(exist_ok=True)
    write_csv(outlet / (tag + ".csv"), rows)
    return dict(
        unsafe_reports=len(rows),
        first_ns=rows[0]["recorder_ns"] if rows else None,
        last_ns=rows[-1]["recorder_ns"] if rows else None,
        distinct_audited_headers=len(wanted),
        native_execution_owners=dict(by_owner),
        tracker_state_at_recheck=dict(by_state),
        by_sweeping_link=dict(by_link),
        by_target_center=dict(cells),
        point_evidence=dict(point_states),
        **dict(result),
        csv=str((outlet / (tag + ".csv")).relative_to(stage)),
        evidence_basis="Each raw negative audit remains in S3. Only the matching first VBC bundle can use its saved first map reply directly; later bundle states require a separate causal proof. A non-prior cell absent from every possible real source packet for the whole window is provably UNKNOWN. A repeated audit of a stopped execution still counts as a failed audit.",
    )
