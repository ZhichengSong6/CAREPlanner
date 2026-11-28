"""Associate successful PIQP solves, signed prefixes, constraint margins and measured time."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from slow_motion_attribution import (
    STUDY,
    archive_case,
    as_number,
    messages,
    native_messages,
    read,
    rows,
    write_csv,
)


FAMILIES = (
    "vbc",
    "gcdf",
    "trust",
    "velocity_trust",
    "speed",
    "accel",
    "ground",
    "occupied",
)
PUBLISHED = {
    "candidate_published",
    "geometric_restore_candidate_published",
    "fixed_start_recovery_candidate_published",
}


def trajectories(z, name, first_only=False):
    result = {}
    with z.open("run/" + name + ".csv") as f:
        for line in f:
            if not line[:1].isdigit():
                continue
            row = line.decode().rstrip().split(",", 18 if first_only else -1)
            stamp = int(row[2])
            if stamp in result:
                raise ValueError("Duplicate trajectory stamp " + str(stamp))
            value = (
                np.asarray(row[11:18], float)
                if first_only
                else np.asarray(row[11:], float).reshape(-1, 22)
            )
            result[stamp] = value
    return result


def raw_pairs(publications, raws):
    # Both single-publisher streams are complete. Require order and uniquely
    # nearest neighbors in BOTH directions. Ambiguities have no assigned QP.
    stamps = sorted(raws)
    t = np.array([x[0] for x in publications], dtype=np.int64)
    if len(t) != len(stamps) or np.any(np.diff(t) <= 0):
        return {}
    result = {}
    for i, (receipt, stamp) in enumerate(zip(t, stamps)):
        d = abs(receipt - stamp)
        if all(
            abs(receipt - stamps[j]) > d and abs(t[j] - stamp) > d
            for j in (i - 1, i + 1)
            if 0 <= j < len(t)
        ):
            result[stamp] = publications[i][1]
    return result


def locate_ledger(root, out, tag):
    bases = [
        out,
        root / STUDY / "612_round3",
        root / STUDY / "612_round2",
        root / STUDY / "612",
    ]
    body = first = audit = None
    for b in bases:
        if audit is None and (b / "a2" / (tag + ".json")).is_file():
            audit = b / "a2" / (tag + ".json")
        for folder in ("repeated_body", "baseline_audit", "a2"):
            f = b / folder / (tag + "_whole_body.json")
            n = b / folder / (tag + "_first_free.npz")
            if body is None and f.is_file():
                body = f
            if first is None and n.is_file():
                first = n
    if not all([body, first, audit]):
        return None
    return read(body), first, read(audit)


def clearance(z, root, out, tag, geo, stampqs, start, end, record):
    from unknown_distance_tracking import measured_evidence, distance_chunk
    from audit_mount_envelope import replay

    info = locate_ledger(root, out, tag)
    if not info:
        return {}, "missing_authenticated_map_inputs"
    body, first, audit = info
    if (
        audit["urdf_sha256"] != geo.sha
        or not body["archive_sha256"]
        == audit["archive_sha256"]
        == record["result"]["archive_sha256"]
    ):
        raise ValueError("Distance replay inputs do not belong to this run")
    evidence, _, _, meta = measured_evidence(z, body, audit, first, geo, start, end)
    result = {}
    stamps = np.array(sorted(k for k in stampqs if start <= k <= end), dtype=np.int64)
    for a in range(0, len(stamps), 64):
        ss = stamps[a : a + 64]
        q = np.array([stampqs[int(k)] for k in ss])
        radius = 0.06
        while True:
            distances, cells, owners = distance_chunk(geo, evidence, ss, q, radius)
            if np.all(distances <= radius):
                break
            radius *= 2
            if radius > 4:
                raise ValueError("No UNKNOWN center in mapped workspace")
        for i, stamp in enumerate(ss):
            values = {}
            for j, name in enumerate(("all", "moving")):
                cell = cells[j, i]
                values.update(
                    {
                        name + "_unknown_center_distance_m": max(
                            0.0, float(distances[j, i])
                        ),
                        name + "_unknown_center_signed_m": float(distances[j, i]),
                        name + "_unknown_center_xyz": ",".join(
                            "%.6f" % x for x in replay.COORDS[cell]
                        ),
                        name + "_unknown_center_link": geo.primitives[owners[j, i]][
                            "link"
                        ],
                    }
                )
            result[int(stamp)] = values
    return result, meta


def positions(geo, goal_stamps, goals, q0, qn, t):
    from unknown_distance_tracking import endpoint_transform

    if not len(t):
        return []
    wrist, cal, _ = endpoint_transform(geo)
    two = np.vstack((q0, qn))
    fk = geo.poses([wrist], two)[wrist] @ cal
    start, end = np.split(fk[:, :3, 3], 2)
    idx = np.searchsorted(goal_stamps, t, side="right") - 1
    ds = np.linalg.norm(start - goals[np.maximum(idx, 0)], axis=1)
    de = np.linalg.norm(end - goals[np.maximum(idx, 0)], axis=1)
    return [
        (float(a), float(b)) if v >= 0 else (None, None) for a, b, v in zip(ds, de, idx)
    ]


def hypotheses(row):
    if not row:
        return [], "missing_qp_identity"
    if row.get("same_qp_solution") != "1":
        return [], "missing_original_qp_or_curve_changed"
    if row.get("fixed_recheck") == "1":
        return [], "coordinates_pinned_for_recheck"
    active = [k for k in FAMILIES if int(row.get(k + "_dual_active", 0) or 0) > 0]
    if not active:
        return [], "no_tight_row_with_positive_identifiable_dual"
    return active, "joint_constraint_evidence" if len(
        active
    ) > 1 else "one_constraint_family_with_evidence"


def analyze(root, out, tag, spatial=True):
    from compute_fixed_mount_mask import RobotGeometry

    case, archive, _ = archive_case(root, tag)
    record = read(case / "baseline/runs" / (tag + ".json"))
    actual = bool(
        record.get("actual_environment", {}).get("CARE_SLOW_MOTION_DIAGNOSTICS")
        == "true"
    )
    native = out / (tag + "_native.log.gz")
    if actual and not native.exists():
        raise ValueError("Missing native solve trace")
    idqueries = {}
    native_solves = {}
    native_raw = {}
    for kind, d in native_messages(native):
        if kind == "SLOW_MOTION_QUERY":
            q = int(d["query_stamp_ns"])
            if q in idqueries and idqueries[q] != d:
                raise ValueError("Ambiguous query owner")
            idqueries[q] = d
        elif kind == "SLOW_MOTION_SOLVE":
            native_solves[int(d["solve_id"])] = d
        elif kind == "SLOW_MOTION_RAW":
            native_raw[int(d["raw_candidate_stamp_ns"])] = d
    urdfrel = Path("src/arm_description/urdf/Arm_with_self_filter_collision.urdf")
    urdf = next(
        p
        for p in (
            case / "baseline/fixed/runtime" / urdfrel,
            root / STUDY / "612_round2/replay_runtime" / urdfrel,
        )
        if p.is_file()
    )
    geometry = RobotGeometry(urdf)
    with ZipFile(archive) as z:
        window = json.loads(z.read("run/goal_stop_status.json"))["benchmark_window"]
        start, end = window["start_ros_ns"], window["end_ros_ns"]
        locals_ = list(messages(z, "local_planner_summary"))
        publications = [(t, v) for t, v in locals_ if v.get("event") in PUBLISHED]
        raw = trajectories(z, "raw_candidate_trajectory")
        query = trajectories(z, "local_gcdf_query", True)
        signed = trajectories(z, "committed_trajectory")
        public = raw_pairs(publications, raw)
        goal_seq = sorted(
            (
                int(v["field.header.stamp"]),
                [float(v["field.pose.position." + n]) for n in "xyz"],
            )
            for v in rows(z, "ee_target_pose")
            if v["field.header.frame_id"] == "base_link"
        )
        goal_stamps, goals = (
            np.array([p[0] for p in goal_seq]),
            np.array([p[1] for p in goal_seq]),
        )
        final_vbc = defaultdict(list)
        for _, d in messages(z, "candidate_vbc_summary"):
            if d.get("trajectory_stamp_ns"):
                final_vbc[int(d["trajectory_stamp_ns"])].append(d)
        committed = defaultdict(list)
        for _, d in messages(z, "verification_outcome"):
            if d.get("result") == "safe" and d.get("committed") == "1":
                execid = int(d["execution_stamp_ns"])
                rawid = int(d["raw_candidate_stamp_ns"])
                if execid not in signed or execid in [
                    e["execution_stamp_ns"] for e in committed[rawid]
                ]:
                    continue
                pre = float(
                    d["cycle_recovery_prefix_s"]
                    if d["verification_view"] == "repair_prefix_brake_hold"
                    else d["task_execution_prefix_s"]
                )
                audit = int(d["audited_trajectory_stamp_ns"])
                exact = [
                    a
                    for a in final_vbc[audit]
                    if a.get("success") == "1" and a.get("has_violation") == "0"
                ]
                path = signed[execid]
                prefix = path[:, 21] * 1e-9 <= pre + 1e-7
                committed[rawid].append(
                    dict(
                        execution_stamp_ns=execid,
                        audit_stamp_ns=audit,
                        accepted_prefix_s=pre,
                        signed_task_prefix_peak_rad_s=float(
                            np.max(abs(path[prefix, 7:14]))
                        ),
                        signed_whole_peak_rad_s=float(np.max(abs(path[:, 7:14]))),
                        signed_prefix_endpoint_q=path[np.where(prefix)[0][-1], :7],
                        signed_start_q=path[0, :7],
                        signed_stop_q=path[-1, :7],
                        final_vbc_exact_receipts=len(exact),
                        final_vbc_violation_count=as_number(
                            exact[-1].get("violation_count")
                        )
                        if exact
                        else None,
                        final_vbc_queried_voxels=as_number(
                            exact[-1].get("swept_voxel_query_count")
                        )
                        if exact
                        else None,
                    )
                )
        native_qs = {}
        for q, d in native_solves.items():
            stamp = int(d["query_stamp_ns"])
            point = np.array([float(n) for n in d["start_q"].split(",")])
            reference = query.get(stamp)
            if reference is not None and np.max(abs(point - reference)) > 1e-8:
                raise ValueError("Native q0 differs from actual query")
            if stamp in native_qs and np.max(abs(native_qs[stamp] - point)) > 1e-8:
                raise ValueError("Multiple q0 with one query")
            native_qs[stamp] = point
        successful = [
            (t, d)
            for t, d in locals_
            if d.get("event") == "scp_solved"
            and d.get("status") == "solved"
            and d.get("probe") == "0"
        ]
        selected = (
            set(native_qs)
            if actual
            else {int(d["query_stamp_ns"]) for _, d in successful}
        )
        for d in public.values():
            selected.add(int(d["query_stamp_ns"]))
        qs = {
            s: (native_qs[s] if s in native_qs else query[s])
            for s in selected
            if s in native_qs or s in query
        }
        distances, meta = (
            clearance(z, root, out, tag, geometry, qs, start, end, record)
            if spatial
            else ({}, "not_requested")
        )

    def base(stamp):
        row = dict(
            tag=tag,
            query_stamp_ns=stamp,
            query_in_window=int(start <= stamp <= end),
            start_q=",".join("%.14g" % n for n in qs[stamp]) if stamp in qs else None,
        )
        row.update(distances.get(stamp, {}))
        return row

    solve_rows = []
    if actual:
        for sid, d in sorted(native_solves.items()):
            stamp = int(d["query_stamp_ns"])
            entry = base(stamp)
            owner = idqueries.get(stamp, {})
            entry.update(d)
            entry.update(
                plan_seq=owner.get("plan_seq"),
                source="native_PIQP_SOLVED",
                raw_candidate_stamp_ns=None,
            )
            solve_rows.append(entry)
    else:
        for t, d in successful:
            stamp = int(d["query_stamp_ns"])
            entry = base(stamp)
            entry.update(
                plan_seq=d["plan_seq"],
                solve_id=None,
                mode="REPAIR" if d["repair"] == "1" else "NORMAL",
                source="historical_selected_scp_solution",
                raw_candidate_stamp_ns=None,
                gcdf_linearization_min_model=as_number(d.get("min_d")),
                vbc_proposal_rows_including_ground_occupied=as_number(
                    d.get("primitive_observation_rows")
                ),
                observed_step_inf_rad=as_number(d.get("step_inf")),
                summary_reported_trust_q_inf_rad=as_number(d.get("trust_q_inf")),
            )
            solve_rows.append(entry)
    by_id = {str(e["solve_id"]): e for e in solve_rows if e.get("solve_id")}
    by_q = defaultdict(list)
    for e in solve_rows:
        by_q[(int(e.get("plan_seq") or -1), int(e["query_stamp_ns"]))].append(e)
    candidate = []
    executions = {}
    signed_items = [item for members in committed.values() for item in members]
    ts = [item["execution_stamp_ns"] for item in signed_items]
    starts = [item["signed_start_q"] for item in signed_items]
    for prefix, end_field in (
        ("prefix", "signed_prefix_endpoint_q"),
        ("stop", "signed_stop_q"),
    ):
        results = positions(
            geometry,
            goal_stamps,
            goals,
            starts,
            [item[end_field] for item in signed_items],
            ts,
        )
        for item, (begin, finish) in zip(signed_items, results):
            item["signed_" + prefix + "_goal_reduction_m"] = (
                begin - finish if begin is not None else None
            )
    stamps = sorted(raw)
    both = positions(
        geometry,
        goal_stamps,
        goals,
        np.array([raw[s][0, :7] for s in stamps]),
        np.array([raw[s][-1, :7] for s in stamps]),
        stamps,
    )
    for stamp, (ds, de) in zip(stamps, both):
        src = native_raw.get(stamp, {})
        pub = public.get(stamp, {})
        query_stamp = int(src.get("query_stamp_ns", pub.get("query_stamp_ns", 0)))
        plan = int(src.get("plan_seq", pub.get("plan_seq", -1)))
        selected_solve = by_id.get(src.get("solve_id")) if src else None
        if not src and len(by_q[(plan, query_stamp)]) == 1:
            selected_solve = by_q[(plan, query_stamp)][0]
        row = base(query_stamp)
        row.update(selected_solve or {})
        row.update(
            raw_candidate_stamp_ns=stamp,
            raw_in_window=int(start <= stamp <= end),
            plan_seq=plan if plan >= 0 else None,
            solve_id=src.get("solve_id"),
            mode=src.get("mode")
            or (
                "REPAIR"
                if pub.get("repair") == "1"
                else "NORMAL"
                if pub.get("repair") == "0"
                else None
            ),
            same_qp_solution=src.get("same_qp_solution"),
            peak_raw_reference_rad_s=float(abs(raw[stamp][:, 7:14]).max()),
            raw_start_goal_m=ds,
            raw_end_goal_m=de,
            raw_goal_reduction_m=ds - de if ds is not None else None,
            signed_execution_count=len(committed[stamp]),
        )
        if selected_solve is not None:
            selected_solve.update(
                raw_candidate_stamp_ns=stamp,
                linked_raw_peak_rad_s=row["peak_raw_reference_rad_s"],
                linked_raw_goal_reduction_m=row["raw_goal_reduction_m"],
            )
            if not src:
                # Published legacy vectors are observable. An internal recovery
                # may replace the selected PIQP primal before publication.
                selected_solve["legacy_raw_matches_qp_primal"] = "unrecorded"
        for signedrow in committed[stamp]:
            k = signedrow["execution_stamp_ns"]
            detail = dict(
                row, **{a: b for a, b in signedrow.items() if not a.endswith("_q")}
            )
            executions[k] = detail
        candidate.append(row)
    if actual and any(
        int(d["query_stamp_ns"]) not in idqueries for d in by_id.values()
    ):
        raise ValueError("Actual solve with no native query owner")
    per_family = defaultdict(float)
    per_scope = defaultdict(float)
    enriched = []
    with (out / (tag + "_near_static_intervals.csv")).open() as f:
        for interval in csv.DictReader(f):
            if interval["category"] != "executing_slow":
                continue
            st = int(interval["execution_stamp_ns"])
            e = executions.get(st, {})
            active, identify = hypotheses(e)
            phase = interval["phase"]
            cause = (
                phase
                if phase in ("certified_brake", "certified_hold_tail")
                else identify
            )
            flags = "+".join(active) if active else "none_or_unidentified"
            seconds = float(interval["wall_s"])
            per_scope[cause] += seconds
            if phase == "task_prefix":
                per_family[flags] += seconds
            enriched.append(
                dict(
                    interval,
                    mode=e.get("mode"),
                    query_stamp_ns=e.get("query_stamp_ns"),
                    solve_id=e.get("solve_id"),
                    attribution=cause,
                    qp_evidence_scope="whole_horizon",
                    qp_families=flags,
                    signed_task_prefix_peak_rad_s=e.get(
                        "signed_task_prefix_peak_rad_s"
                    ),
                    signed_prefix_goal_reduction_m=e.get(
                        "signed_prefix_goal_reduction_m"
                    ),
                )
            )
    solvefields = (
        "peak_ref_rad_s",
        "vbc_sides",
        "vbc_tight",
        "vbc_dual_active",
        "vbc_min_gap",
        "gcdf_solution_linear_min_model",
        "trust_dual_active",
        "speed_dual_active",
        "accel_dual_active",
        "goal_reduction_m",
        "all_unknown_center_distance_m",
        "moving_unknown_center_distance_m",
    )
    for e in solve_rows:
        for field in solvefields:
            e.setdefault(field, None)
    for suffix, records in (
        ("solves", solve_rows),
        ("raw", candidate),
        ("signed", list(executions.values())),
        ("slow_attribution", enriched),
    ):
        write_csv(out / (tag + "_" + suffix + ".csv"), records)
    info = dict(
        tag=tag,
        native_enabled=actual,
        raw_publications=len(raw),
        native_raw_links=len(native_raw),
        historical_validated_raw_links=len(public),
        n_signed=sum(map(len, committed.values())),
        signed_with_raw=len(executions),
        in_window_successes=sum(int(e["query_in_window"]) for e in solve_rows),
        solver_rows=len(solve_rows),
        in_window_successes_with_full_grid_clearance=sum(
            bool(e["query_in_window"])
            and e.get("all_unknown_center_distance_m") is not None
            for e in solve_rows
        ),
        independent_spatial_evidence=meta,
        seconds_by_executing_slow_attribution=dict(per_scope),
        task_prefix_s_by_joint_constraint_combination=dict(per_family),
    )
    (out / (tag + "_solve_coverage.json")).write_text(json.dumps(info, indent=2) + "\n")
    print(
        tag,
        info["in_window_successes"],
        info["signed_with_raw"],
        dict(per_scope),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--skip-spatial", action="store_true")
    ap.add_argument("tags", nargs="*")
    a = ap.parse_args()
    r = a.workspace.resolve()
    out = a.output.resolve()
    with (r / STUDY / "612_round3/round3_windows.csv").open() as f:
        sequence = [x["tag"] for x in csv.DictReader(f)]
    for tag in a.tags or sequence:
        analyze(r, out, tag, not a.skip_spatial)


if __name__ == "__main__":
    main()
