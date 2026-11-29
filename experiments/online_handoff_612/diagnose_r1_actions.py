"""Pair empty-scene observation actions by region and commanded geometry across run realizations."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from attribute_envelope_evidence import ros_fields
from diagnose_handoff_causes import window_data
from observation_gain import read, replay, sha, write
from score_replacement_evidence import (
    actual_echoes,
    grid_index,
    measured_motion,
    stamp_rows,
)

SWITCH = "CARE_R1_ACTION_ATTRIBUTION"


def action_sequence(trace, win):
    traces = sorted(
        (
            t
            for t in trace
            if win["start_monotonic_s"] <= t["monotonic_s"] <= win["end_monotonic_s"]
            and win["start_ros_s"] <= t["ros_s"] <= win["end_ros_s"]
        ),
        key=lambda r: r["monotonic_s"],
    )
    actions = []
    for i, rec in enumerate(traces):
        if rec["stage"] != "scheduled":
            continue
        f = rec["fields"]
        token = f["observation_token"]
        start = rec["monotonic_s"]
        stop = win["end_monotonic_s"]
        end = win["end_ros_ns"]
        reason = "right_censored"
        for follow in traces[i + 1 :]:
            e = follow["fields"]
            stage = follow["stage"]
            if (
                stage == "scheduled"
                or (stage == "unscheduled" and e.get("observation_token") == token)
                or (
                    stage == "acquisition_published"
                    and e.get("active_observation_token") != token
                )
            ):
                stop = follow["monotonic_s"]
                end = round(follow["ros_s"] * 1e9)
                reason = stage
                break
        body = [
            t
            for t in traces[i + 1 :]
            if t["monotonic_s"] < stop and t["fields"].get("observation_token") == token
        ]
        # Continuation receipt can follow the new schedule and explicitly names the old token.
        following_schedules = [
            j for j in range(i + 1, len(traces)) if traces[j]["stage"] == "scheduled"
        ]
        continuation = []
        if following_schedules:
            successor = following_schedules[0]
            next_next = (
                following_schedules[1] if len(following_schedules) > 1 else len(traces)
            )
            new = traces[successor]["fields"]["observation_token"]
            continuation = [
                t["fields"]
                for t in traces[successor:next_next]
                if t["stage"] == "local_r1_continuation_applied"
                and new != token
                and t["fields"].get("previous_token") == token
                and t["fields"].get("observation_token") == new
            ]
        reached = [t["fields"] for t in body if t["stage"] == "local_r1_reached_unseen"]
        seen = [
            t["fields"]
            for t in body
            if t["stage"] == "seen_query"
            and t["fields"].get("region_token") == f["region_token"]
            and t["fields"].get("obligation_id") == f["obligation_id"]
        ]
        feedback = [
            p
            for t in traces[i + 1 :]
            if t["monotonic_s"] < stop
            and t["stage"] == "acquisition_published"
            and t["fields"].get("active_feedback_token") == token
            for p in t["fields"].get("point_gain_events", [])
        ]
        received = [
            t["fields"]
            for t in body
            if t["stage"] == "local_r1_received"
            and t["fields"].get("region") == f["region_token"]
            and str(t["fields"].get("sensor")) == str(f["sensor"])
            and str(t["fields"].get("direction")) == str(f["local_direction"])
        ]
        actions.append(
            dict(
                request_id=len(actions) + 1,
                token=token,
                region_token=f["region_token"],
                obligation_id=f["obligation_id"],
                sensor=f["sensor"],
                selected_sensor_id=f["sensor"],
                direction=f["local_direction"],
                target_source=f.get("target_source"),
                blocked_points=f["points"],
                grid_cells=sorted([list(grid_index(p)) for p in f["points"]]),
                q_vis=f["q_vis"],
                mask=f["q_vis_joint_mask"],
                valid_from_ros_ns=round(rec["ros_s"] * 1e9),
                valid_until_ros_ns=end,
                wall_from_s=start - win["start_monotonic_s"],
                wall_to_s=stop - win["start_monotonic_s"],
                duration_wall_s=stop - start,
                end_reason=reason,
                native_received=received,
                continuation_away=continuation,
                reached_receipts=reached,
                actual_seen=sum(bool(e.get("actual_seen")) for e in seen),
                seen_query_count=len(seen),
                per_point_seen=sum(
                    sum(map(bool, e.get("point_seen", []))) for e in seen
                ),
                seen_queries=[
                    dict(
                        actual_seen=e.get("actual_seen"),
                        point_confidence=e.get("point_confidence"),
                        status=e.get("query_status"),
                        measured_ros_s=e.get("measured_ros_s"),
                        q_distance_inf=e.get("q_distance_inf"),
                    )
                    for e in seen
                ],
                actual_point_gains=feedback,
                raw=[],
                commits=[],
                cooldown_denials=[],
                rejected=[],
                first_measured_motion_ns=None,
            )
        )
    return actions


def strict_result(action):
    if action.get("echo") or action.get("free_traversal"):
        return "selected_head_source_matched_target_observation"
    if (
        action["actual_seen"]
        or action["per_point_seen"]
        or action["actual_point_gains"]
    ):
        return "region_feedback_confirmed_during_tenure_origin_unresolved"
    if action["reached_receipts"]:
        return "measured_reached_commanded_pose_still_unseen"
    if action["first_measured_motion_ns"] is not None:
        return "signed_trajectory_with_measured_motion"
    if action["commits"]:
        return "signed_candidate"
    if action["raw"]:
        return "published_candidate"
    if action["native_received"]:
        return "received_by_planner"
    return (
        "unresolved_before_window_end"
        if action["end_reason"] == "right_censored"
        else "schedule_only"
    )


def key(r, kind):
    region = tuple(tuple(x) for x in r["grid_cells"])
    if kind == "region":
        return region
    sig = (region, r["sensor"], r["direction"], tuple(r["mask"]))
    return sig + (tuple(r["q_vis"]),) if kind == "exact" else sig


def compare(old, new):
    rows = []
    for r in old:
        matches = {}
        for level in ("region", "action", "exact"):
            matches[level] = [
                n["request_id"] for n in new if key(r, level) == key(n, level)
            ]
        exact_count = sum(key(r, "exact") == key(p, "exact") for p in old)
        geom_count = sum(key(r, "action") == key(p, "action") for p in old)
        if len(matches["exact"]) == exact_count == 1:
            category = "unique_identical_command"
        elif matches["exact"]:
            category = "ambiguous_identical_commands"
        elif len(matches["action"]) == geom_count == 1:
            category = "same_objective_head_direction_mask_changed_q"
        elif matches["action"]:
            category = "ambiguous_objective_head_direction_mask"
        elif matches["region"]:
            category = "same_objective_different_observation_action"
        else:
            category = "objective_unmatched_in_other_run"
        rows.append(
            dict(
                ordinal=r["request_id"],
                token=r["token"],
                source_product=r["product"],
                pairing=category,
                same_region=matches["region"],
                same_region_head_direction_mask=matches["action"],
                same_full_command=matches["exact"],
            )
        )
    return rows


def inputs_for_action(z, actions, workspace):
    raw_headers = stamp_rows(z, "raw_candidate_trajectory")
    audit_headers = stamp_rows(z, "audited_candidate_trajectory")
    signed = stamp_rows(z, "committed_trajectory")
    signed_by_token = {}
    for ros, d in ros_fields(z, "observation_candidate_identity"):
        raw = int(d["raw_candidate_stamp_ns"])
        if raw in raw_headers:
            signed_by_token.setdefault(d["observation_token"], []).append((ros, raw))
    outcomes = list(ros_fields(z, "verification_outcome"))
    track = [
        (
            int(f["sample_ros_ns"]),
            int(f["execution_stamp_ns"])
            if f["source"] == "active_trajectory" and float(f["phase_s"]) > 0
            else None,
        )
        for _, f in ros_fields(z, "tracker_summary")
    ]
    offers = {
        v["request_id"]: v
        for _, v in ros_fields(z, "candidate_replacement_request")
        if v["action"] == "reserve"
    }
    cooldown = []
    for t, d in ros_fields(z, "candidate_replacement_grant"):
        if d.get("denial_reason") != "invalid_generation_cooldown":
            continue
        offer = offers.get(d["request_id"])
        if offer and (offer["mode_epoch"], offer["query_stamp_ns"]) == (
            d["mode_epoch"],
            d["query_stamp_ns"],
        ):
            cooldown.append((t, d["request_id"], offer))
    for r in actions:
        lo, hi = r["valid_from_ros_ns"], r["valid_until_ros_ns"]
        r["raw"] = sorted(
            set(
                k
                for t, k in signed_by_token.get(r["token"], [])
                if lo <= t < hi and lo <= k < hi
            )
        )
        r["cooldown_denials"] = [
            dict(request_id=k, receipt_ros_ns=t)
            for t, k, o in cooldown
            if lo <= t < hi
            and o["observation_token"] == r["token"]
            and int(o["obligation_id"]) == r["obligation_id"]
        ]
        for t, v in outcomes:
            if not lo <= t < hi or int(v["raw_candidate_stamp_ns"]) not in r["raw"]:
                continue
            if (
                v["result"] == "safe"
                and v["committed"] == "1"
                and int(v["execution_stamp_ns"]) in signed
                and int(v["audited_trajectory_stamp_ns"]) in audit_headers
            ):
                r["commits"].append(
                    dict(
                        raw_stamp_ns=int(v["raw_candidate_stamp_ns"]),
                        audited_stamp_ns=int(v["audited_trajectory_stamp_ns"]),
                        execution_stamp_ns=int(v["execution_stamp_ns"]),
                        verdict_ros_ns=t,
                    )
                )
            elif v["committed"] == "0":
                r["rejected"].append(
                    dict(
                        raw_stamp_ns=int(v["raw_candidate_stamp_ns"]),
                        result=v["result"],
                        gate=v["safety_gate"],
                        stamp_ns=t,
                    )
                )
    measured_motion(z, track, actions)
    actual_echoes(z, workspace, actions)
    return cooldown


def save_window(workspace, out, tag, study=None, gain_directory=None):
    if study is None:
        study, score = window_data(workspace, tag)
    else:
        score = read(study / "window_scores" / (tag + ".json"))
    gains = gain_directory or out
    case = study / "window_inputs" / tag
    rt = case / "baseline/fixed/runtime"
    rec = read(case / "baseline/runs" / (tag + ".json"))
    win = rec["result"]["benchmark_window"]
    trace_path = rt / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
    with trace_path.open() as f:
        actions = action_sequence(map(json.loads, f), win)
    if len(actions) != score["guards"]["r1_directions_published"]:
        raise ValueError(f"{tag}: lost scheduled actions")
    archive = next(rt.glob("*RESULT*.zip"))
    if sha(archive.read_bytes()) != rec["result"]["archive_sha256"]:
        raise ValueError("Action receipt and real source archive differ")
    with ZipFile(archive) as z:
        cooldown = inputs_for_action(z, actions, case)
    with np.load(gains / "voxel_ledger" / (tag + ".npz")) as l, np.load(
        gains / "task_roi.npz"
    ) as g:
        first, unknown = l["first_tof_known_ros_ns"], ~l["known_at_window_start"]
        roi = g["roi"]
        for i, r in enumerate(actions):
            ids = replay.indices(np.asarray(r["blocked_points"]))
            in_tenure = (
                unknown
                & (first >= r["valid_from_ros_ns"])
                & (first < r["valid_until_ros_ns"])
            )
            r.update(
                product=strict_result(r),
                first_known_target_cells_in_tenure=int(np.sum(in_tenure[ids])),
                first_known_roi_during_tenure_all_heads=int(np.sum(in_tenure & roi)),
                prior_exact_command_ordinals=[
                    p["request_id"]
                    for p in actions[:i]
                    if key(p, "exact") == key(r, "exact")
                ],
                prior_same_objective_head_direction_mask=[
                    p["request_id"]
                    for p in actions[:i]
                    if key(p, "action") == key(r, "action")
                ],
            )
    res = dict(
        tag=tag,
        scheduled=len(actions),
        sources=dict(
            archive=str(archive),
            archive_sha256=rec["result"]["archive_sha256"],
            observation_trace=str(trace_path),
            observation_trace_sha256=sha(trace_path.read_bytes()),
        ),
        all_c3_cooldown_receipts=[
            dict(ros_ns=t, request_id=k, offer=v) for t, k, v in cooldown
        ],
        raw_score_confirmed_seen=score["guards"]["confirmed_blocker_seen"],
        raw_score_seen_queries=score["guards"]["measured_blocker_queries"],
        products=dict(Counter(r["product"] for r in actions)),
        actions=actions,
    )
    write(out / "r1_windows" / (tag + ".json"), res)
    return res


def summarize(out, tags):
    windows = {tag: read(out / "r1_windows" / (tag + ".json")) for tag in tags}
    pairs = []
    action_rows = []
    for tag, data in windows.items():
        for r in data["actions"]:
            action_rows.append(
                dict(
                    tag=tag,
                    ordinal=r["request_id"],
                    obligation_id=r["obligation_id"],
                    region=r["region_token"],
                    token=r["token"],
                    target_cells=r["grid_cells"],
                    head=r["sensor"],
                    direction=r["direction"],
                    q_vis=r["q_vis"],
                    wall_from_s=r["wall_from_s"],
                    wall_to_s=r["wall_to_s"],
                    native_received=len(r["native_received"]),
                    candidates=len(r["raw"]),
                    signed=len(r["commits"]),
                    measured_motion=r["first_measured_motion_ns"] is not None,
                    pose_reached=len(r["reached_receipts"]),
                    queries=r["seen_query_count"],
                    actual_blocker_seen=r["actual_seen"],
                    nearby_new_roi_all_heads=r[
                        "first_known_roi_during_tenure_all_heads"
                    ],
                    head_verified_tof_packets=r.get("verified_tof_packets", 0),
                    selected_head_hit_packets=r.get("blocker_hit_packets", 0),
                    selected_head_hit_ray_free_traversal_packets=r.get(
                        "blocker_free_traversal_packets", 0
                    ),
                    exact_duplicate_of=r["prior_exact_command_ordinals"],
                    product=r["product"],
                    cooldown_denials=r["cooldown_denials"],
                )
            )
    for i in (1, 2, 3):
        for prefix in ("c612b", "c612t"):
            old, new = f"{prefix}empty{i}", f"c613sempty{i}"
            a, b = windows[old]["actions"], windows[new]["actions"]
            pairs.append(
                dict(
                    baseline=old,
                    final=new,
                    count_difference=len(a) - len(b),
                    baseline_to_final=compare(a, b),
                    final_to_baseline=compare(b, a),
                )
            )
    write(
        out / "r1_matched_actions.json",
        dict(
            criterion="Pair the same-seed baseline/config repeat. Per-run token, obligation ordinal or time is not a cross-run action identity. Match target cells, head, direction and mask, then exact q. Report every match and ambiguity.",
            pairs=pairs,
        ),
    )
    with (out / "r1_actions.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=action_rows[0])
        w.writeheader()
        w.writerows(action_rows)
    write(
        out / "r1_action_summary.json",
        dict(
            runs={
                tag: {k: v for k, v in r.items() if k != "actions"}
                for tag, r in windows.items()
            },
            pairings=[
                dict(
                    baseline=r["baseline"],
                    final=r["final"],
                    count_difference=r["count_difference"],
                    baseline_pairings=dict(
                        Counter(t["pairing"] for t in r["baseline_to_final"])
                    ),
                    unmatched_objective_products=dict(
                        Counter(
                            t["source_product"]
                            for t in r["baseline_to_final"]
                            if not t["same_region"]
                        )
                    ),
                    no_exact_command_products=dict(
                        Counter(
                            t["source_product"]
                            for t in r["baseline_to_final"]
                            if not t["same_full_command"]
                        )
                    ),
                )
                for r in pairs
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--summary", action="store_true")
    p.add_argument("tags", nargs="*")
    a = p.parse_args()
    if os.environ.get(SWITCH) != "true":
        p.error("Enable " + SWITCH + "=true for this offline action audit")
    for t in a.tags:
        res = save_window(a.workspace, a.output, t)
        print(t, res["scheduled"], res["products"], flush=True)
    if a.summary:
        summarize(
            a.output,
            [
                f"{cfg}empty{i}"
                for cfg in ("c612b", "c612t", "c613s")
                for i in (1, 2, 3)
            ],
        )
