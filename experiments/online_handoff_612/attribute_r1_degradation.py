"""Trace R1 production losses across repeated empty scenes and explicit post-stop opportunities."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

from diagnose_r1_actions import compare, save_window
from observation_gain import STUDY, read, sha, write
from slow_motion_attribution import messages, write_csv


def nearest_state(ts, values, trial):
    k = bisect_right(ts, trial) - 1
    if k < 0 or trial - ts[k] > 50_000_000:
        return None
    d = values[k]
    return dict(
        sample_ros_ns=ts[k],
        age_ns=trial - ts[k],
        state=d["execution_state"],
        source=d["source"],
        execution_stamp_ns=int(d["execution_stamp_ns"]),
    )


def normalized_context(current, wall_s, actual_stamp=None):
    a, lo, hi = current["anchors"], current["start_ros"], current["duration"]
    if not 0 <= wall_s <= hi:
        return dict(status="outside_window")
    i = max(0, min(len(a) - 2, int(np.searchsorted(a[:, 0], wall_s) - 1)))
    t = (
        actual_stamp
        if actual_stamp is not None
        else round((lo + np.interp(wall_s, a[:, 0], a[:, 1])) * 1e9)
    )
    h = next(
        (v for v in current["holds"] if v["from_wall_s"] <= wall_s < v["to_wall_s"]),
        None,
    )
    active = next(
        (
            v
            for v in reversed(current["actions"])
            if v["valid_from_ros_ns"] <= t < v["valid_until_ros_ns"]
        ),
        None,
    )
    return dict(
        status="measured",
        relative_wall_s=wall_s,
        ros_ns=t,
        clock_source="actual action"
        if actual_stamp is not None
        else "same elapsed task time in a different run",
        clock_anchor_bracket_wall_s=[float(a[i, 0]), float(a[i + 1, 0])],
        tracker=nearest_state(*current["tracker"], t),
        hold_category=h["category"] if h else None,
        hold_reason=h["reason"] if h else None,
        hold_simultaneous=h["simultaneous"] if h else [],
        active_region=(active or {}).get("grid_cells"),
        active_token=(active or {}).get("token"),
        inside_post_timeout_hold=any(
            lo <= wall_s < hi for lo, hi in current["no_attempt_hold"]
        ),
        blocking_receipts_in_same_250ms=[
            q for q in current["causes"] if abs(wall_s - q["wall_s"]) <= 0.25
        ],
    )


def head_summary(obs, action_contexts):
    return dict(
        direction_calculations_by_head=dict(
            Counter(
                str(e["fields"].get("sensor", "not_recorded"))
                for e in obs
                if e["stage"] == "local_r1_observation_direction"
            )
        ),
        issued_by_head=dict(Counter(str(a["head"]) for a in action_contexts)),
        issued_directions=dict(Counter(str(a["direction"]) for a in action_contexts)),
        distinct_published_tokens=len({a["token"] for a in action_contexts}),
        distinct_raw_identified_with_issued_tokens=len(
            {raw for a in action_contexts for raw in a["raw"]}
        ),
        distinct_signed_owners=len(
            {rec["execution_stamp_ns"] for a in action_contexts for rec in a["commits"]}
        ),
    )


def build_context(root, stage, out, tag, action_source, holds_directory=None):
    from audit_original_window_time import clock_anchors

    case = stage / "window_inputs" / tag
    rt = case / "baseline/fixed/runtime"
    f = rt / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
    archived = read(case / "baseline/runs" / (tag + ".json"))
    b = archived["result"]["benchmark_window"]
    obs = [
        x
        for x in map(json.loads, f.open())
        if b["start_monotonic_s"] <= x["monotonic_s"] <= b["end_monotonic_s"]
        and b["start_ros_s"] <= x["ros_s"] <= b["end_ros_s"]
    ]
    actions = read(action_source / "r1_windows" / (tag + ".json"))
    ar = next(rt.glob("*RESULT*.zip"))
    if actions["sources"]["archive_sha256"] != sha(ar.read_bytes()) or actions[
        "sources"
    ]["observation_trace_sha256"] != sha(f.read_bytes()):
        raise ValueError("Actions refer to a different archived benchmark")
    if holds_directory is None:
        holds = []
    else:
        holds = read(holds_directory / "windows" / (tag + ".json"))["all_hold_slices"]
    sc = read(stage / "window_scores" / (tag + ".json"))
    if len(actions["actions"]) != sc["guards"]["r1_directions_published"]:
        raise ValueError("Lost or duplicated R1 schedule")
    with ZipFile(ar) as z:
        anchors, _ = clock_anchors(z, obs, b)
        states = {int(v["sample_ros_ns"]): v for _, v in messages(z, "tracker_summary")}
        grants = [
            (t, q)
            for t, q in messages(z, "candidate_replacement_grant")
            if b["start_ros_ns"] <= t <= b["end_ros_ns"]
        ]
        reqs = {
            q["request_id"]: q
            for t, q in messages(z, "candidate_replacement_request")
            if q["action"] in ("reserve", "reserve_owner")
        }
        verdicts = [
            (t, q)
            for t, q in messages(z, "verification_outcome")
            if b["start_ros_ns"] <= t <= b["end_ros_ns"]
        ]
        profiles = defaultdict(list)
        for t, v in messages(z, "candidate_vbc_summary"):
            if v.get("has_violation") == "1" and "vbc_evidence" in v:
                details = json.loads(v["vbc_evidence"])
                profiles[int(v["trajectory_stamp_ns"])].append(
                    (
                        t,
                        details.get("bundle_seq"),
                        [p.get("refinement_status") for p in details["violations"]],
                    )
                )
    events = []

    def add_ros(stage, t, value):
        wall = float(
            np.interp(t / 1e9 - b["start_ros_s"], anchors[:, 1], anchors[:, 0])
        )
        events.append(dict(stage=stage, stamp_ns=t, wall_s=wall, **value))

    for t, g in grants:
        original = reqs.get(g.get("request_id"), {})
        if g.get("granted") == "0":
            add_ros(
                "replacement_denied",
                t,
                dict(
                    reason=g.get("denial_reason"),
                    remaining=g.get("remaining"),
                    lineage=g.get("lineage"),
                    request_id=g.get("request_id"),
                    observation_token=original.get("observation_token"),
                ),
            )
    for t, g in verdicts:
        if g.get("result") == "safe":
            continue
        audit = int(g["audited_trajectory_stamp_ns"])
        hits = [
            (s, seq, vv)
            for s, seq, vv in profiles.get(audit, [])
            if s <= t + 50_000_000
        ]
        # Identity and gate tie a terminal rejection to the tried audit. Multiple map
        # bundles are kept; rejected margins require the exact geometric label.
        margins = [
            dict(stamp_ns=s, bundle_seq=seq)
            for s, seq, vv in hits
            if "tracking_safety_envelope" in vv
        ]
        add_ros(
            "candidate_rejected",
            t,
            dict(
                reason=g.get("safety_gate"),
                result=g["result"],
                raw_ns=int(g["raw_candidate_stamp_ns"]),
                audit_ns=audit,
                tracking_margin_observed_on_same_audit=margins,
            ),
        )
    for e in obs:
        if e["stage"] not in (
            "generation_started",
            "generated",
            "local_r1_observation_direction",
            "scheduled",
            "unscheduled",
            "pending_work_obsolete",
            "final_vbc_recovery",
            "local_r1_reached_unseen",
            "local_r1_continuation_applied",
        ):
            continue
        fields = e["fields"]
        events.append(
            dict(
                stage=e["stage"],
                wall_s=e["monotonic_s"] - b["start_monotonic_s"],
                stamp_ns=round(e["ros_s"] * 1e9),
                **{
                    k: fields[k]
                    for k in (
                        "reason",
                        "vbc_identity",
                        "generation_event_id",
                        "observation_token",
                        "source_trajectory_stamp_ns",
                        "points",
                        "actual_observation_completed",
                        "previous_token",
                        "obligation_id",
                        "target_margin_m",
                        "sensor",
                        "compute_ms",
                        "local_direction",
                        "masked_error_rad",
                    )
                    if k in fields
                },
            )
        )
    keys = sorted(states)
    dur = b["end_monotonic_s"] - b["start_monotonic_s"]
    no_attempt = [
        (h["from_wall_s"], h["to_wall_s"])
        for h in holds
        if h["measured_near_static"]
        and h["tracker_state"] in ("STOPPING", "STOPPED_HOLD")
        and h["category"] == "state_evidence"
        and any("/after_terminal_until_next_attempt/" in v for v in h["simultaneous"])
    ]
    ctx = dict(
        anchors=anchors,
        start_ros=b["start_ros_s"],
        duration=dur,
        tracker=(keys, [states[k] for k in keys]),
        holds=holds,
        actions=actions["actions"],
        causes=[
            e
            for e in events
            if e["stage"]
            in (
                "replacement_denied",
                "candidate_rejected",
                "pending_work_obsolete",
                "final_vbc_recovery",
            )
        ],
        no_attempt_hold=no_attempt,
    )
    action_contexts = []
    for v in actions["actions"]:
        holder = normalized_context(ctx, v["wall_from_s"], v["valid_from_ros_ns"])
        raw = set(v["raw"])
        action_contexts.append(
            dict(
                ordinal=v["request_id"],
                token=v["token"],
                obligation=v["obligation_id"],
                points=v["grid_cells"],
                head=v["sensor"],
                direction=v["direction"],
                valid_from_ros_ns=v["valid_from_ros_ns"],
                valid_until_ros_ns=v["valid_until_ros_ns"],
                selected_head_hit_packets=v.get("blocker_hit_packets", 0),
                selected_head_free_traversals_from_hit=v.get(
                    "blocker_free_traversal_packets", 0
                ),
                measured_reached=len(v["reached_receipts"]),
                wall_s=v["wall_from_s"],
                source_product=v["product"],
                tracker=holder["tracker"],
                raw=v["raw"],
                commits=v["commits"],
                rejected=v["rejected"],
                actual_seen=v["actual_seen"],
                native_received=len(v["native_received"]),
                exact_raw_native_rejections=[
                    e
                    for e in events
                    if e["stage"] == "candidate_rejected" and e["raw_ns"] in raw
                ],
                exact_token_native_denials=[
                    e
                    for e in events
                    if e["stage"] == "replacement_denied"
                    and e.get("observation_token") == v["token"]
                ],
            )
        )
    profiles_obsolete = [e for e in events if e["stage"] == "pending_work_obsolete"]
    during_condition = [
        e
        for e in profiles_obsolete
        if any(lo <= e["wall_s"] < hi for lo, hi in no_attempt)
    ]

    def event_counts(entries, key):
        return dict(Counter(str(e.get(key)) for e in entries))

    summary = dict(
        scheduled=len(actions["actions"]),
        direction_calculations=sc["guards"]["r1_calls"],
        capture_stages=dict(Counter(e["stage"] for e in obs)),
        post_terminal_observed_quiet_hold_s=sum(hi - lo for lo, hi in no_attempt),
        distinct_obsolete_trajectory_stamps=sorted(
            {
                int(e["vbc_identity"]["trajectory_stamp_ns"])
                for e in profiles_obsolete
                if e.get("vbc_identity")
            }
        ),
        obsolete_before_generation_reasons=event_counts(profiles_obsolete, "reason"),
        obsolete_during_post_terminal_hold=len(during_condition),
        replacement_denial_reasons=event_counts(
            [e for e in events if e["stage"] == "replacement_denied"], "reason"
        ),
        recovery_reasons=event_counts(
            [e for e in events if e["stage"] == "final_vbc_recovery"], "reason"
        ),
        all_candidate_rejection_gates=event_counts(
            [e for e in events if e["stage"] == "candidate_rejected"], "reason"
        ),
        rejections_with_same_audit_tracking_margin=sum(
            bool(e.get("tracking_margin_observed_on_same_audit")) for e in events
        ),
        published_token_identity_matched_margin_rejections=sum(
            sum(
                bool(x["tracking_margin_observed_on_same_audit"])
                for x in a["exact_raw_native_rejections"]
            )
            for a in action_contexts
        ),
        action_products=actions["products"],
        **head_summary(obs, action_contexts),
    )
    if (
        sum(summary["direction_calculations_by_head"].values())
        != summary["direction_calculations"]
    ):
        raise ValueError(
            "Direction computation denominator disagrees with the benchmark scorer: "
            + tag
        )
    write(
        out / "context" / (tag + ".json"),
        dict(
            tag=tag,
            sources=actions["sources"],
            summary=summary,
            actions=action_contexts,
            events=sorted(events, key=lambda e: e["wall_s"]),
        ),
    )
    return ctx, summary


def study(root, out, phase=None):
    study = root / STUDY
    old = study / "612_round2"
    new = study / "612_round5/e1r"
    prior = study / "612_round4/d1"
    pool = ["c612" + k + "empty" + str(i) for i in (1, 2, 3) for k in "bt"]
    revised = ["c615e1rempty" + str(i) for i in (1, 2, 3)]
    holds = study / "612_round5/e3"
    if phase:
        new = study / "612_round6" / phase
        holds = study / "612_round6/e3"
        prefix = {"base": "b", "f1": "f1", "f2": "f2", "f3": "f3"}[phase]
        revised = []
        for repetition in (1, 2, 3):
            candidates = [
                p.stem
                for p in (new / "window_scores").glob(
                    "c616" + prefix + "*empty" + str(repetition) + ".json"
                )
                if read(p).get("scene") == "baseline"
            ]
            if len(candidates) != 1:
                raise ValueError(
                    "Expected one armed empty scene for "
                    + phase
                    + " repetition "
                    + str(repetition)
                    + ", observed "
                    + str(candidates)
                )
            revised.append(candidates[0])
    ctx = {}
    summary = {}
    for tag in pool + revised:
        if tag in revised:
            save_window(root, out, tag, new, new)
        ctx[tag], summary[tag] = build_context(
            root,
            old if tag in pool else new,
            out,
            tag,
            prior if tag in pool else out,
            None if tag in pool else holds,
        )
    pairs = []
    lines = []
    for older in pool:
        for final in revised:
            paired = older[-1] == final[-1]
            comparison = compare(ctx[older]["actions"], ctx[final]["actions"])
            final_score = ctx[final]
            entries = []
            for q, base in zip(comparison, ctx[older]["actions"]):
                match = normalized_context(final_score, base["wall_from_s"])
                prev = normalized_context(
                    ctx[older], base["wall_from_s"], base["valid_from_ros_ns"]
                )
                ev = dict(
                    **q,
                    baseline_wall_s=base["wall_from_s"],
                    baseline_publication_ros_ns=base["valid_from_ros_ns"],
                    baseline_target_cells=base["grid_cells"],
                    baseline_head=base["sensor"],
                    baseline_tracker=prev.get("tracker"),
                    final_at_same_elapsed_time=match,
                )
                entries.append(ev)
                lines.append(
                    dict(
                        baseline=older,
                        revised=final,
                        repeat_matched=paired,
                        baseline_ordinal=q["ordinal"],
                        baseline_token=q["token"],
                        wall_s=base["wall_from_s"],
                        baseline_cells=json.dumps(base["grid_cells"]),
                        head=base["sensor"],
                        baseline_product=base["product"],
                        baseline_tracker_state=(prev.get("tracker") or {}).get("state"),
                        pairing=q["pairing"],
                        region_matches=json.dumps(q["same_region"]),
                        action_matches=json.dumps(q["same_region_head_direction_mask"]),
                        exact_matches=json.dumps(q["same_full_command"]),
                        revised_tracker_state=(match.get("tracker") or {}).get("state"),
                        revised_owner=(match.get("tracker") or {}).get(
                            "execution_stamp_ns"
                        ),
                        revised_hold_reason=match.get("hold_reason"),
                        revised_confirmed_after_timeout_no_attempt=match.get(
                            "inside_post_timeout_hold"
                        ),
                        nearby_receipts=json.dumps(
                            match.get("blocking_receipts_in_same_250ms")
                        ),
                    )
                )
            pairs.append(
                dict(
                    baseline=older,
                    revised=final,
                    repeat_matched=paired,
                    baseline_count=len(comparison),
                    revised_count=len(final_score["actions"]),
                    old_to_new=entries,
                    new_to_old=compare(final_score["actions"], ctx[older]["actions"]),
                )
            )
    write_csv(out / "action_pairings.csv", lines)
    write(
        out / "action_pairings.json",
        dict(
            pairs=pairs,
            pairing_semantics="All 18 cross-realization pairings are retained; the six repeat-matched comparisons are flagged. Per-run token is never a cross-run identity. Same-elapsed tracker state and native rejection/cooldown nearby describe exposure, not a counterfactual cause of one absent command.",
        ),
    )
    write(out / "r1_degradation_summary.json", summary)
    windows = []
    computations = []
    issued = []
    for tag in pool + revised:
        context = read(out / "context" / (tag + ".json"))
        cohort = "old_six" if tag in pool else phase or "e1r"
        quant = summary[tag]
        windows.append(
            dict(
                tag=tag,
                cohort=cohort,
                **{
                    k: json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in quant.items()
                },
            )
        )
        for e in context["events"]:
            if e["stage"] == "local_r1_observation_direction":
                computations.append(
                    dict(
                        tag=tag,
                        cohort=cohort,
                        wall_s=e["wall_s"],
                        ros_ns=e["stamp_ns"],
                        sensor=e.get("sensor"),
                        compute_ms=e.get("compute_ms"),
                        points=json.dumps(e.get("points")),
                        generation_event_id=e.get("generation_event_id"),
                        observation_token=e.get("observation_token"),
                        source="native direction computation; without a generation or token key it cannot be assigned one individual later rejection",
                    )
                )
        for a in context["actions"]:
            issued.append(
                dict(
                    tag=tag,
                    cohort=cohort,
                    **{
                        k: json.dumps(v, sort_keys=True)
                        if isinstance(v, (dict, list))
                        else v
                        for k, v in a.items()
                    },
                )
            )
    write_csv(out / "head_and_outcome_by_window.csv", windows)
    write_csv(out / "direction_computations.csv", computations)
    write_csv(out / "issued_token_dispositions.csv", issued)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("base", "f1", "f2", "f3"))
    a = p.parse_args()
    if os.getenv("CARE_R1_DEGRADATION_AUDIT") != "true":
        p.error("Set CARE_R1_DEGRADATION_AUDIT=true for offline scoring")
    root = a.workspace.resolve()
    sys.path.insert(
        0,
        str(
            root
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    study(root, a.output.resolve(), a.stage)
