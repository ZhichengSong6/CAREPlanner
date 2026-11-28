"""Allocate actual missed-handoff wall intervals using successor IDs and measured work intervals."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import json
import os
from pathlib import Path
from zipfile import ZipFile

from attribute_envelope_evidence import ros_fields


from observation_gain import STUDY, read, sha, write

SWITCH = "CARE_HANDOFF_CAUSE_AUDIT"
BASE = [f"c612{group}clutter{i}" for group in "bt" for i in (1, 2, 3)]
FINAL = [f"c613sclutter{i}" for i in (1, 2, 3)]


def window_data(workspace, tag):
    paths = [workspace / STUDY / d for d in ["612_round3", "612_round2"]]
    study = next(d for d in paths if (d / "window_scores" / (tag + ".json")).is_file())
    return study, read(study / "window_scores" / (tag + ".json"))


def interval(l, a, b, name, evidence, priority):
    if a is not None and b is not None and b > a:
        l.append((a, b, priority, name, evidence))


def split_gap(a, b, intervals):
    """Priority: direct successor > explicitly recorded pending block > other measured work."""
    bounded = [
        (max(a, s), min(b, e), priority, name, ids)
        for s, e, priority, name, ids in intervals
        if s < b and e > a
    ]
    edges = sorted({a, b} | {t for s, e, _, _, _ in bounded for t in (s, e)})
    result = []
    for start, end in zip(edges, edges[1:]):
        active = sorted(
            (p, n, str(ids)) for s, e, p, n, ids in bounded if s < end and e > start
        )
        primary = active[0][1] if active else "unresolved_between_recorded_stages"
        witness = active[0][2] if active else ""
        result.append(
            dict(
                from_wall_s=start,
                to_wall_s=end,
                duration_wall_s=end - start,
                cause=primary,
                evidence=witness,
                simultaneous=[f"{n}/{ids}" for _, n, ids in active[1:]],
            )
        )
    return result


def stage_intervals(src):
    t = src["timeline"]
    other = []
    for p in t["plans"]:
        name = "other_plan_" + str(p["outcome"])
        interval(
            other,
            p["start_wall_s"],
            p["finish_wall_s"],
            name,
            f"plan={p['plan']},trigger={p['trigger']}",
            35,
        )
    for c in t["candidates"]:
        if c["result"] == "safe":
            continue
        interval(
            other,
            c["offer_wall_s"],
            c["verdict_wall_s"] or c["terminal_record_wall_s"],
            f"audited_other_{c['result']}_{c['gate'] or c['last_stage']}",
            f"audit={c['audit_tx']},plan={c['plan']}",
            22,
        )
    for block in src["blocked_intervals"]:
        # The native timer also covers busy-state bookkeeping when a request is already
        # running. Treat this below direct observations of the actual non-successor work.
        confirmed = block["reason"] != "running_plan"
        interval(
            other,
            block["from_wall_s"],
            block["to_wall_s"],
            ("planner_blocked_" if confirmed else "running_unidentified_")
            + block["reason"],
            f"epoch={block['epoch']},requested={block['requested']}",
            20 if confirmed else 39,
        )
    for w in t["replacement_windows"]:
        interval(
            other,
            w["from_wall_s"],
            w["to_wall_s"],
            "replacement_wait_active",
            f"window={w['window']},open={w['opening_event']},close={w['closing_event']}",
            37,
        )
    for s in t["episodes"]:
        if s["state_evidence_timeout"] or s["unsafe_to_next_safe"]:
            interval(
                other,
                s["wall_from_s"],
                s["wall_to_s"],
                "after_audit_rejection_observed"
                if not s["state_evidence_timeout"]
                else "after_state_timeout_observed",
                f"audit={s['latest_unsafe_tx']},track={s['track_seq']}",
                41,
            )
    return other


def direct_intervals(tr, candidate):
    intervals = []
    ids = f"plan={tr['next_plan']},audit={tr['next_audit_tx']},execution={tr['next_exec_ns']}"
    interval(
        intervals,
        tr["next_plan_start_wall_s"],
        tr["next_plan_finish_wall_s"],
        "successor_local_plan",
        ids,
        3,
    )
    interval(
        intervals,
        tr["next_plan_finish_wall_s"],
        tr["next_audit_offer_wall_s"],
        "successor_candidate_to_offer",
        ids,
        7,
    )
    if candidate:
        stages = [
            ("offer", "received", "successor_audit_transport"),
            ("received", "gcdf", "successor_audit_queue_to_gcdf"),
            ("gcdf", "vbc", "successor_gcdf_to_vbc"),
            ("vbc", "verdict", "successor_vbc_to_verdict"),
        ]
        for a, b, n in stages:
            interval(
                intervals, candidate[a + "_wall_s"], candidate[b + "_wall_s"], n, ids, 4
            )
    interval(
        intervals,
        tr["next_audit_offer_wall_s"],
        tr["next_audit_end_wall_s"],
        "successor_audit_unsplit",
        ids,
        9,
    )
    # The verdict *receipt* can follow the actual signed command and tracker.
    # Position this phase only between actual publication and actual tracker acceptance.
    interval(
        intervals,
        tr["next_commit_wall_s"],
        tr["next_tracker_accept_wall_s"],
        "successor_commit_to_tracker",
        ids,
        2,
    )
    interval(
        intervals,
        tr["next_audit_end_wall_s"],
        tr["next_commit_wall_s"],
        "successor_verdict_to_publish",
        ids,
        6,
    )
    return intervals


def overlay_seconds(intervals, a, b):
    edges = sorted((max(a, x), min(b, y)) for x, y in intervals if x < b and y > a)
    total = 0.0
    previous = a
    for s, e in edges:
        total += max(0.0, e - max(s, previous))
        previous = max(previous, e)
    return total


def c2_c3_evidence(t):
    model = []
    application = []
    cooldown = []
    built = {}
    for e in t["replacement_events"]:
        data = json.loads(e["evidence"])
        time = e["wall_s"]
        rid = str(e["request_id"])
        if e["event"] == "joint_candidate_built":
            built[rid] = time
        is_terminal = e["event"].startswith("geometry_rejected:") or e["event"] in (
            "applied_requires_existing_gates",
            "stale_measured_state",
            "generation_error",
            "contract_error",
            "direction_no_progress",
            "no_geometry_candidate",
        )
        if is_terminal and rid in built and time >= built[rid]:
            application.append((built.pop(rid), time))
        if (
            is_terminal
            and data.get("model_compute_wall_s") is not None
            and data.get("generation_started_wall") is not None
        ):
            generation_start = time - (
                data["monotonic_s"] - data["generation_started_wall"]
            )
            model.append(
                (generation_start, generation_start + data["model_compute_wall_s"])
            )
        if (
            e["event"] == "reservation_denied"
            and data.get("denial_reason") == "invalid_generation_cooldown"
        ):
            cooldown.append((time, rid))
    return model, application, cooldown


def analyze(src):
    t = src["timeline"]
    guards = src["metrics"]
    by_req = {r["req"]: r for r in t["requests"]}
    by_tx = {r["audit_tx"]: r for r in t["candidates"]}
    signed = {int(r["execution_stamp_ns"]): r for r in src["signed_segments"]}
    other = stage_intervals(src)
    model, application, cooldown = c2_c3_evidence(t)
    rows = []
    seconds = Counter()
    counts = Counter()
    children = [r for r in t["trajectories"] if r["next_in_window"]]
    for tr in children:
        if tr["next_tracker_accept_ros_s"] <= tr["brake_ros_s"] + 1e-7:
            continue
        s, e = tr["brake_wall_s"], tr["next_tracker_accept_wall_s"]
        if e < s:
            raise ValueError("Clock mapping reversed a missed handoff")
        req = by_req.get(tr["req"], {})
        c = by_tx.get(tr["next_audit_tx"])
        exec_id = int(tr["exec_ns"])
        signed_row = signed.get(exec_id)
        if (
            signed_row
            and abs(float(signed_row["brake_start_s"]) - tr["prefix_ros_s"]) > 2e-6
        ):
            raise ValueError(
                f"Signed brake time differs from reconstructed tracker boundary {exec_id}"
            )
        if c and c["exec_ns"] != tr["next_exec_ns"]:
            raise ValueError(
                "Neighboring candidate does not match the actual successor"
            )
        slices = split_gap(s, e, direct_intervals(tr, c) + other)
        parts = Counter()
        for item in slices:
            parts[item["cause"]] += item["duration_wall_s"]
        if abs(sum(parts.values()) - (e - s)) > 1e-8:
            raise ValueError("Non-exhaustive partition")
        seconds.update(parts)
        counts.update(parts.keys())
        rejected = [
            dict(
                audit_tx=d["audit_tx"],
                plan=d["plan"],
                gate=d["gate"],
                result=d["result"],
                at_wall_s=d["verdict_wall_s"],
            )
            for d in t["candidates"]
            if d["result"] in ("timeout", "unsafe")
            and d["verdict_wall_s"] is not None
            and s <= d["verdict_wall_s"] < e
        ]
        superseded = [
            dict(plan=p["plan"], trigger=p["trigger"], outcome=p["outcome"])
            for p in t["plans"]
            if p["outcome"] == "cancelled"
            and p["finish_wall_s"] is not None
            and s <= p["finish_wall_s"] < e
        ]
        rows.append(
            dict(
                tag=src["tag"],
                track_seq=tr["track_seq"],
                execution_stamp_ns=exec_id,
                next_execution_stamp_ns=tr["next_exec_ns"],
                prefix_source="P0_signed_execution_stamp"
                if signed_row
                else "certified_duration_plus_tracker_start_and_phase_pauses",
                tracker_accept_ros_s=tr["tracker_accept_ros_s"],
                brake_ros_s=tr["brake_ros_s"],
                next_tracker_ros_s=tr["next_tracker_accept_ros_s"],
                brake_wall_s=s,
                next_tracker_wall_s=e,
                gap_wall_s=e - s,
                gap_ros_s=tr["next_tracker_accept_ros_s"] - tr["brake_ros_s"],
                request_id=tr["req"],
                request_disposition=tr["req_disposition"],
                request_wall_s=tr["req_wall_s"],
                request_lead_to_brake_ros_s=req.get("lead_to_brake_ros_s"),
                request_own_plan=req.get("own_plan"),
                busy_incumbent_plan=req.get("inc_plan"),
                request_own_supplied_next=tr["req_own_is_next"],
                next_plan=tr["next_plan"],
                next_trigger=tr["next_trigger"],
                next_audit=tr["next_audit_tx"],
                rejections=rejected,
                cancelled_plans=superseded,
                c3_cooldown_denied_ids=[rid for x, rid in cooldown if s <= x < e],
                c2_model_measured_overlap_s=overlay_seconds(model, s, e),
                c2_after_built_measured_overlap_s=overlay_seconds(application, s, e),
                replacement_active_overlap_s=overlay_seconds(
                    [
                        (x["from_wall_s"], x["to_wall_s"])
                        for x in t["replacement_windows"]
                    ],
                    s,
                    e,
                ),
                causes_wall_s=dict(parts),
                slices=slices,
            )
        )
    if (
        len(children) != guards["M1_eligible"]
        or len(rows) != len(children) - guards["M1_on_time"]
    ):
        raise ValueError("Mismatch with archived release metric")
    return dict(
        tag=src["tag"],
        eligible=len(children),
        on_time=guards["M1_on_time"],
        fraction=guards["M1_on_time_fraction"],
        missed=len(rows),
        late_wall_s=sum(seconds.values()),
        cause_s=dict(seconds),
        cause_segment_counts=dict(counts),
        segments=rows,
        measured_model_overlap_s=sum(r["c2_model_measured_overlap_s"] for r in rows)
        if model
        else None,
        measured_after_built_overlap_s=sum(
            r["c2_after_built_measured_overlap_s"] for r in rows
        )
        if application
        else None,
        raw_cooldown_denials=len(cooldown),
        cooldown_denials_inside_misses=sum(
            len(r["c3_cooldown_denied_ids"]) for r in rows
        ),
        cancelled_plans_in_misses=sum(len(r["cancelled_plans"]) for r in rows),
        audit_rejections_in_misses=sum(len(r["rejections"]) for r in rows),
    )


def grant_interruption_witnesses(case, tag, segments, plans):
    rec = read(case / "baseline/runs" / (tag + ".json"))
    window = rec["result"]["benchmark_window"]
    archive = next((case / "baseline/fixed/runtime").glob("*RESULT*.zip"))
    if sha(archive.read_bytes()) != rec["result"]["archive_sha256"]:
        raise ValueError("Native grant receipts and original run archive differ")
    with ZipFile(archive) as z:
        summaries = list(ros_fields(z, "local_planner_summary"))
        grants = list(ros_fields(z, "candidate_replacement_grant"))
    times = [ns for ns, _ in summaries]
    if times != sorted(times):
        raise ValueError("Native summary subscriptions out of time order")
    rows = []
    plan_by_id = {str(p["plan"]): p for p in plans}

    def fields(i):
        if i < 0 or i >= len(summaries):
            return None
        ns, d = summaries[i]
        return dict(
            receipt_ns=ns,
            event=d.get("event"),
            plan=d.get("plan_seq"),
            running=d.get("running"),
            blocked_request=d.get("plan_block_requested"),
        )

    for recv, g in grants:
        if g["granted"] != "1":
            continue
        if g.get("lease_timing") != "wall_v2":
            raise ValueError("Unavailable native grant clock for this lease format")
        ns = int(g["deadline_ns"]) - 10_000_000_000
        if not window["start_ros_ns"] <= ns <= window["end_ros_ns"]:
            continue
        i = bisect_left(times, ns)
        prior = fields(i - 1)
        relevant = [
            s
            for s in segments
            if s["brake_ros_s"] <= ns * 1e-9 < s["next_tracker_ros_s"]
        ]
        following = fields(i)
        prior_plan = plan_by_id.get(prior["plan"], {}) if prior else {}
        owner = next(
            (
                s
                for s in segments
                if s["tracker_accept_ros_s"] <= ns * 1e-9 < s["next_tracker_ros_s"]
            ),
            None,
        )
        observed_invalidation = bool(
            prior
            and following
            and prior["running"] == "1"
            and following["running"] == "0"
            and int(following["plan"]) == int(prior["plan"]) + 1
            and prior_plan.get("outcome") == "no_raw_candidate"
            and prior_plan["raw_ns"] is None
        )
        if owner:
            owner.setdefault("grants_while_original_segment_current", []).append(
                dict(
                    request_id=g["request_id"],
                    prior_plan=prior_plan.get("plan"),
                    invalidation_witness=observed_invalidation,
                    before_brake=ns * 1e-9 < owner["brake_ros_s"],
                )
            )
        rows.append(
            dict(
                request_id=g["request_id"],
                native_grant_ros_ns=ns,
                grant_receipt_ros_ns=recv,
                query_stamp_ns=g["query_stamp_ns"],
                mode_epoch=g["mode_epoch"],
                prior_native_summary=prior,
                next_native_summary=following,
                confirmed_native_running_to_new_seq_without_candidate=observed_invalidation,
                prior_plan_raw=prior_plan.get("raw_ns"),
                prior_plan_outcome=prior_plan.get("outcome"),
                active_late_segment=owner["track_seq"] if owner else None,
                active_late_segment_brake_ros_s=owner["brake_ros_s"] if owner else None,
                last_pregrant_running=prior["running"] if prior else None,
                prior_summary_age_ros_s=(ns - prior["receipt_ns"]) * 1e-9
                if prior
                else None,
                in_missed_track_seq=[s["track_seq"] for s in relevant],
            )
        )
    return rows


def save(workspace, out):
    all_rows = []
    table = []
    groups = {}
    for tag in BASE + FINAL:
        study, src = window_data(workspace, tag)
        result = analyze(src)
        score_path = study / "window_scores" / (tag + ".json")
        result["sources"] = dict(
            score=str(score_path),
            score_sha256=sha(score_path.read_bytes()),
            archive_sha256=read(
                study / "window_inputs" / tag / "baseline/runs" / (tag + ".json")
            )["result"]["archive_sha256"],
        )
        result["native_grant_witnesses"] = grant_interruption_witnesses(
            study / "window_inputs" / tag,
            tag,
            result["segments"],
            src["timeline"]["plans"],
        )
        for r in result["segments"]:
            r.setdefault("grants_while_original_segment_current", [])
        write(out / "m1_windows" / (tag + ".json"), result)
        all_rows.extend(
            {k: v for k, v in r.items() if k != "slices"} for r in result["segments"]
        )
        table.extend(
            dict(
                tag=tag,
                cause=k,
                missed_segments=result["cause_segment_counts"][k],
                wall_s=v,
            )
            for k, v in result["cause_s"].items()
        )
        groups[tag] = {k: v for k, v in result.items() if k != "segments"}
    for name, data in [
        ("m1_missed_segments.csv", all_rows),
        ("m1_cause_seconds.csv", table),
    ]:
        with (out / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    write(
        out / "m1_groups.json",
        dict(
            baselines=BASE,
            final=FINAL,
            runs=groups,
            semantics="Every signed in-window successor is counted. Durations cover the observed gap from brake onset through the actual tracker receipt, including deceleration and motion. Actual successor intervals take precedence. Explicit pending reason, other verification/plan service and temporal replacement/rejection windows are identified at their available level of evidence. Denied cooldown receipts are instantaneous and do not establish an exclusively blocked duration. Construction/model overlaps are non-additive, measured diagnostics. Missing work remains unresolved.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get(SWITCH) != "true":
        p.error("Enable " + SWITCH + "=true for this offline audit")
    save(args.workspace, args.output)
