"""Group actual tracker holds by active native-block, signed verdict and measured stop receipts."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from slow_motion_attribution import messages, stream_lookup, write_csv

SWITCH = "CARE_HOLD_CAUSE_AUDIT"
GROUPS = (
    "gcdf",
    "vbc",
    "wrist_evidence",
    "state_evidence",
    "replacement_wait",
    "prefix_incompatible",
    "other",
)
D2 = ["c614d2" + scene + str(i) for scene in ("clutter", "empty") for i in (1, 2, 3)]
D4 = ["c614d4margin" + str(i) for i in (1, 2, 3)]
STUDY = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")


def read(p):
    return json.loads(p.read_bytes())


def add(events, a, b, rank, category, reason, **identity):
    if a is not None and b is not None and a < b:
        events.append(
            (
                a,
                b,
                rank,
                category,
                reason,
                tuple((k, v) for k, v in identity.items() if v is not None),
            )
        )


def class_of_verdict(v):
    if (
        v.get("wrist_evidence")
        or v.get("failure_kind") == "measured_wrist_clearance_evidence_unavailable"
    ):
        return "wrist_evidence"
    g = v.get("safety_gate", "")
    if g.startswith("gcdf"):
        return "gcdf"
    if g.startswith("vbc"):
        return "vbc"
    if g == "state_evidence":
        return "state_evidence"
    return "other"


def class_of_block(name):
    if name in ("replacement_pending", "replacement_trigger_pending"):
        return "replacement_wait"
    if name == "prefix_selection_incompatible":
        return "prefix_incompatible"
    if name.startswith("state_evidence"):
        return "state_evidence"
    if name.startswith("final_vbc"):
        return "vbc"
    return "other"


def active_intervals(score, verdicts, ros_wall, duration, start_monotonic=None):
    timeline = score["timeline"]
    events = []
    outcomes = {}
    by_raw = defaultdict(list)
    for ns, v in verdicts:
        raw = int(v.get("raw_candidate_stamp_ns") or 0)
        if raw:
            by_raw[raw].append((ns, v))
    for candidate in timeline["candidates"]:
        raw = candidate["raw_ns"]
        matches = [
            (n, v)
            for n, v in by_raw.get(raw, [])
            if v["result"] == candidate["result"]
            and (
                v.get("seq") == str(candidate["audit_tx"])
                or (
                    candidate.get("verdict_ros_s") is not None
                    and abs(n - round(candidate["verdict_ros_s"] * 1e9)) <= 30_000_000
                )
            )
        ]
        if not matches:
            continue
        seq_exact = [
            q for q in matches if q[1].get("seq") == str(candidate["audit_tx"])
        ]
        if len(seq_exact or matches) != 1:
            continue
        ns, v = (seq_exact or matches)[0]
        outcomes[candidate["audit_tx"]] = dict(
            category=class_of_verdict(v),
            raw_ns=raw,
            audit_ns=v.get("audited_trajectory_stamp_ns"),
            seq=v.get("seq"),
            gate=v["safety_gate"],
            result=v["result"],
            failure=v.get("failure_kind"),
            verdict_wall_s=ros_wall(ns),
            wrist_subreason=v.get("state_evidence_subreason"),
            plan=candidate["plan"],
            session=candidate["session"],
        )
        identified = outcomes[candidate["audit_tx"]]
        if v["result"] in ("unsafe", "timeout", "protocol_invalid"):
            cat = identified["category"]
            begin = None
            if cat in ("gcdf", "vbc"):
                begin = candidate.get(cat + "_wall_s")
            elif (
                cat == "wrist_evidence"
                and v.get("wrist_evidence")
                and start_monotonic is not None
            ):
                try:
                    wrist = json.loads(v["wrist_evidence"])
                    begin = float(wrist["check_wall_s"]) - start_monotonic
                except (KeyError, ValueError, TypeError):
                    pass
            # Only the stage whose own rejection is recorded. Earlier successful stages remain normal audit work.
            add(
                events,
                begin,
                identified["verdict_wall_s"],
                15,
                cat,
                "active_failed_stage/" + str(identified["failure"]),
                raw=raw,
                audit_tx=candidate["audit_tx"],
                audit_ns=identified["audit_ns"],
                plan=candidate["plan"],
            )
    # Map exact native blocks before generic intervals. No generic hold after a failed plan is assigned to that failure indefinitely.
    sorted_out = sorted(outcomes.values(), key=lambda v: v["verdict_wall_s"])
    outcome_s = [q["verdict_wall_s"] for q in sorted_out]
    for b in score["blocked_intervals"]:
        cat = class_of_block(b["reason"])
        last_i = bisect_right(outcome_s, b["from_wall_s"] + 0.010) - 1
        prior = sorted_out[last_i] if last_i >= 0 else None
        ids = dict(mode_epoch=b["epoch"], requested=b["requested"])
        if (
            prior
            and prior["result"] != "safe"
            and b["reason"]
            in ("state_evidence_retry_pending", "final_vbc_no_progress_blocked")
        ):
            ids.update(
                last_raw=prior["raw_ns"],
                last_audit=prior["audit_ns"],
                last_sequence=prior["seq"],
                last_subreason=prior["failure"],
            )
            if cat == "state_evidence" and prior["category"] == "wrist_evidence":
                cat = "wrist_evidence"
        add(
            events,
            b["from_wall_s"],
            b["to_wall_s"],
            12 if cat != "other" else 50,
            cat,
            "PLAN_BLOCKED/" + b["reason"],
            **ids,
        )
    for e in timeline["replacement_windows"]:
        add(
            events,
            e["from_wall_s"],
            e["to_wall_s"],
            14,
            "replacement_wait",
            e["opening_event"] + " -> " + e["closing_event"],
            replacement_window=e["window"],
        )
    for plan in timeline["plans"]:
        cause = "other"
        retry_parent = {}
        start = plan["start_wall_s"]
        if start is not None:
            i = bisect_right(outcome_s, start + 0.005) - 1
            prior = sorted_out[i] if i >= 0 else None
            if prior and prior["result"] != "safe":
                if plan["trigger"] == "state_evidence_fresh_state_retry" and prior[
                    "category"
                ] in ("wrist_evidence", "state_evidence"):
                    cause = prior["category"]
                if (
                    plan["trigger"] == "repair_final_vbc_retry"
                    and prior["category"] == "vbc"
                ):
                    cause = "vbc"
                if cause != "other":
                    retry_parent = dict(
                        previous_sequence=prior["seq"],
                        previous_raw=prior["raw_ns"],
                        previous_subreason=prior["failure"],
                    )
        add(
            events,
            plan["start_wall_s"],
            plan["finish_wall_s"],
            23 if cause != "other" else 38,
            cause,
            "local_plan/" + str(plan["trigger"]),
            plan=plan["plan"],
            raw=plan["raw_ns"],
            audit_tx=plan["audit_tx"],
            **retry_parent,
        )
    for c in timeline["candidates"]:
        identity = dict(
            raw=c["raw_ns"],
            audit_tx=c["audit_tx"],
            plan=c["plan"],
            session=c["session"],
        )
        add(
            events,
            c["offer_wall_s"],
            c["verdict_wall_s"] or c["terminal_record_wall_s"],
            40,
            "other",
            "audit_in_progress/" + str(c["gate"]),
            **identity,
        )
    plans = sorted(
        t["start_wall_s"] for t in timeline["plans"] if t["start_wall_s"] is not None
    )
    for ix, q in enumerate(sorted_out):
        if q["result"] not in ("unsafe", "protocol_invalid", "timeout"):
            continue
        a = q["verdict_wall_s"]
        # The first subsequent plan start / subsequent terminal receipt ends the evidence-attributed delay.
        # If there is an already-active overlapping plan we account its work, not the historical refusal.
        active = any(
            p["start_wall_s"] is not None
            and p["start_wall_s"] <= a
            and (p["finish_wall_s"] is None or a < p["finish_wall_s"])
            for p in timeline["plans"]
        )
        if active:
            continue
        end = duration
        k = bisect_right(plans, a)
        if k < len(plans):
            end = min(end, plans[k])
        if ix + 1 < len(sorted_out):
            end = min(end, sorted_out[ix + 1]["verdict_wall_s"])
        add(
            events,
            a,
            end,
            25,
            q["category"],
            "after_terminal_until_next_attempt/" + str(q["failure"]),
            **{k: v for k, v in q.items() if k not in ("category",)},
        )
    return events, outcomes


def fold(labels, edges, holds):
    den = float(np.sum(np.diff(edges)[holds]))
    rows = []
    for i, label in enumerate(labels):
        if not holds[i]:
            continue
        if rows and rows[-1]["category"] == label and rows[-1]["last_bin"] == i - 1:
            rows[-1].update(last_bin=i, end_wall_s=float(edges[i + 1]))
        else:
            rows.append(
                dict(
                    category=label,
                    first_bin=i,
                    last_bin=i,
                    start_wall_s=float(edges[i]),
                    end_wall_s=float(edges[i + 1]),
                )
            )
    by = {}
    for g in GROUPS:
        lengths = [
            q["end_wall_s"] - q["start_wall_s"] for q in rows if q["category"] == g
        ]
        by[g] = dict(
            hold_s=sum(lengths),
            episodes=len(lengths),
            longest_s=max(lengths, default=0),
            share=sum(lengths) / den if den else None,
        )
    if abs(sum(v["hold_s"] for v in by.values()) - den) > 1e-7:
        raise ValueError("Hold allocation must sum to observed hold time")
    return den, by, rows


def audit(workspace, evaluation, out, tag):
    from audit_original_window_time import clock_anchors, joint_samples

    case = evaluation / "window_inputs" / tag
    archive = next((case / "baseline/fixed/runtime").glob("*RESULT*.zip"))
    score = read(evaluation / "window_scores" / (tag + ".json"))
    trace = (
        case
        / "baseline/fixed/runtime/outputs/cdf_model_ab"
        / (tag + "_observation.jsonl")
    )
    rec = read(case / "baseline/runs" / (tag + ".json"))
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != rec["result"]["archive_sha256"]
    ):
        raise ValueError(tag + " archive differs from its armed run manifest")
    with ZipFile(archive) as z:
        bounds = json.loads(z.read("run/goal_stop_status.json"))["benchmark_window"]
        duration = bounds["end_monotonic_s"] - bounds["start_monotonic_s"]
        start = bounds["start_ros_s"]
        obs = [
            e
            for e in (json.loads(line) for line in trace.read_text().splitlines())
            if bounds["start_monotonic_s"]
            <= e["monotonic_s"]
            <= bounds["end_monotonic_s"]
            and start <= e["ros_s"] <= bounds["end_ros_s"]
        ]
        anchors, _ = clock_anchors(z, obs, bounds)
        joints = joint_samples(z)
        tr = sorted(
            (
                int(v["sample_ros_ns"]) * 1e-9,
                v["source"],
                v.get("execution_state", ""),
                int(v["execution_stamp_ns"]),
            )
            for _, v in messages(z, "tracker_summary")
        )
        stops = list(messages(z, "execution_vbc_stop_request"))
        tracking_stops = []
        if rec["actual_environment"].get("CARE_TRACKING_SAFETY_MARGIN") == "true":
            from score_tracking_stops import tracker_events

            tracking_stops = tracker_events(
                z.read("logs/low_level_tracker.log").decode(errors="replace")
            )
        verdicts = list(messages(z, "verification_outcome"))
    edges = np.linspace(0, duration, int(np.ceil(duration / 0.01)) + 1)
    wall = (edges[:-1] + edges[1:]) / 2
    redges = start + np.interp(edges, anchors[:, 0], anchors[:, 1])
    ros = (redges[:-1] + redges[1:]) / 2

    def ros_wall(ns):
        return float(np.interp(ns * 1e-9 - start, anchors[:, 1], anchors[:, 0]))

    ix, ok = stream_lookup(np.array([q[0] for q in tr]), ros)
    states = [tr[i] for i in ix]
    hold = np.array([v[1].endswith("_hold") or v[2] == "HOLD" for v in states]) & ok
    speed = np.max(
        np.abs([np.interp(ros, joints[:, 0], col) for col in joints[:, 8:15].T]), axis=0
    )
    quiet = hold & (speed <= 0.01)
    events, outcomes = active_intervals(
        score, verdicts, ros_wall, duration, bounds["start_monotonic_s"]
    )
    stops_by_execution = defaultdict(list)
    for n, v in stops:
        stops_by_execution[int(v["execution_stamp_ns"])].append(
            (ros_wall(n), n, "vbc", "signed_owner_execution_vbc_stop")
        )
    for s in tracking_stops:
        n = s["stamp_ns"]
        category = (
            "other" if s["reason"] in ("occupied", "unknown") else "state_evidence"
        )
        stops_by_execution[s["execution_stamp_ns"]].append(
            (ros_wall(n), n, category, "tracker_tracking_brake_sweep/" + s["reason"])
        )
    first_accepted = min(
        (
            v["tracker_accept_wall_s"]
            for v in score["timeline"]["trajectories"]
            if v["tracker_accept_wall_s"] is not None
        ),
        default=duration,
    )
    labels = []
    reasons = []
    alternatives = []
    for i, t in enumerate(wall):
        if not hold[i]:
            labels.append(None)
            reasons.append(None)
            alternatives.append(None)
            continue
        _, source, state, owner = states[i]
        actual = [q for q in events if q[0] <= t < q[1]]
        for st, n, category, stop_reason in sorted(stops_by_execution.get(owner, [])):
            if st <= t and source in (
                "stopped_safety_hold",
                "stopping_hold",
                "external_vbc_hold",
            ):
                add(
                    actual,
                    st,
                    duration,
                    0,
                    category,
                    stop_reason,
                    execution_stamp_ns=owner,
                    stop_receipt_ns=n,
                )
                break
        if source == "external_vbc_hold":
            add(
                actual,
                t,
                t + 1,
                2,
                "vbc",
                "tracker_external_vbc_hold",
                execution_stamp_ns=owner,
            )
        if not actual:
            detail = (
                "startup_before_first_accept"
                if t < first_accepted
                else "no_attributable_pending_or_terminal_receipt"
            )
            add(actual, t, t + 1, 99, "other", detail, execution_stamp_ns=owner)
        actual.sort(key=lambda q: (q[2], -q[0], q[3], q[4]))
        picked = actual[0]
        labels.append(picked[3])
        reasons.append((picked[4], picked[5]))
        alternatives.append(sorted(set(a[3] + "/" + a[4] for a in actual[1:])))
    samples = []
    for i in np.flatnonzero(hold):
        q = (
            states[i][1],
            states[i][2],
            states[i][3],
            labels[i],
            reasons[i],
            tuple(alternatives[i]),
            bool(quiet[i]),
        )
        if samples and samples[-1]["_key"] == q and samples[-1]["last_bin"] == i - 1:
            samples[-1].update(
                last_bin=int(i),
                to_wall_s=float(edges[i + 1]),
                to_ros_ns=round(redges[i + 1] * 1e9),
            )
        else:
            samples.append(
                dict(
                    _key=q,
                    tag=tag,
                    from_wall_s=float(edges[i]),
                    to_wall_s=float(edges[i + 1]),
                    from_ros_ns=round(redges[i] * 1e9),
                    to_ros_ns=round(redges[i + 1] * 1e9),
                    first_bin=int(i),
                    last_bin=int(i),
                    tracker_source=q[0],
                    tracker_state=q[1],
                    execution_stamp_ns=q[2],
                    category=q[3],
                    reason=q[4][0],
                    identity=dict(q[4][1]),
                    simultaneous=list(q[5]),
                    measured_near_static=q[6],
                )
            )
    for s in samples:
        del s["_key"]
    groups = {}
    for name, subset in (
        ("all_tracker_hold", hold),
        ("near_static_tracker_hold", quiet),
    ):
        den, by, runs = fold(labels, edges, subset)
        detail = {}
        for g in GROUPS:
            if not den or by[g]["share"] <= 0.4:
                continue
            chains = sorted(
                [q for q in runs if q["category"] == g],
                key=lambda q: q["start_wall_s"] - q["end_wall_s"],
            )
            detail[g] = []
            for block in chains[:10]:
                witness = [
                    s
                    for s in samples
                    if s["last_bin"] >= block["first_bin"]
                    and s["first_bin"] <= block["last_bin"]
                ]
                ids = {
                    k: sorted(
                        {str(v[k]) for v in [x["identity"] for x in witness] if k in v}
                    )
                    for k in (
                        "plan",
                        "audit_tx",
                        "raw",
                        "seq",
                        "raw_ns",
                        "audit_ns",
                        "stop_receipt_ns",
                        "replacement_window",
                        "mode_epoch",
                    )
                }
                detail[g].append(
                    dict(
                        **block,
                        duration_s=block["end_wall_s"] - block["start_wall_s"],
                        execution_stamps=sorted(
                            {x["execution_stamp_ns"] for x in witness}
                        ),
                        identities={k: v for k, v in ids.items() if v},
                        reasons=dict(Counter(x["reason"] for x in witness)),
                        source_segments=[
                            samples.index(witness[0]),
                            samples.index(witness[-1]),
                        ],
                    )
                )
        groups[name] = dict(total_hold_s=den, by_cause=by, more_than_40_percent=detail)
    if (evaluation / (tag + "_categories.json")).exists():
        old = read(evaluation / (tag + "_categories.json"))["hold_s"]
        if abs(old - groups["near_static_tracker_hold"]["total_hold_s"]) > 1e-8:
            raise ValueError(tag + " M2 hold denominator changed")
    weights = np.diff(edges)
    result = dict(
        tag=tag,
        scene=rec["configuration"],
        archive_sha256=rec["result"]["archive_sha256"],
        source_archive=str(archive),
        tracking_stop_receipts_in_window=sum(
            bounds["start_ros_ns"] <= s["stamp_ns"] <= bounds["end_ros_ns"]
            for s in tracking_stops
        ),
        window_wall_s=duration,
        window_start_ros_ns=bounds["start_ros_ns"],
        window_coverage_s=dict(
            hold=float(weights[hold].sum()),
            other_tracker_states=float(weights[ok & ~hold].sum()),
            missing_or_stale_tracker=float(weights[~ok].sum()),
        ),
        source_grid_wall_s=0.01,
        groups=groups,
        all_hold_slices=samples,
        matched_native_verdicts=outcomes,
        raw_non_safe_receipts_in_window=sum(
            v.get("result") != "safe"
            and bounds["start_ros_ns"] <= ns <= bounds["end_ros_ns"]
            for ns, v in verdicts
        ),
        unjoined_non_safe_native_seqs=[
            v.get("seq")
            for ns, v in verdicts
            if bounds["start_ros_ns"] <= ns <= bounds["end_ros_ns"]
            and v.get("result") != "safe"
            and str(v.get("seq")) not in {str(c["seq"]) for c in outcomes.values()}
        ],
    )
    p = out / "windows"
    p.mkdir(parents=True, exist_ok=True)
    (p / (tag + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def stage_name(tag):
    if tag in D2:
        return "D2"
    if tag in D4:
        return "D4_final_reference"
    if tag.startswith("c615e1r"):
        return "E1_revised"
    if tag.startswith("c615e1"):
        return "E1"
    if tag.startswith("c615e4"):
        return "E4"
    for prefix, phase in (
        ("c616b", "F0_baseline"),
        ("c616f1", "F1"),
        ("c616f2", "F2"),
        ("c616f3", "F3"),
    ):
        if tag.startswith(prefix):
            return phase
    return "other_configuration"


def group_reports(directory):
    runs = defaultdict(list)
    for p in sorted((directory / "windows").glob("*.json")):
        r = read(p)
        runs[(stage_name(r["tag"]), r["scene"])].append(r)
    overview = []
    summaries = []
    reason_s = defaultdict(float)
    top = []
    for (stage, scene), data in runs.items():
        for scope in ("all_tracker_hold", "near_static_tracker_hold"):
            base = dict(stage=stage, scene=scene, denominator=scope, windows=len(data))
            totals = [r["groups"][scope]["total_hold_s"] for r in data]
            for cat in GROUPS:
                v = [r["groups"][scope]["by_cause"][cat] for r in data]
                seconds = np.array([x["hold_s"] for x in v])
                med = np.percentile(seconds, [0, 50, 100])
                share = float(seconds.sum() / sum(totals)) if sum(totals) else None
                summaries.append(
                    dict(
                        **base,
                        cause=cat,
                        total_hold_all_windows_s=sum(totals),
                        cause_total_s=seconds.sum(),
                        cause_share_of_held_s=share,
                        episodes=sum(q["episodes"] for q in v),
                        longest_s=max(q["longest_s"] for q in v),
                        median_s=med[1],
                        min_s=med[0],
                        max_s=med[2],
                    )
                )
                if share is None or share <= 0.4:
                    continue
                candidates = []
                for r in data:
                    spans = []
                    for i, q in enumerate(r["all_hold_slices"]):
                        if q["category"] != cat or (
                            scope == "near_static_tracker_hold"
                            and not q["measured_near_static"]
                        ):
                            continue
                        if (
                            not spans
                            or abs(spans[-1][-1][1]["to_wall_s"] - q["from_wall_s"])
                            > 1e-9
                        ):
                            spans.append([])
                        spans[-1].append((i, q))
                    for span in spans:
                        first, last = span[0][1], span[-1][1]
                        candidates.append(
                            dict(
                                **base,
                                tag=r["tag"],
                                cause=cat,
                                duration_s=last["to_wall_s"] - first["from_wall_s"],
                                from_wall_s=first["from_wall_s"],
                                to_wall_s=last["to_wall_s"],
                                first_slice=span[0][0],
                                last_slice=span[-1][0],
                                verified_execution_stamps=json.dumps(
                                    sorted(
                                        {
                                            q["execution_stamp_ns"]
                                            for _, q in span
                                            if q["execution_stamp_ns"]
                                        }
                                    )
                                ),
                                reason_path=json.dumps(
                                    list(dict.fromkeys(q["reason"] for _, q in span))
                                ),
                                evidence_ids=json.dumps(
                                    list(
                                        {
                                            json.dumps(
                                                q["identity"], sort_keys=True
                                            ): q["identity"]
                                            for _, q in span
                                        }.values()
                                    )
                                ),
                            )
                        )
                top.extend(sorted(candidates, key=lambda q: -q["duration_s"])[:10])
            for r in data:
                hits = r["all_hold_slices"]
                for q in hits:
                    if (
                        scope == "near_static_tracker_hold"
                        and not q["measured_near_static"]
                    ):
                        continue
                    reason_s[stage, scene, scope, q["category"], q["reason"]] += (
                        q["to_wall_s"] - q["from_wall_s"]
                    )
            overview.append(
                dict(
                    **base,
                    total_wall_s=sum(r["window_wall_s"] for r in data),
                    hold_total_s=sum(totals),
                    hold_median_s=float(np.median(totals)),
                    hold_min_s=min(totals),
                    hold_max_s=max(totals),
                )
            )
    write_csv(directory / "hold_by_scene.csv", summaries)
    write_csv(directory / "dominant_scene_chains.csv", top)
    write_csv(
        directory / "hold_stage_reason_seconds.csv",
        [
            dict(
                stage=k[0],
                scene=k[1],
                scope=k[2],
                category=k[3],
                reason=k[4],
                seconds=v,
            )
            for k, v in reason_s.items()
        ],
    )
    write_csv(directory / "window_coverage_by_scene.csv", overview)
    lines = [
        "# 按原生回执拆解保持时间",
        "",
        "每个窗口按约 10 ms 墙钟分箱，沿实际记录的时钟转换到 ROS 时刻。以 tracker 最新且不超过 50 ms 的状态识别保持，另报其中实测所有关节速度 ≤0.01 rad/s 的保持时间。所有保持、其余状态和缺跟踪记录的时间之和等于原窗口时长。各原因互斥；逐段重叠记录另存。",
        "",
        "| 阶段 | 场景 | 窗数 | 全保持中位 [范围] s | 近静止保持中位 [范围] s | 近静止保持主要原因（合并时间占比） |",
        "|---|---|---:|---:|---:|---|",
    ]
    for stage, scene in runs:
        view = [q for q in overview if q["stage"] == stage and q["scene"] == scene]
        rank = sorted(
            [
                q
                for q in summaries
                if q["stage"] == stage
                and q["scene"] == scene
                and q["denominator"] == "near_static_tracker_hold"
            ],
            key=lambda q: -q["cause_total_s"],
        )

        def text(v):
            return f"{v['hold_median_s']:.2f} [{v['hold_min_s']:.2f}, {v['hold_max_s']:.2f}]"

        lines.append(
            f"| {stage} | {scene} | {view[0]['windows']} | {text(view[0])} | {text(view[1])} | "
            + ", ".join(
                f"{a['cause']} {a['cause_share_of_held_s']:.1%}" for a in rank[:3]
            )
            + " |"
        )
    lines += [
        "",
        "每个窗和每类的秒数、连续次数、最长时长见 hold_causes.csv。hold_intervals.csv 保留 execution、原始候选、计划/审核编号、优先原因及同时发生的步骤。dominant_scene_chains.csv 对超过40%的组别给出最多10个最长的来源链，dominant_causal_chains.csv 按单窗给出相同口径。窗口缺少原生事件或起点承接时标的区间计入 other，并在 hold_stage_reason_seconds.csv 细分已确认的正常规划、审核、初始等待及无法识别部分。",
        "",
        "优先采用实际下发且执行身份吻合的 VBC STOP 或 tracker 明示的外部 VBC 保持，再采用原生 PLAN_BLOCKED、替代授权/等待窗口、返回拒绝的审核阶段及带父项的重试。回执后只向前延续到下一次有记录的尝试。已经重开普通规划或在审成功候选时不把这段运行时间一概算作旧拒绝。以 wrist_evidence 的实际回执识别腕部失败，其余 state_evidence 单列。没有一一对应观测的重叠不能证明反事实去掉某阶段就能节省相同时间。",
    ]
    (directory / "hold_causes.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--evaluation",
        type=Path,
        help="Retained window_inputs, P0 window_scores and optional D2 M2 products",
    )
    p.add_argument("tags", nargs="*")
    args = p.parse_args()
    if os.getenv(SWITCH) != "true":
        p.error("Enable " + SWITCH + "=true for offline hold accounting")
    workspace = args.workspace.resolve()
    root = workspace / STUDY / "612_round4"
    sys.path.insert(
        0,
        str(
            workspace
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for tag in args.tags or D2 + D4:
        study = args.evaluation or (root / "d2" if tag in D2 else root / "d4")
        result = audit(workspace, study, directory, tag)
        print(
            tag,
            round(result["groups"]["all_tracker_hold"]["total_hold_s"], 3),
            flush=True,
        )
    summary = []
    episodes = []
    top = []
    for pth in sorted((directory / "windows").glob("*.json")):
        r = read(pth)
        base = dict(tag=r["tag"], scene=r["scene"])
        episodes.extend(
            dict(
                x,
                identity=json.dumps(x["identity"]),
                simultaneous=json.dumps(x["simultaneous"]),
            )
            for x in r["all_hold_slices"]
        )
        for scope, g in r["groups"].items():
            for c, quant in g["by_cause"].items():
                summary.append(
                    dict(
                        **base,
                        denominator=scope,
                        total_hold_s=g["total_hold_s"],
                        cause=c,
                        **quant,
                    )
                )
            for c, chains in g["more_than_40_percent"].items():
                top.extend(
                    dict(
                        **base,
                        denominator=scope,
                        cause=c,
                        **{
                            k: json.dumps(v) if isinstance(v, (dict, list)) else v
                            for k, v in q.items()
                        },
                    )
                    for q in chains
                )
    write_csv(directory / "hold_causes.csv", summary)
    write_csv(directory / "hold_intervals.csv", episodes)
    write_csv(directory / "dominant_causal_chains.csv", top)
    group_reports(directory)


if __name__ == "__main__":
    main()
