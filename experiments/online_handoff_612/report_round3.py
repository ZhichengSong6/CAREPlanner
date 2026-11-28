"""Produce case014 per-window results, causal timelines and release decisions from signed run reports."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import median

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from retain_round2 import write


STAGES = {
    "c612b": "pool",
    "c612t": "pool",
    "c612a": "P1a_first",
    "c612d": "P1a_revised",
    "c613m": "measure",
    "c613f": "measure_first",
    "c613c": "contract",
    "c613v": "budget",
    "c613s": "snapshot",
}
METRICS = (
    "qualified",
    "M1_fraction",
    "M2_static_s",
    "M2_hold_s",
    "M3_count",
    "M3_longest_s",
    "M4_native_p90_ms",
    "M4_receiver_p90_ms",
    "M5_seed_p90_ms",
    "M6_replacement_static_s",
    "M7_wait_p50_ms",
    "M8_own_commit_p90_ms",
    "M8_prefix_retries",
    "M9_prefix_ros_s",
    "M9_commits",
    "M11_distance_m",
    "M11_orientation_rad",
    "M11_closest_distance_m",
    "M11_closest_at_wall_s",
    "L1_s",
    "L3_errors",
    "L5_echo",
    "guard_pass",
    "body_unknown_min_mm",
    "endpoint_p99_mm",
)


def read(path):
    return json.loads(path.read_bytes())


def spread(values):
    numeric = [float(v) for v in values if v is not None]
    return {
        "n": len(numeric),
        "median": median(numeric) if numeric else None,
        "min": min(numeric, default=None),
        "max": max(numeric, default=None),
    }


def millis(value):
    return value * 1000 if value is not None else None


def workbook(path, sheets):
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        sheet = wb.create_sheet(name)
        if not rows:
            sheet.append(["无已记录事件"])
            continue
        keys = list(dict.fromkeys(k for row in rows for k in row))
        sheet.append(keys)
        for row in rows:
            values = []
            for k in keys:
                v = row.get(k)
                values.append(
                    json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(v, (list, dict))
                    else v
                )
            sheet.append(values)
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 34
        for col in sheet[1]:
            col.fill = PatternFill("solid", fgColor="194B5A")
            col.font = Font(color="FFFFFF", bold=True)
            col.alignment = Alignment(vertical="center", wrap_text=True)
        for i, k in enumerate(keys, 1):
            width = max(
                [len(k) + 2, 10]
                + [
                    len(str(sheet.cell(j, i).value or "")) + 1
                    for j in range(2, min(28, sheet.max_row) + 1)
                ]
            )
            sheet.column_dimensions[get_column_letter(i)].width = min(width, 64)
    wb.save(path)


def causal_rows(tag, native):
    rows = []
    for c in native["chains"]:
        at = c["nearby_liveness"]
        stall = next((x for x in reversed(at) if x["event"] == "LIVENESS_STALL"), None)
        seen = stall or (at[-1] if at else {})
        req = (
            c["nearby_receipts"][-1]
            if c["nearby_receipts"]
            else c["last_receipt_before"]
        ) or {}
        charges = c["nearby_debits"] or [c["last_debit_before"] or {}]
        evidence = c["nearby_exhaustions"]
        wr = c["nearby_wrist"]
        after = c["next_plan_after"]
        transitions = c["nearby_dispositions"]
        rows.append(
            dict(
                tag=tag,
                interval=c["kind"],
                from_wall_s=c["from_wall_s"],
                to_wall_s=c["to_wall_s"],
                duration_s=c["to_wall_s"] - c["from_wall_s"],
                tracker=seen.get("tracker_state"),
                distance_m=seen.get("goal_distance_m"),
                planned=seen.get("plan_running"),
                queued=seen.get("plan_requested"),
                plan_request_reason=seen.get("plan_request_reason"),
                blocked=seen.get("plan_block_reason"),
                frontier_blocked=seen.get("safe_frontier_blocked"),
                remaining=seen.get("replacement_remaining"),
                request_id=req.get("receipt_seq"),
                request_disposition=req.get("disposition"),
                request_reason=req.get("reason"),
                latest_charge=charges[-1].get("result", charges[-1].get("event")),
                charge_remaining=charges[-1].get("remaining"),
                evidence_exhausted=len(evidence),
                latest_exhaustion_before=(c["last_exhaustion_before"] or {}).get(
                    "state_evidence_subreason"
                ),
                near_wrist=dict(Counter(e["detail"]["reason"] for e in wr)),
                named_disposition=[(x["stage"], x["state"]) for x in transitions],
                next_plan_after_wall_s=after["start_wall_s"] if after else None,
                next_plan_after_reason=after["trigger"] if after else "window_end",
                near_static_source_s=c["near_static_by_source"],
            )
        )
    return rows


def signed_disposition(debit, dispositions):
    """Match a last credit to this epoch/lineage and the signed execution or terminal intent."""
    start = int(debit["wall_ns"])
    eligible = [
        d for d in dispositions
        if d["lineage"] == debit["lineage"] and d["mode_epoch"] == debit["mode_epoch"]
        and int(d["wall_ns"]) >= start
    ]
    continuation = [
        d for d in eligible if d["state"] == "task_continue_known_space"
        and d["execution_stamp_ns"] == debit["execution_stamp_ns"]
    ]
    terminal = [
        d for d in eligible if d["state"] == "task_terminal_blocked_unobservable"
        and d["stage"] == "intent" and d["terminal"] == "1"
    ]
    intents = {d["intent_ros_ns"] for d in terminal}
    acted = any(d["stage"] in ("plan_request_accepted", "plan_already_running")
                for d in continuation) or any(
        d["stage"] == "tracker_hold_observed" and d["terminal"] == "1"
        and d["intent_ros_ns"] in intents for d in eligible
    )
    return bool(continuation or terminal), acted


def collect(current, previous):
    historical = {
        e["tag"]: e for e in read(current / "liveness_historical.json")["windows"]
    }
    (
        rows,
        phases,
        chains,
        wrists,
        fresh,
        spans,
        retries,
        dispositions,
        receipts,
        block,
        abc,
        guard,
        tracking,
        outcomes,
    ) = [], [], [], [], [], [], [], [], [], [], [], [], [], []
    allscores = {
        p.stem: p
        for folder in (previous, current)
        for p in (folder / "window_scores").glob("*.json")
    }
    tickets = []
    ledger = []
    cooldown = []
    goal_curve = []
    for tag, path in sorted(allscores.items()):
        cpath = current / "c0" / (tag + ".json")
        if not cpath.is_file():
            continue
        s, c = read(path), read(cpath)
        scene = "empty" if "empty" in tag else "clutter"
        group = STAGES.get(tag[:5], "611_original")
        m = s["metrics"]

        def percentile(key, p):
            z = m.get(key) or {}
            return millis(z.get(p))

        track = c["tracking"]
        u = c["unknown_distance"]["replayed_full_grid"]
        poses = s["goal_curve_wall_ros_m_rad"]
        closest = min(poses, key=lambda sample: sample[2], default=None)
        goal_curve.extend(
            dict(tag=tag, scene=scene, group=group, wall_s=wall,
                 ros_s=ros, position_m=distance, orientation_rad=angle)
            for wall, ros, distance, angle in poses
        )
        r = dict(
            tag=tag,
            scene=scene,
            group=group,
            qualified=c["qualified_task"],
            M1_fraction=m["M1_on_time_fraction"],
            M1_numerator=m["M1_on_time"],
            M1_denominator=m["M1_eligible"],
            M2_static_s=m["M2_near_static_s"],
            M2_hold_s=m["M2_regular_hold_s"],
            M3_count=m["M3_count"],
            M3_long_total_s=m["M3_total_s"],
            M3_longest_s=m["M3_max_s"],
            M4_native_p50_ms=percentile("M4_grant_to_first_s", "p50"),
            M4_native_p90_ms=percentile("M4_grant_to_first_s", "p90"),
            M4_receiver_p50_ms=percentile("M4_receiver_to_first_s", "p50"),
            M4_receiver_p90_ms=percentile("M4_receiver_to_first_s", "p90"),
            M5_seed_p90_ms=percentile("M5_grant_to_seed_s", "p90"),
            M6_replacement_static_s=m["M6_replacement_static_s"],
            M7_wait_p50_ms=percentile("M7_wait_s", "p50"),
            M7_count=m["M7_episode_count"],
            M7_total_s=m["M7_total_wait_s"],
            M8_own_commit_p50_ms=percentile("M8_own_commit_s", "p50"),
            M8_own_commit_p90_ms=percentile("M8_own_commit_s", "p90"),
            M8_prefix_retries=m["M8_task_prefix_retries"],
            M9_prefix_ros_s=m["M9_mean_committed_prefix_ros_s"],
            M9_commits=m["M9_commits"],
            M9_commits_per_s=m["M9_commits_per_wall_s"],
            M11_distance_m=m["M11_final_position_m"],
            M11_orientation_rad=m["M11_final_orientation_rad"],
            M11_closest_distance_m=closest[2] if closest else None,
            M11_closest_at_wall_s=closest[0] if closest else None,
            abs_pass=c["absolute"]["passed"],
            guard_pass=c["guardrails_passed"],
            failed_relative=c["failed_relative"],
            body_unknown_min_mm=millis(u["all_links"]["to_centers_m"]["min"]),
            endpoint_p99_mm=millis(track["endpoint_displacement_p99_m"]),
        )
        rows.append(r)
        tracking.append(
            dict(
                tag=tag,
                scene=scene,
                group=group,
                **track["joint_absolute_error_p99_rad"],
                endpoint_p99_mm=r["endpoint_p99_mm"],
                end_frame=track["endpoint_frame"],
                **{
                    category + "_" + k + "_mm": millis(v)
                    for category, obj in u.items()
                    for k, v in obj["to_centers_m"].items()
                },
                **{
                    category + "_" + geometry + "_" + k + "_mm": millis(v)
                    for category, obj in u.items()
                    for geometry in ("to_closed_cubes_lower_m", "to_closed_cubes_upper_m")
                    for k, v in obj[geometry].items()
                },
            )
        )
        guard.extend(
            dict(
                tag=tag,
                scene=scene,
                group=group,
                metric=k,
                kind="absolute",
                value=v,
                limit=0,
                passed=v == 0,
            )
            for k, v in c["absolute"]["values"].items()
        )
        guard.extend(
            dict(
                tag=tag,
                scene=scene,
                group=group,
                metric=k,
                kind=g["direction"],
                value=g["value"],
                limit=g["threshold"],
                baseline_median=g["baseline"]["median"],
                baseline_min=g["baseline"]["min"],
                baseline_max=g["baseline"]["max"],
                passed=g["passed"],
            )
            for k, g in c["relative"]["metrics"].items()
        )
        guard.extend(
            dict(
                tag=tag, scene=scene, group=group, metric=k, kind="descriptive", value=v
            )
            for k, v in c["descriptive"].items()
        )
        for kind in ("by_time", "by_source"):
            for category, st in s[kind].items():
                abc.append(
                    dict(
                        tag=tag,
                        scene=scene,
                        group=group,
                        attribution=kind,
                        category=category,
                        **st,
                    )
                )
        block.extend(
            dict(tag=tag, scene=scene, group=group, reason=k, wall_s=v)
            for k, v in m["M10_block_seconds"].items()
        )
        if tag in historical:
            h = historical[tag]
            r.update(
                L1_historical_lower_s=sum(
                    x["wall_s"] for x in h["confirmed_long_spans"]
                ),
                L1_historical_upper_s=sum(
                    x["wall_s"] for x in h["possible_long_spans"]
                ),
            )
        fpath = current / "funnel" / (tag + ".json")
        if fpath.is_file():
            f = read(fpath)
            r.update(
                L3_errors=f["counts"]["contract_error"]
                if f["contract_enabled"]
                else None,
                L5_echo=f["counts"]["blocked_region_echo"],
                **{"funnel_" + k: v for k, v in f["counts"].items()},
            )
            for classification, counts in (
                ("final_class", f["final_class_counts"]),
                ("final_family", f["final_family_counts"]),
                ("recorded_result", f["final_counts"]),
                ("native_disposition", f["native_dispositions"]),
            ):
                outcomes.extend(
                    dict(tag=tag, scene=scene, group=group, classification=classification,
                         outcome=k, requests=v)
                    for k, v in counts.items()
                )
        npath = current / "native" / (tag + ".json")
        if not npath.is_file():
            continue
        n = read(npath)
        live = n["liveness"]
        r.update(
            L1_s=live["confirmed_s"],
            L1_spells=len(live["spells"]),
            L1_valid_samples=live["valid_samples"],
            L1_samples=live["samples"],
            receipt_matches=live["matched_receipts"],
            receipts=live["native_receipts"],
            tracker_requests=live["tracker_requests"],
        )
        for spell in live["spells"]:
            spans.append(
                dict(
                    tag=tag,
                    start_s=spell["from_wall_s"],
                    through_s=spell["last_confirmed_wall_s"],
                    confirmed_s=spell["confirmed_s"],
                    upper_endpoint_s=spell["end_upper_bound_wall_s"],
                    reason=spell["first"]["plan_request_reason"],
                    last_request=spell["first"]["last_request_reason"],
                )
            )
        timed = n["grant"]
        for field, z in timed["distributions_s"].items():
            phases.append(
                dict(
                    tag=tag,
                    scene=scene,
                    group=group,
                    phase=field,
                    count=z["n"],
                    p50_ms=millis(z["p50"]),
                    p90_ms=millis(z["p90"]),
                    max_ms=millis(z["max"]),
                    authorized=timed["grants"],
                    unpaired=timed["missing"],
                )
            )
        r["lock_p90_ms"] = millis(timed["distributions_s"]["lock_wait_s"]["p90"])
        r["M4_unserved_over_150ms"] = sum(
            v > 0.15 for v in timed["censor_lower_bounds_s"].values()
        )
        r["M4_unserved"] = len(timed["missing"])
        upper = timed.get(
            "p90_upper_s",
            {
                k: timed["distributions_s"][k]["p90"] if not timed["missing"] else None
                for k in ("native_to_first_s", "lock_wait_s")
            },
        )
        r["M4_native_p90_upper_ms"] = millis(upper["native_to_first_s"])
        r["lock_p90_upper_ms"] = millis(upper["lock_wait_s"])
        real_exhaustions = [
            x
            for x in n["budget"]
            if x["event"] == "REPLACEMENT_COMMITTED" and int(x["remaining"]) == 0
        ]
        named = n["task_dispositions"]
        with gzip.open(current / "native" / (tag + "_events.jsonl.gz"), "rt") as source:
            for event in map(json.loads, source):
                kind = event["event"]
                if kind not in (
                    "REPLACEMENT_BUDGET",
                    "REPLACEMENT_RESULT",
                    "REPLACEMENT_COMMITTED",
                    "REPLACEMENT_BUDGET_EVIDENCE",
                ):
                    continue
                ledger.append(
                    dict(
                        tag=tag,
                        kind=kind,
                        ledger=event.get(
                            "ledger",
                            event.get(
                                "budget_kind",
                                "committed_only"
                                if kind
                                in (
                                    "REPLACEMENT_COMMITTED",
                                    "REPLACEMENT_BUDGET_EVIDENCE",
                                )
                                else "legacy_shared",
                            ),
                        ),
                        wall_s=event["wall_s"],
                        ros_s=event["ros_s"],
                        request_id=event.get("request_id"),
                        mode_epoch=event.get("mode_epoch"),
                        lineage=event.get("lineage"),
                        result=event.get("result", event.get("reason")),
                        remaining=event.get("remaining"),
                        committed_before=event.get("committed_before"),
                        committed_after=event.get("committed_after"),
                        steering_before=event.get(
                            "attempts_before", event.get("before")
                        ),
                        steering_after=event.get("attempts_after"),
                        execution_stamp_ns=event.get("execution_stamp_ns"),
                        old_token=event.get("old_token"),
                        new_token=event.get("new_token"),
                    )
                )
                if (
                    kind != "REPLACEMENT_RESULT"
                    or event.get("budget_kind") != "committed_only"
                    or event.get("new_token") != "none"
                    or not fpath.is_file()
                ):
                    continue
                now = int(event["wall_ns"])
                following = []
                for request in f["requests"]:
                    deadline = request.get("native_deadline_wall_ns")
                    if (
                        not request.get("native_granted")
                        or deadline is None
                        or str(request.get("obligation_id")) != event["lineage"]
                        or str(request.get("mode_epoch")) != event["mode_epoch"]
                    ):
                        continue
                    issue = int(deadline) - 10_000_000_000
                    if issue > now:
                        following.append((issue, request["request_id"]))
                earliest = min(following, default=None)
                cooldown.append(
                    dict(
                        tag=tag,
                        request=event["request_id"],
                        lineage=event["lineage"],
                        result=event["result"],
                        actual_remaining=event["remaining"],
                        next_native_grant=earliest[1] if earliest else None,
                        to_next_same_lineage_s=(earliest[0] - now) / 1.0e9
                        if earliest
                        else None,
                    )
                )
        matched = [signed_disposition(debit, named) for debit in real_exhaustions]
        r.update(
            L2_exhausted=len(real_exhaustions),
            L2_handled=sum(handled for handled, _ in matched),
            L2_followthrough=sum(acted for _, acted in matched),
            terminal_intents=sum(
                x["stage"] == "intent" and x.get("terminal") == "1" for x in named
            ),
            terminal_tracker_holds=sum(
                x["stage"] == "tracker_hold_observed" for x in named
            ),
        )
        for x in named:
            dispositions.append(dict(tag=tag, **x))
        chains.extend(causal_rows(tag, n))
        for e in n["state_evidence"]:
            mark = e["exhausted"]
            retries.append(
                dict(
                    tag=tag,
                    exhausted_wall_s=mark["wall_s"],
                    key=mark["key"],
                    raw=mark["raw"],
                    audit=mark["audit"],
                    failure=mark["state_evidence_subreason"],
                    wait_s=e["wait_wall_s"],
                    right_censored=e["window_end_censored"],
                    next_plan=(e["next_plan"] or {}).get("plan_seq"),
                )
            )
        for e in n.get("retry_reservations", []):
            marker = e.get("native") or {}
            tickets.append(
                dict(
                    tag=tag,
                    source=e["source"],
                    ticket_ros_s=e["ticket_ros_s"],
                    key=e.get("key"),
                    raw=e.get("raw"),
                    audit=e.get("audit"),
                    failure=e.get("failure"),
                    wait_outcome=e.get("wait_outcome"),
                    retry_wait_s=e.get("wait_s"),
                    exact_wait=e.get("exact_wait"),
                    next_plan=e.get("next_plan"),
                    native_to_plan_s=marker.get("wait_wall_s"),
                    window_censored=marker.get("window_end_censored"),
                    reservation_wall_bracket_s=e["wall_bracket_s"],
                )
            )
        for x in n["all_wrist"]:
            wrists.append(
                dict(tag=tag, audit=x["audit"], wall_s=x["wall_s"], **x["detail"])
            )
        for x in n["r1_freshness"]:
            fresh.append(dict(tag=tag, wall_s=x["wall_s"], **x["fields"]))
        for x in n["request_pairs"]:
            a = x["native"] or {}
            receipts.append(
                dict(
                    tag=tag,
                    tracker_seq=x["req"],
                    tracker_ros_s=x["tracker_ros_s"],
                    tracker_execution_ns=x["execution_stamp_ns"],
                    match=x["basis"],
                    receiver_minus_tracker_ros_s=x.get("receiver_minus_tracker_ros_s"),
                    planner_seq=a.get("receipt_seq"),
                    planner_ros_s=a.get("ros_s"),
                    disposition=a.get("disposition"),
                    reason=a.get("reason"),
                )
            )
    cohort = []
    guard_cohorts = []
    blocking_cohorts = []
    block_by_tag = {}
    for item in block:
        block_by_tag.setdefault(item["tag"], {})[item["reason"]] = item["wall_s"]
    block_names = sorted({item["reason"] for item in block})
    for group, scene in sorted({(r["group"], r["scene"]) for r in rows}):
        selection = [r for r in rows if (r["group"], r["scene"]) == (group, scene)]
        for metric in METRICS:
            cohort.append(
                dict(
                    group=group,
                    scene=scene,
                    metric=metric,
                    **spread([r.get(metric) for r in selection]),
                )
            )
        for name in sorted({g["metric"] for g in guard}):
            sample = [
                g
                for g in guard
                if g["group"] == group and g["scene"] == scene and g["metric"] == name
            ]
            if sample:
                guard_cohorts.append(
                    dict(
                        group=group,
                        scene=scene,
                        metric=name,
                        kind=sample[0]["kind"],
                        limit=sample[0].get("limit"),
                        **spread([g["value"] for g in sample]),
                    )
                )
        with_timing = [r["tag"] for r in selection if r["tag"] in block_by_tag]
        for reason in block_names:
            if with_timing:
                blocking_cohorts.append(
                    dict(
                        group=group,
                        scene=scene,
                        reason=reason,
                        **spread(
                            [block_by_tag[tag].get(reason, 0.0) for tag in with_timing]
                        ),
                    )
                )
    return {
        "实验口径": [
            dict(
                item="case/seed",
                meaning="phase_e_goal_014 / 2026112620, height_clutter and empty, 60 s wall watchdog",
            ),
            dict(
                item="pool",
                meaning="Each scene has three 611 repeats and three P0 measurement-only runs. Historical source/queue uncertainty is retained as lower and upper bounds.",
            ),
            dict(
                item="measure / contract / budget / snapshot",
                meaning="Three runs per scene and treatment. Dedicated grant dispatch on; cumulatively add direction contract, committed-only budget, then release the owner lock while computing.",
            ),
            dict(
                item="measure_first",
                meaning="Two diagnostic runs of original timer-only dispatch; reported separately from the six primary measurements.",
            ),
            dict(
                item="silent hold",
                meaning="Native 2 Hz sustained HOLD outside goal tolerance, no running/queued plan and no terminal cause; full spell through the last confirmed sample. End upper bound is the next sample or window end.",
            ),
            dict(
                item="M4",
                meaning="Native wall grant starts at deadline minus ten seconds. Check p90 per window; report the receiving clock separately. Handler work is the residual after transport, receiver queue, tick phase and lock waiting. Quantiles of phases need not sum to the full p90.",
            ),
            dict(
                item="L2",
                meaning="Denominator is an actual last replacement action credit certified and signed. No such event means the empirical rate is undefined. Geometric direction exhaustion and the observed terminal tracker stop are listed separately.",
            ),
            dict(
                item="UNKNOWN distance",
                meaning="Distance to UNKNOWN voxel centers on the time-aligned ToF/prior replay. Closed-cube distances, per-link results and contributing pose stamps are in c0/<tag>.json. Joint errors and EE displacement use the same timestamp.",
            ),
            dict(
                item="M0",
                meaning="Strict physical goal within 60 s plus absolute and directed guardrails. A named blocked or software-fault termination does not satisfy the goal.",
            ),
        ],
        "窗口": rows,
        "分组中位数范围": cohort,
        "定向护栏": guard,
        "分组护栏": guard_cohorts,
        "实测距离与误差": tracking,
        "M11实测目标曲线": goal_curve,
        "M4分段": phases,
        "停顿因果链": chains,
        "原生静默区间": spans,
        "状态证据耗尽": retries,
        "唯一重试券": tickets,
        "腕部每次拒绝": wrists,
        "R1状态新鲜度": fresh,
        "请求回执": receipts,
        "任务状态": dispositions,
        "预算流水": ledger,
        "无效尝试到下次同源授权": cooldown,
        "替代结果": outcomes,
        "PLAN_BLOCKED": block,
        "分组PLAN_BLOCKED": blocking_cohorts,
        "逐窗ABCDE": abc,
    }


def release(rows, stage):
    out = {}
    for scene in ("clutter", "empty"):
        group = [r for r in rows if (r["scene"], r["group"]) == (scene, stage)]
        pool = [r for r in rows if (r["scene"], r["group"]) == (scene, "pool")]
        if (
            len(group) != 3
            or len(pool) != 6
            or any("L1_s" not in r or "L3_errors" not in r for r in group)
        ):
            out[scene] = dict(status="missing", windows=len(group), pool=len(pool))
            continue
        gd = spread([r["M6_replacement_static_s"] for r in group])
        pd = spread([r["M6_replacement_static_s"] for r in pool])
        tested = sum(r["L2_exhausted"] for r in group)
        handled = sum(r["L2_handled"] for r in group)
        gates = dict(
            L1=all(r["L1_s"] == 0 for r in group),
            L2=handled == tested if tested else None,
            L3=all(r["L3_errors"] == 0 for r in group),
            C5=all(
                r["M4_native_p90_upper_ms"] is not None
                and r["M4_native_p90_upper_ms"] <= 150
                and r["lock_p90_upper_ms"] is not None
                and r["lock_p90_upper_ms"] <= 30
                for r in group
            ),
            M6=gd["median"] < pd["min"],
            G=all(r["guard_pass"] for r in group),
        )
        out[scene] = dict(
            gates=gates,
            pass_all=all(v is True for v in gates.values()),
            M6=gd,
            M6_baseline=pd,
            M2_median_nonworse=median(r["M2_static_s"] for r in group)
            <= median(r["M2_static_s"] for r in pool),
            M2_no_10s_hold=all(r["M3_longest_s"] < 10 for r in group),
            L2_handled=handled,
            L2_tested=tested,
        )
    return out


def plot_windows(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    stages = ("pool", "measure", "contract", "budget", "snapshot")
    labels = ("611/P0", "计量", "C2", "C2+C3", "C2+C3+C5")
    metrics = ("M2_static_s", "M6_replacement_static_s", "L1_s", "lock_p90_ms")
    axes_titles = (
        "实测近静止总时长（s）",
        "等替代候选时近静止（s）",
        "原生静默保持（s）",
        "授权等锁 p90（ms）",
    )
    with plt.rc_context(
        {
            "font.sans-serif": [
                "Noto Sans CJK SC",
                "Noto Sans CJK JP",
                "WenQuanYi Zen Hei",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
        }
    ):
        fig, axes = plt.subplots(4, 2, sharex=True, sharey="row", figsize=(10.2, 9.0))
        fig.subplots_adjust(
            left=0.105, right=0.98, bottom=0.11, top=0.91, hspace=0.24, wspace=0.13
        )
        for col, (scene, color, title) in enumerate(
            (("clutter", "#096974", "height_clutter"), ("empty", "#7148a5", "空场"))
        ):
            pool = [r for r in rows if r["scene"] == scene and r["group"] == "pool"]
            for i, (k, label) in enumerate(zip(metrics, axes_titles)):
                ax = axes[i, col]
                if i == 0:
                    ax.set_title(title)
                if not col:
                    ax.set_ylabel(label)
                for idx, stage in enumerate(stages):
                    values = [
                        r[k]
                        for r in rows
                        if r["scene"] == scene
                        and r["group"] == stage
                        and r.get(k) is not None
                    ]
                    if not values:
                        continue
                    x = [
                        idx + (v - (len(values) - 1) * 0.5) * 0.085
                        for v in range(len(values))
                    ]
                    ax.scatter(x, values, s=26, color=color, alpha=0.8, zorder=3)
                    ax.plot(
                        [idx - 0.23, idx + 0.23],
                        [median(values)] * 2,
                        color="#172e39",
                        lw=2.1,
                        zorder=4,
                    )
                threshold = (
                    median(r[k] for r in pool)
                    if i == 0
                    else min(r[k] for r in pool)
                    if i == 1
                    else 0
                    if i == 2
                    else 30
                )
                ax.axhline(threshold, color="#a55734", dashes=(4, 3), lw=1.2)
                ax.grid(axis="y", alpha=0.15)
                ax.set_axisbelow(True)
                ax.set_xlim(-0.45, 4.45)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                if i == 3:
                    ax.set_xticks(range(len(labels)))
                    ax.set_xticklabels(labels)
        fig.suptitle("case014 实测窗口与判定门槛", fontsize=16)
        handles = [
            Line2D([], [], marker="o", ls="", color="#096974", label="单次运行"),
            Line2D([], [], color="#172e39", lw=2, label="组内中位数"),
            Line2D([], [], color="#a55734", ls="--", label="该场景、该指标的门槛"),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.036),
            ncol=3,
            frameon=False,
        )
        fig.text(
            0.5,
            0.012,
            "每个场景的基线池含 6 窗，各新配置含 3 窗。历史 L1 使用区间归因，原生等锁计量始于本轮。",
            ha="center",
            fontsize=9,
        )
        fig.savefig(path, dpi=170)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--complete", action="store_true")
    a = p.parse_args()
    cur = a.output
    tabs = collect(cur, a.previous)
    release_rows = {k: release(tabs["窗口"], k) for k in ("budget", "snapshot")}
    if a.complete:
        if len(tabs["窗口"]) != 52 or any(
            v.get("status") == "missing"
            for z in release_rows.values()
            for v in z.values()
        ):
            raise ValueError(
                "Expected 26 historical and 26 measured windows with scored final cohorts"
            )
        plot_windows(cur / "round3_performance.png", tabs["窗口"])
    workbook(cur / "round3_results.xlsx", tabs)
    with (cur / "round3_windows.csv").open("w", newline="") as f:
        keys = list(dict.fromkeys(k for r in tabs["窗口"] for k in r))
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(tabs["窗口"])
    write(
        cur / "round3_release.json",
        dict(window_count=len(tabs["窗口"]), decisions=release_rows),
    )


if __name__ == "__main__":
    main()
