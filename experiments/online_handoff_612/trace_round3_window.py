"""Join native planner receipts, wrist evidence and grant timings inside one case014 scoring window."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from retain_round2 import write


MARKERS = {
    "LIVENESS_SAMPLE",
    "LIVENESS_STALL",
    "SMOOTH_REQUEST_RECEIPT",
    "REPLACEMENT_BUDGET",
    "REPLACEMENT_COMMITTED",
    "REPLACEMENT_BUDGET_EVIDENCE",
    "REPLACEMENT_TERMINAL_EVIDENCE_MISSING",
    "TASK_DISPOSITION",
    "REPLACEMENT_CONTRACT_ERROR",
    "REPLACEMENT_CONTRACT",
    "TASK_TERMINAL",
    "REPLACEMENT_RESULT",
    "REPLACEMENT_DIRECTION_RAW",
    "STATE_EVIDENCE_EXHAUSTED",
    "STATE_EVIDENCE_NEXT_PLAN",
    "WRIST_EVIDENCE",
}
PHASES = (
    "native_to_first_s",
    "receiver_to_first_s",
    "ros_transport_s",
    "receiver_queue_s",
    "tick_phase_wall_s",
    "lock_wait_s",
    "handler_work_s",
)


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    pos = fraction * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def distribution(values):
    return {
        "n": len(values),
        "p50": quantile(values, 0.5),
        "p90": quantile(values, 0.9),
        "max": max(values) if values else None,
    }


def native_events(log_dir, window):
    events = []
    files = set()
    for path in sorted(log_dir.glob("*/rosout.log*")):
        inode = (path.stat().st_dev, path.stat().st_ino)
        if inode in files:
            continue
        files.add(inode)
        with path.open(errors="replace") as lines:
            for line in lines:
                _, has_topics, rest = line.partition("] [topics: ")
                if not has_topics:
                    continue
                msg = rest.partition("] ")[2].strip()
                name, _, body = msg.partition(" ")
                name = name.strip("[]")
                if name not in MARKERS:
                    continue
                ros = float(line.split(" ", 1)[0])
                if name == "WRIST_EVIDENCE":
                    audit, _, detail = body.partition(" detail=")
                    data = dict(audit=audit.split("=")[1], detail=json.loads(detail))
                    relative = (
                        data["detail"]["check_wall_s"] - window["start_monotonic_s"]
                    )
                else:
                    data = dict(kv.split("=", 1) for kv in body.split() if "=" in kv)
                    stamp = data.get("wall_ns")
                    if stamp:
                        relative = int(stamp) * 1.0e-9 - window["start_wall_unix_s"]
                    elif window["start_ros_s"] <= ros <= window["end_ros_s"]:
                        # Advisory notices without a native wall clock have ROS time only.
                        events.append(dict(event=name, ros_s=ros, wall_s=None, **data))
                        continue
                    else:
                        continue
                duration = window["end_monotonic_s"] - window["start_monotonic_s"]
                if 0.0 <= relative <= duration:
                    events.append(dict(event=name, ros_s=ros, wall_s=relative, **data))
    return sorted(events, key=lambda e: (e["ros_s"], e["wall_s"] or 0.0))


def silent_spells(samples, duration):
    """Report only spells confirmed for >2 s by the native conjunction, including onset."""
    spells = []
    for sample in samples:
        if sample["event"] != "LIVENESS_STALL":
            continue
        end = sample["wall_s"]
        start = max(0.0, end - float(sample["silent_wall_s"]))
        if not spells or abs(start - spells[-1]["from_wall_s"]) > 0.02:
            spells.append(
                dict(
                    from_wall_s=start,
                    last_confirmed_wall_s=end,
                    first=sample,
                    last=sample,
                    n_stall_samples=1,
                )
            )
        else:
            spells[-1].update(
                last_confirmed_wall_s=end,
                last=sample,
                n_stall_samples=spells[-1]["n_stall_samples"] + 1,
            )
    for spell in spells:
        hi = spell["last_confirmed_wall_s"]
        next_sample = next((s for s in samples if s["wall_s"] > hi + 1.0e-5), None)
        end_bound = next_sample["wall_s"] if next_sample else duration
        spell.update(
            confirmed_s=hi - spell["from_wall_s"],
            end_upper_bound_wall_s=end_bound,
            end_uncertainty_s=max(0.0, end_bound - hi),
        )
    return spells


def longest_static(episodes):
    spans = []
    for e in episodes:
        a, b = e["wall_from_s"], e["wall_to_s"]
        if spans and abs(spans[-1][1] - a) < 1.0e-7:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return max(spans, key=lambda span: span[1] - span[0], default=None)


def unique_receipts(requests, receipts):
    """Match in sequence and retain uncertain identities when transport evidence is insufficient."""
    result = []
    used = set()
    for req in requests:
        ros = req["req_ros_s"]
        # Tracker execution identity is the latest sample received by the planner. It can
        # lag a just-accepted execution. A unique native ordinal is independent corroboration.
        candidates = [
            r
            for r in receipts
            if r["receipt_seq"] not in used and -0.005 <= r["ros_s"] - ros <= 0.15
        ]
        same = [
            r for r in candidates if int(r["execution_stamp_ns"]) == req["out_exec_ns"]
        ]
        seq = [r for r in candidates if int(r["receipt_seq"]) == req["req"]]
        chosen = same[0] if len(same) == 1 else seq[0] if len(seq) == 1 else None
        basis = ("execution_stamp" if chosen in same else "ordinal") if chosen else None
        if chosen is None and req["out_exec_ns"] > 0:
            # These are different ROS processes. The receiver's last /clock can
            # precede the publisher's even after the Bool has genuinely arrived.
            # Only recover that pair when both independently logged identities agree.
            exact = [
                r for r in receipts if r["receipt_seq"] not in used
                and int(r["receipt_seq"]) == req["req"]
                and int(r["execution_stamp_ns"]) == req["out_exec_ns"]
            ]
            if len(exact) == 1:
                chosen = exact[0]
                basis = "execution_stamp_and_ordinal"
        if chosen:
            used.add(chosen["receipt_seq"])
        result.append(
            dict(
                req=req["req"],
                tracker_ros_s=ros,
                execution_stamp_ns=req["out_exec_ns"],
                native=chosen,
                basis=basis,
                receiver_minus_tracker_ros_s=chosen["ros_s"] - ros if chosen else None,
            )
        )
    return result


def joined_exhaustions(events, duration):
    wrists = {e["audit"]: e for e in events if e["event"] == "WRIST_EVIDENCE"}
    next_plans = [
        e
        for e in events
        if e["event"] == "STATE_EVIDENCE_NEXT_PLAN" and e.get("outcome") == "next_plan"
    ]
    out = []
    for e in (x for x in events if x["event"] == "STATE_EVIDENCE_EXHAUSTED"):
        match = next(
            (
                x
                for x in next_plans
                if x["key"] == e["key"]
                and x.get("phase", "hold") == e.get("phase", "hold")
                and x["raw"] == e["raw"]
                and x["audit"] == e["audit"]
                and x["wall_s"] >= e["wall_s"] - 1.0e-5
            ),
            None,
        )
        if match:
            next_plans.remove(match)
        out.append(
            dict(
                exhausted=e,
                wrist=wrists.get(e["audit"]),
                next_plan=match,
                wait_wall_s=float(match["wait_wall_s"])
                if match
                else duration - e["wall_s"],
                window_end_censored=match is None,
            )
        )
    return out


def reservation_rows(archive, score, samples, joined, window):
    """Recover first ticket reservation in frozen profiles where only a later hold was instrumented."""
    native = [x for x in joined if x["exhausted"].get("phase") == "ticket_reserved"]
    rows = []
    with ZipFile(archive) as z, z.open("run/verification_outcome.csv") as stream:
        failures = []
        for line in stream:
            if not line[:1].isdigit() or b"safety_gate=state_evidence " not in line:
                continue
            stamp, _, message = line.partition(b",")
            fields = dict(t.split("=", 1) for t in message.decode().split() if "=" in t)
            failures.append((int(stamp) * 1.0e-9, fields))
    for w in score["state_evidence_waits"]:
        ros = w["start_ros_s"]
        lo = max((s["wall_s"] for s in samples if s["ros_s"] <= ros), default=0.0)
        hi = min(
            (s["wall_s"] for s in samples if s["ros_s"] >= ros),
            default=window["end_monotonic_s"] - window["start_monotonic_s"],
        )
        nearby = [v for t, v in failures if -0.025 <= ros - t <= 0.025]
        receipt = nearby[0] if len(nearby) == 1 else {}
        raw = receipt.get("raw_candidate_stamp_ns")
        audit = receipt.get("audited_trajectory_stamp_ns")
        marker = next(
            (
                x
                for x in native
                if x["exhausted"]["audit"] == audit and x["exhausted"]["raw"] == raw
            ),
            None,
        )
        hold = next(
            (
                x
                for x in joined
                if x["exhausted"]["raw"] == raw and x["exhausted"]["audit"] == audit
            ),
            None,
        )
        keys = {
            s["state_evidence_retry_pending"]
            for s in samples
            if ros <= s["ros_s"] <= w["end_ros_s"]
            and s["state_evidence_retry_pending"] != "none"
        }
        next_plan = next(
            (p for p in score["timeline"]["plans"] if p["start_ros_s"] > ros), None
        )
        rows.append(
            dict(
                source="native_ticket" if marker else "native_wait_summary",
                ticket_ros_s=ros,
                wall_bracket_s=[lo, hi],
                key=hold["exhausted"]["key"]
                if hold
                else next(iter(keys))
                if len(keys) == 1
                else None,
                raw=raw,
                audit=audit,
                failure=receipt.get("failure_kind"),
                wait_outcome=w["reason"],
                wait_s=w["wall_s"],
                exact_wait=w["exact"],
                native=marker,
                next_plan=next_plan["plan"] if next_plan else None,
                next_plan_ros_s=next_plan["start_ros_s"] if next_plan else None,
            )
        )
    covered = {(r["raw"], r["audit"]) for r in rows if r["native"]}
    for x in native:
        e = x["exhausted"]
        if (e["raw"], e["audit"]) not in covered:
            rows.append(
                dict(
                    source="native_ticket",
                    ticket_ros_s=e["ros_s"],
                    wall_bracket_s=[e["wall_s"], e["wall_s"]],
                    key=e["key"],
                    raw=e["raw"],
                    audit=e["audit"],
                    failure=e["failure_kind"],
                    wait_outcome=None,
                    wait_s=None,
                    exact_wait=False,
                    native=x,
                    next_plan=(x["next_plan"] or {}).get("plan_seq"),
                )
            )
    return rows


def grant_phases(archive, window):
    from replacement_timing import censored_p90, native_grant_times

    with ZipFile(archive) as z:
        with z.open("run/projector_traces/candidate_replacement.jsonl") as stream:
            events = [json.loads(line) for line in stream if line.strip()]
        with z.open("run/candidate_replacement_grant.csv") as stream:
            issued = native_grant_times(stream, window)
    lo, hi = window["start_monotonic_s"], window["end_monotonic_s"]
    # Eligibility is defined by authorization in the window. The first processing can be later.
    grants = {key: stamp for key, (stamp, _) in issued.items() if lo <= stamp <= hi}
    rows = [
        e
        for e in events
        if e["event"] == "grant_phase_intervals" and e["request_id"] in grants
    ]
    unmatched = sorted(set(grants) - {e["request_id"] for e in rows})
    for e in rows:
        parts = sum(e[k] for k in PHASES[2:])
        if abs(parts - e["native_to_first_s"]) > 1.0e-5:
            raise ValueError(
                f"Grant components fail to reconcile for {e['request_id']}"
            )
    return dict(
        grants=len(grants),
        rows=rows,
        missing=unmatched,
        censor_lower_bounds_s={i: max(0.0, hi - grants[i]) for i in unmatched},
        p90_upper_s={
            k: censored_p90([r[k] for r in rows], len(unmatched))
            for k in ("native_to_first_s", "lock_wait_s")
        },
        first_outside_window=sum(not lo <= e["first_mono_s"] <= hi for e in rows),
        distributions_s={k: distribution([e[k] for e in rows]) for k in PHASES},
    )


def run(workspace, output, tag):
    case = output / "window_inputs" / tag
    if not case.is_dir():
        case = workspace / ".runtime_tmp" / tag
    runtime = case / "baseline/fixed/runtime"
    root = runtime / "outputs/cdf_model_ab"
    run = json.loads((case / "baseline/runs" / (tag + ".json")).read_bytes())["result"]
    w = run["benchmark_window"]
    duration = w["end_monotonic_s"] - w["start_monotonic_s"]
    score = json.loads((output / "window_scores" / (tag + ".json")).read_bytes())
    events = native_events(root / (tag + "_ros_logs"), w)
    samples = [e for e in events if e["event"] in ("LIVENESS_SAMPLE", "LIVENESS_STALL")]
    if not samples:
        raise ValueError(f"Missing 2 Hz liveness samples for {tag}")
    spells = silent_spells(samples, duration)
    receipts = [e for e in events if e["event"] == "SMOOTH_REQUEST_RECEIPT"]
    paired = unique_receipts(score["timeline"]["requests"], receipts)
    joined = joined_exhaustions(events, duration)
    exhausted = [x for x in joined if x["exhausted"].get("phase", "hold") == "hold"]
    with (root / (tag + "_observation.jsonl")).open() as stream:
        fresh = [json.loads(line) for line in stream if '"r1_joint_freshness"' in line]
    fresh = [
        x
        for x in fresh
        if w["start_monotonic_s"] <= x["monotonic_s"] <= w["end_monotonic_s"]
    ]
    for x in fresh:
        x["wall_s"] = x["monotonic_s"] - w["start_monotonic_s"]
    budget = [
        e
        for e in events
        if e["event"] in ("REPLACEMENT_BUDGET", "REPLACEMENT_COMMITTED")
    ]
    task = [e for e in events if e["event"] == "TASK_DISPOSITION"]
    longest = longest_static(score["timeline"]["episodes"])
    chains = []
    intervals = [
        (s["from_wall_s"], s["last_confirmed_wall_s"], "native_silent_hold")
        for s in spells
    ]
    if longest and not any(
        a <= longest[0] and longest[1] <= b for a, b, _ in intervals
    ):
        intervals.append((*longest, "longest_measured_near_static"))
    for a, b, kind in intervals:

        def during(rows, field="wall_s"):
            return [
                e
                for e in rows
                if e.get(field) is not None and a - 0.5 <= e[field] <= b + 0.5
            ]

        def before(rows):
            return next((e for e in reversed(rows) if e["wall_s"] <= a), None)

        after_plans = [
            e
            for e in score["timeline"]["plans"]
            if e["start_wall_s"] >= b and e["start_wall_s"] <= duration
        ]
        during_plans = during(score["timeline"]["plans"], "start_wall_s")
        chains.append(
            dict(
                kind=kind,
                from_wall_s=a,
                to_wall_s=b,
                last_receipt_before=before(receipts),
                nearby_receipts=during(receipts),
                last_debit_before=before(budget),
                nearby_debits=during(budget),
                last_exhaustion_before=before([e["exhausted"] for e in exhausted]),
                nearby_exhaustions=[
                    x
                    for x in exhausted
                    if a - 0.5 <= x["exhausted"]["wall_s"] <= b + 0.5
                ],
                nearby_wrist=during(
                    [e for e in events if e["event"] == "WRIST_EVIDENCE"]
                ),
                nearby_freshness=during(fresh),
                nearby_liveness=during(samples),
                nearby_plans=during_plans,
                next_plan_after=after_plans[0] if after_plans else None,
                nearby_dispositions=during(task),
                last_disposition_before=before(task),
                near_static_by_source={
                    key: sum(
                        max(0.0, min(b, e["wall_to_s"]) - max(a, e["wall_from_s"]))
                        for e in score["timeline"]["episodes"]
                        if e["category"] == key
                    )
                    for key in "ABCDEU"
                },
            )
        )
    archive = next(runtime.glob("*live_" + tag + ".zip"))
    valid_samples = [
        s
        for s in samples
        if s["goal_valid"] == "1" and float(s["tracker_received_age_s"]) <= 0.5
    ]
    ts = [0.0] + [s["wall_s"] for s in valid_samples] + [duration]
    result = dict(
        tag=tag,
        window=dict(start_ros_s=w["start_ros_s"], duration_s=duration),
        liveness=dict(
            confirmed_s=sum(s["confirmed_s"] for s in spells),
            spells=spells,
            samples=len(samples),
            valid_samples=len(valid_samples),
            biggest_valid_sample_gap_s=max(b - a for a, b in zip(ts, ts[1:])),
            tracker_requests=len(paired),
            native_receipts=len(receipts),
            matched_receipts=sum(x["native"] is not None for x in paired),
            by_disposition=dict(Counter(x["disposition"] for x in receipts)),
            receipt_85=next((r for r in paired if r["req"] == 85), None),
        ),
        budget=budget,
        task_dispositions=task,
        request_pairs=paired,
        state_evidence=exhausted,
        retry_reservations=reservation_rows(archive, score, samples, joined, w),
        all_wrist=[e for e in events if e["event"] == "WRIST_EVIDENCE"],
        r1_freshness=fresh,
        chains=chains,
        grant=grant_phases(archive, w),
        near_static_longest=longest,
    )
    write(output / "native" / (tag + ".json"), result)
    raw = output / "native" / (tag + "_events.jsonl.gz")
    with gzip.open(raw, "wt") as stream:
        for event in events:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    for tag in args.tags:
        result = run(args.workspace.resolve(), args.output.resolve(), tag)
        print(
            tag,
            result["liveness"]["confirmed_s"],
            result["grant"]["distributions_s"]["lock_wait_s"]["p90"],
        )
