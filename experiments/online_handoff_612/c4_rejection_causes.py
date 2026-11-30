"""Distinguish speed-envelope vetoes from hard floors, unavailable evidence and other final outcomes."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from zipfile import ZipFile

from c1_hold_timeline import read, load_messages


def scalar(row, field):
    try:
        v = float(row[field])
        if math.isfinite(v):
            return v
    except (ValueError, TypeError, KeyError):
        pass


def classify(row, summaries):
    failure = row.get("failure_kind") or row.get("failure_subcondition") or "unreported"
    gate = row.get("safety_gate", "unreported")
    if row.get("result") == "safe":
        return "signed" if row.get("committed") == "1" else "safe_without_commit", {}
    if row.get("result") == "timeout":
        return "timeout/" + gate + "/" + str(
            row.get("failure_subcondition") or failure
        ), {}
    if row.get("result") not in ("unsafe", "rejected", "refused"):
        return "unresolved/" + str(row.get("result", "unknown")), {}
    if row.get("unified_envelope_sha256") in (None, "none", "") and gate == "vbc":
        try:
            evidence = json.loads(row.get("vbc_evidence", "none"))
            if str(evidence.get("trajectory_stamp_ns")) != str(
                row.get("audited_trajectory_stamp_ns")
            ):
                raise ValueError("different audit")
            rows = evidence["violations"]
            if not rows:
                raise ValueError("no bound violations")
            kinds = sorted(
                {str(x.get("refinement_status", "unspecified")) for x in rows}
            )
            return "legacy_vbc/" + "+".join(kinds), dict(
                refinement_causes=kinds, violations=len(rows)
            )
        except (ValueError, TypeError, KeyError):
            return "other/legacy_vbc/no_bound_subcondition", {}
    if failure in ("unified_unsupported_speed", "unified_speed_envelope_rejected"):
        return "speed_outside_calibration", {}
    if failure not in ("unified_monitor_infeasible", "unified_tracking_clearance"):
        return "other/" + gate + "/" + failure, {}
    stamp = row.get("audited_trajectory_stamp_ns")
    matched = [
        r
        for r in summaries.get(stamp, [])
        if r.get("unified_check") == row.get("unified_check")
        and r.get("map_stamp_ns") == row.get("map_stamp_ns")
        and r.get("blocker_cell") == row.get("blocker_cell")
        and r.get("unified_envelope_sha256") == row.get("unified_envelope_sha256")
    ]
    if not matched:
        return "unresolved_margin/" + failure, {}
    w = {
        k: matched[-1].get(k)
        for k in (
            "trajectory_stamp_ns",
            "map_stamp_ns",
            "unified_envelope_sha256",
            "unified_check",
            "blocker",
            "blocker_cell",
            "unified_link",
            "unified_distance_lower_m",
            "unified_predicted_min_m",
            "unified_planning_reserve_m",
            "unified_h_m",
        )
    }
    d, h, p, r = [
        scalar(w, k)
        for k in (
            "unified_distance_lower_m",
            "unified_h_m",
            "unified_predicted_min_m",
            "unified_planning_reserve_m",
        )
    ]
    if not (
        w["unified_link"]
        and w["blocker"] in ("unknown", "occupied")
        and None not in (d, h, p, r)
        and h > 0
        and r >= h
    ):
        return "unresolved_margin/" + failure, w
    if d < h:
        return "hard_floor_at_native_enclosure/" + w["blocker"], w
    if w["blocker"] == "occupied":
        # OCCUPIED can have its own higher, per-link floor (not serialized in the
        # unified summary). Only claim an additional speed margin when d >= that
        # floor independently; keep it unresolved on this legacy receipt.
        return "occupied_floor_or_dynamic_margin", w
    if (failure == "unified_monitor_infeasible" and p < h) or (
        failure == "unified_tracking_clearance" and d < r
    ):
        return "dynamic_margin/" + failure, w
    return "unresolved_margin/" + failure, w


def summarize(raw, solved, links, withheld, begin, end):
    audits = defaultdict(list)
    for item in raw:
        if item["plan"] in solved:
            audits[item["plan"]].append(item)
    counts = Counter()
    for item in raw:
        if begin <= item["at_ros_ns"] <= end:
            counts[item["class"]] += 1
    classes = Counter()
    all_by_plan = {}
    for plan in sorted(solved):
        items = sorted(audits.get(plan, []), key=lambda r: r["at_ros_ns"])
        if items:
            cause = items[-1]["class"]
        elif plan in withheld:
            cause = "withheld_before_wire/" + withheld[plan]
        elif plan in links:
            cause = "unresolved/missing_terminal"
        else:
            cause = "unresolved/no_raw_wire_or_named_withhold"
        classes[cause] += 1
        all_by_plan[plan] = dict(
            solved_ros_ns=solved[plan],
            class_of_last_terminal=cause,
            any_dynamic_margin_rejection=any(
                r["class"].startswith("dynamic_margin/") for r in items
            ),
            raw_stamps=sorted(links.get(plan, [])),
            terminals=len(items),
        )
    valid = [r for r in raw if begin <= r["at_ros_ns"] <= end]
    judged = [
        r
        for r in valid
        if r["class"] != "safe_without_commit"
        and not r["class"].startswith("unresolved/")
    ]
    unresolved = (
        lambda c: c.startswith(("unresolved/", "unresolved_margin/"))
        or c == "occupied_floor_or_dynamic_margin"
    )
    dyn = lambda c: c.startswith("dynamic_margin/")

    def fraction(lower, upper, denom):
        return None if not denom else [lower / denom, upper / denom]

    confirmed = sum(n for k, n in classes.items() if dyn(k))
    unassigned = sum(n for k, n in classes.items() if unresolved(k))
    measured = sum(n for k, n in counts.items() if dyn(k))
    uncertain = sum(n for k, n in counts.items() if unresolved(k))
    failed = sum(
        r["class"] != "signed" and r["class"] != "safe_without_commit" for r in judged
    )
    share = fraction(confirmed, confirmed + unassigned, len(solved))
    final_share = fraction(measured, measured + uncertain, len(valid))
    return dict(
        armed_bounds_ros_ns=[begin, end],
        solved_plan_ids=len(solved),
        terminal_reviews=len(valid),
        by_solved_plan_last_terminal=dict(classes),
        by_terminal_review=dict(counts),
        denominator_solved_dynamic_fraction=share,
        denominator_final_review_dynamic_fraction=final_share,
        terminal_refusals=failed,
        confirmed_dynamic_share_of_all_terminal_refusals=fraction(
            measured, measured, failed
        ),
        certified_q4_solved=None
        if not share
        else True
        if share[1] < 0.1
        else False
        if share[0] >= 0.1
        else None,
        certified_q4_final_reviews=None
        if not final_share
        else True
        if final_share[1] < 0.1
        else False
        if final_share[0] >= 0.1
        else None,
        plan_results=all_by_plan,
        terminal_records=valid,
        method="A solved plan counts once by its last in-window terminal. A raw ROS owner may go through several distinct review sessions. Terminal-review and solved-plan denominators are both reported. A plan with no raw or terminal evidence cannot support a claim of a zero margin rejection rate. Contact geometry and fresh evidence failures are distinct from the calibrated speed-dependent radius.",
    )


def score(root, stage, tag, output, scorepath=None):
    case = stage / "window_inputs" / tag
    if not case.exists():
        case = root / ".runtime_tmp" / tag
    rt = case / "baseline/fixed/runtime"
    archive = next(rt.glob("*live_" + tag + ".zip"))
    window = read(case / "baseline/runs" / (tag + ".json"))["result"][
        "benchmark_window"
    ]
    lo, hi = int(window["start_ros_ns"]), int(window["end_ros_ns"])
    paths = [
        scorepath,
        stage / "window_scores" / (tag + ".json"),
        stage / "metrics" / tag / "window_scores" / (tag + ".json"),
    ]
    path = next((p for p in paths if p is not None and p.exists()), None)
    timeline = read(path).get("timeline", {}) if path else {}
    solved = {}
    withheld = {}
    links = defaultdict(set)
    owners = {}
    for c in timeline.get("candidates", []):
        if c.get("plan") is not None and c.get("raw_ns"):
            n = int(c["plan"])
            key = (c.get("session"), str(c.get("audit_tx")), str(c["raw_ns"]))
            owners[key] = n
            links[n].add(int(c["raw_ns"]))
    with ZipFile(archive) as z:
        for t, row in load_messages(z, "local_planner_summary"):
            if not lo <= t <= hi or not row.get("plan_seq", "").isdigit():
                continue
            n = int(row["plan_seq"])
            if row.get("event") == "scp_solved" and row.get("status") == "solved":
                solved.setdefault(n, t)
            if row.get("event") == "candidate_withheld":
                withheld[n] = next(
                    (
                        row[k]
                        for k in (
                            "candidate_withheld_reason",
                            "candidate_reason",
                            "failure_reason",
                            "reason",
                        )
                        if row.get(k) and row[k] != "none"
                    ),
                    "native_withhold_reason_unreported",
                )
        vbc = defaultdict(list)
        for _, v in load_messages(z, "candidate_vbc_summary"):
            if v.get("trajectory_stamp_ns"):
                vbc[v["trajectory_stamp_ns"]].append(v)
        terminals = {}
        for t, row in load_messages(z, "candidate_admission_status"):
            if row.get("admission_stage") == "terminal":
                identity = (
                    row.get("session"),
                    row.get("sequence"),
                    row.get("raw_candidate_stamp_ns"),
                )
                if all(identity):
                    terminals[identity] = (t, row)
        # Verification outcomes are the verdict source. Use the admitted terminal
        # to recover its session; retain a uniquely identified raw even if that
        # additional recorder missed its terminal transition.
        revs = load_messages(z, "verification_outcome")
        for t, row in revs:
            txn = str(row.get("seq", ""))
            raw = row.get("raw_candidate_stamp_ns")
            # verification.seq and admission.sequence are different counters.
            # A missed/later admission leaves them offset even with no restart.
            # Bind the exact signed/rejected candidate and audited wire instead.
            audited = row.get("audited_trajectory_stamp_ns")
            matches = [
                k
                for k, (_, terminal) in terminals.items()
                if k[2] == raw
                and terminal.get("audited_trajectory_stamp_ns") == audited
                and terminal.get("result") == row.get("result")
            ]
            if len(matches) == 1:
                identity = matches[0]
            else:
                matches = [k for k in owners if k[2] == raw]
                identity = matches[0] if len(matches) == 1 else (None, txn, raw)
            terminals[identity] = (t, row)
        records = []
        for k, (t, v) in terminals.items():
            if not lo <= t <= hi:
                continue
            cls, w = classify(v, vbc)
            records.append(
                dict(
                    session=k[0],
                    transaction=k[1],
                    raw_stamp_ns=k[2],
                    plan=owners.get(k),
                    audited_stamp_ns=v.get("audited_trajectory_stamp_ns"),
                    at_ros_ns=t,
                    **{"class": cls},
                    failure=v.get("failure_kind"),
                    gate=v.get("safety_gate"),
                    witness=w,
                )
            )
    result = summarize(records, solved, links, withheld, lo, hi)
    comparable = any(
        v.get("unified_envelope_sha256") not in (None, "", "none") for _, v in revs
    )
    if not comparable:
        result["certified_q4_solved"] = result["certified_q4_final_reviews"] = None
    result.update(
        g2_speed_envelope_applied=comparable,
        tag=tag,
        timeline_source=str(path) if path else None,
        stage=stage.name,
        unresolved_plan_identity_terminal=sum(v["plan"] is None for v in records),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / (tag + ".json")).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "stage", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--window-score", type=Path)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    for tag in a.tags:
        res = score(a.workspace, a.stage, tag, a.output, a.window_score)
        print(
            tag,
            res["solved_plan_ids"],
            res["terminal_reviews"],
            res["denominator_final_review_dynamic_fraction"],
            flush=True,
        )
