"""Match real final-review owners to their recovery on both clocks."""

import json
import math
from collections import defaultdict
from zipfile import ZipFile

from audit_final_failure_recovery import markers
from score_round8_gates import concrete_decision, coverage
from slow_motion_attribution import messages


PROOF_KEY = ("map_stamp_ns", "unified_check", "blocker_cell", "native_joint_stamp_ns")
NUMERICAL = ("unified_distance_lower_m", "unified_predicted_min_m", "unified_planning_reserve_m", "unified_h_m")
SUBCONDITION_SCHEMA = "round11_native_geometry_and_visibility_v2"


def native_geometry(row):
    result = {k: row.get(k) for k in (
        "unified_check", "unified_link", "blocker", "blocker_cell", "map_stamp_ns",
        "native_grid_stamp_ns", "native_joint_stamp_ns", "native_state_subcondition",
    )}
    for name in NUMERICAL:
        try:
            number = float(row[name])
            result[name] = number if math.isfinite(number) else None
        except (TypeError, KeyError, ValueError):
            result[name] = None
    return result


def visibility_rejection(row):
    """Recover the actual temporal counterexample retained by older exact-VBC versions."""
    if row.get("safety_gate") != "vbc" or row.get("result") != "unsafe":
        return None
    from round11_unknown_blockers import evidence

    packet = evidence(row)
    if not packet or not isinstance(packet.get("required_margin_s"), (int, float)):
        return None
    for witness in packet["violations"]:
        if not isinstance(witness, dict):
            continue
        link, point = witness.get("sweeping_link"), witness.get("point")
        if not link or not isinstance(point, list) or len(point) != 3:
            continue
        sweep, latest = witness.get("sweep_s"), witness.get("latest_see_s")
        if any(not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in [sweep, latest, packet["required_margin_s"]] + point):
            continue
        if abs(sweep - packet["required_margin_s"] - latest) > 1e-6:
            continue
        if (witness.get("see_eval_k") == -1 and witness.get("see_s") is None
                and witness.get("nominally_visible") is False):
            condition = "vbc_no_observation_before_swept_body_deadline"
        elif isinstance(witness.get("see_s"), (int, float)) and witness["see_s"] > latest:
            condition = "vbc_observation_later_than_swept_body_deadline"
        else:
            continue
        return dict(condition=condition, audited_stamp=row["audited_trajectory_stamp_ns"],
                    bundle=packet.get("bundle_seq"), link=link, point=point, sweep_s=sweep,
                    required_margin_s=packet["required_margin_s"], latest_see_s=latest,
                    see_s=witness.get("see_s"), see_eval_k=witness.get("see_eval_k"))
    return None


def diagnosed(row, native, execution=False):
    gate = row.get("unified_check" if execution else "safety_gate")
    check = row.get("unified_check")
    if gate in ("state_evidence", "state_evidence_retry") or check == "state_evidence":
        return concrete_decision(row, execution)
    if check in ("monitor_infeasible", "tracking_clearance"):
        proof = native_geometry(native or {})
        d = proof["unified_distance_lower_m"]
        stop = proof["unified_predicted_min_m"]
        h = proof["unified_h_m"]
        r = proof["unified_planning_reserve_m"]
        if check == "monitor_infeasible" and None not in (stop,h) and stop < h:
            return "stop_sweep_below_h"
        if check == "tracking_clearance" and None not in (d,r) and d < r:
            return "tracking_clearance_below_required"
        return None
    if check == "unsupported_speed":
        return "uncalibrated_speed"
    if not execution and gate == "vbc_protocol" and row.get("vbc_protocol_reason") not in (
        None, "", "none", "unknown", "vbc_protocol",
    ):
        return row["vbc_protocol_reason"]
    return concrete_decision(row, execution)


def matched_proof(row, candidates):
    stamp = row.get("audited_trajectory_stamp_ns")
    if not row.get("map_stamp_ns", "").isdigit():
        return {}
    choices = {
        json.dumps(native_geometry(native), sort_keys=True)
        for native in candidates.get(stamp, [])
        if all(row.get(k) == native.get(k) for k in PROOF_KEY if row.get(k) not in (None, "none", ""))
    }
    return json.loads(next(iter(choices))) if len(choices) == 1 else {}


def project_delays(liveness, events, lo, hi, published_failures=None):
    from audit_final_failure_recovery import native_recovery_wall_seconds

    receipts = {}
    complete = {}
    starts = {int(x["plan"]): x for x in liveness["actual_starts"]}
    for row in events:
        if row["event"] == "F1_PLAN_STARTED":
            starts[int(row["plan"])] = row
        if row["event"] not in ("F1_FINAL_FAILURE", "F1_FINAL_RESOLVED"):
            continue
        key = tuple(int(row[k]) for k in ("raw", "audit", "seq"))
        (receipts if row["event"] == "F1_FINAL_FAILURE" else complete)[key] = row
    failures = liveness["final_failures"]
    if published_failures is not None:
        original = {(x["raw"], x["audit"], x["seq"]): x for x in failures}
        failures = []
        for f in published_failures:
            identity = tuple(int(f[k]) for k in ("raw", "audit", "seq"))
            fallback = dict(raw=identity[0], audit=identity[1], seq=identity[2], gate=f["gate"],
                            ros_ns=f["ros_ns"], outcome="censored_window", next_plan=None, wait_wall_s=None)
            failures.append(original.get(identity, fallback))
    result = []
    for failure in failures:
        key = tuple(failure[k] for k in ("raw", "audit", "seq"))
        origin = receipts.get(key)
        stamp = int(origin["ros_ns"]) if origin else failure["ros_ns"]
        if not lo <= stamp <= hi:
            continue
        pair = complete.get(key)
        source = "open_at_window_end"
        resolved = None
        plan = failure["next_plan"]
        wall = failure["wait_wall_s"]
        if pair and origin:
            plan = int(pair["next_plan"]) if pair.get("outcome") == "actual_plan" else None
            if plan is not None and plan in starts and starts[plan].get("goal") != origin.get("goal"):
                raise ValueError("Resolved plan does not own this goal")
            wall = native_recovery_wall_seconds(origin, pair)
        if plan is not None and plan in starts and (pair or failure["outcome"] == "actual_plan"):
            resolved = int(starts[plan]["ros_ns"])
            source = "native_plan_start" if origin else "legacy_verified_plan_start"
        elif pair and origin and pair.get("outcome") == "named_terminal" and pair.get("terminal_reason", "none") != "none":
            resolved = int(pair["ros_ns"])
            source = "native_named_terminal"
        if resolved is not None and not stamp <= resolved <= hi:
            source = "unresolved_completion_outside_identity_clock"
            resolved = None
        delay = (resolved - stamp) * 1e-9 if resolved is not None else None
        result.append(
            dict(
                raw=key[0], audit=key[1], seq=key[2], safety_gate=failure["gate"],
                start_ros_ns=stamp, end_ros_ns=resolved, completion=source, plan=plan,
                elapsed_sim_s=delay, elapsed_wall_s=wall if delay is not None else None,
                within_2_sim_s=delay is not None and delay <= 2,
                lower_bound_sim_s_if_unresolved=(hi - stamp) * 1e-9 if delay is None else None,
            )
        )
    right_censored = sum(
        x["elapsed_sim_s"] is None and x["lower_bound_sim_s_if_unresolved"] < 2
        for x in result
    )
    return dict(source_clock_schema=2, n=len(result),
                within_2_sim_s=sum(x["within_2_sim_s"] for x in result),
                right_censored_before_2_sim_s=right_censored, rows=result)


def receipt_delays_and_conditions(archive, liveness, clock, runtime, tag):
    lo = clock["arm_clock_ns"]
    hi = lo + 60_000_000_000
    trial = runtime.parents[2]
    actual = json.loads((trial / "baseline/runs" / (tag + ".json")).read_bytes())["result"]
    window = actual["benchmark_window"]
    final, execution = [], []
    with ZipFile(archive) as z:
        events = markers(runtime, tag, z, window)
        candidates, execution_owners = defaultdict(list), defaultdict(set)
        for _, native in messages(z, "candidate_vbc_summary"):
            if native.get("unified_check") in ("tracking_clearance", "monitor_infeasible"):
                candidates[native.get("trajectory_stamp_ns")].append(native)
        if "run/execution_audit_identity.csv" in z.namelist():
            for _, identity in messages(z, "execution_audit_identity"):
                if identity.get("execution_stamp_ns", "").isdigit():
                    execution_owners[identity.get("audit_trajectory_stamp_ns")].add(int(identity["execution_stamp_ns"]))
        for stamp, row in messages(z, "verification_outcome"):
            if lo <= stamp <= hi and row.get("result") in ("unsafe", "timeout", "protocol_invalid", "reject", "rejected"):
                native = matched_proof(row, candidates)
                visibility = visibility_rejection(row)
                final.append(dict(ros_ns=stamp, seq=row.get("seq"), raw=row.get("raw_candidate_stamp_ns"),
                                  audit=row.get("audited_trajectory_stamp_ns"), gate=row.get("safety_gate"),
                                  original_subcondition=row.get("failure_subcondition"), geometry=native,
                                  bound_visibility_counterexample=visibility,
                                  condition=diagnosed(row, native) or (visibility["condition"] if visibility else None)))
        for stamp, row in messages(z, "execution_vbc_summary"):
            check = row.get("unified_check", "none")
            if lo <= stamp <= hi and (row.get("has_violation") == "1" or check not in ("pass", "none", "")):
                execution.append(dict(ros_ns=stamp, audit=row.get("trajectory_stamp_ns"),
                                      execution_owners=sorted(execution_owners.get(row.get("trajectory_stamp_ns"), [])),
                                      gate=check, geometry=native_geometry(row), condition=diagnosed(row, row, True)))
    both = coverage(final + execution)
    return project_delays(liveness, events, lo, hi, final), dict(
        schema=SUBCONDITION_SCHEMA,
        global_coverage={k: v for k, v in both.items() if k != "rows"},
        candidate=coverage(final), execution=coverage(execution),
    )


def refresh(root, stage):
    from run_round8_regression import STUDY, digest, load, save

    folder = root / STUDY / "612_round11" / stage
    for path in sorted((folder / "metrics").glob("*/metrics.json")):
        measure = load(path)
        if measure["S7"].get("schema") == SUBCONDITION_SCHEMA:
            continue
        tag = measure["tag"]
        runtime = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
        archive = next(runtime.glob("*live_" + tag + ".zip"))
        if digest(archive) != measure["archive_sha256"]:
            raise ValueError("Measured archive has changed: " + tag)
        delays, result = receipt_delays_and_conditions(archive, measure["L1_L2"], measure["clock"], runtime, tag)
        save(path.parent / "review_latency_and_reasons.json", dict(delays=delays, conditions=result))
        measure.update(S7=result, L2_simulation=delays)
        save(path, measure)
        print(tag, result["execution"]["reasons"], flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--stage", choices=("b", "c5", "c5r"), default="b")
    args = p.parse_args()
    refresh(args.workspace.resolve(), args.stage)
