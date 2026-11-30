"""Match real final-review owners to their recovery on both clocks."""

import json
from zipfile import ZipFile

from audit_final_failure_recovery import markers
from score_round8_gates import concrete_decision, coverage
from slow_motion_attribution import messages


def project_delays(liveness, events, lo, hi):
    receipts = {}
    complete = {}
    starts = {int(x["plan"]): int(x["ros_ns"]) for x in liveness["actual_starts"]}
    for row in events:
        if row["event"] not in ("F1_FINAL_FAILURE", "F1_FINAL_RESOLVED"):
            continue
        key = tuple(int(row[k]) for k in ("raw", "audit", "seq"))
        (receipts if row["event"] == "F1_FINAL_FAILURE" else complete)[key] = row
    result = []
    for failure in liveness["final_failures"]:
        key = tuple(failure[k] for k in ("raw", "audit", "seq"))
        origin = receipts.get(key)
        stamp = int(origin["ros_ns"]) if origin else failure["ros_ns"]
        if not lo <= stamp <= hi:
            continue
        pair = complete.get(key)
        source = "open_at_window_end"
        resolved = None
        if failure["outcome"] == "actual_plan" and failure["next_plan"] in starts:
            resolved = starts[failure["next_plan"]]
            source = "native_plan_start" if origin else "legacy_verified_plan_start"
        elif failure["outcome"] == "named_terminal" and pair and pair.get("terminal_reason", "none") != "none":
            resolved = int(pair["ros_ns"])
            source = "native_named_terminal"
        if resolved is not None and not stamp <= resolved <= hi:
            source = "unresolved_completion_outside_identity_clock"
            resolved = None
        delay = (resolved - stamp) * 1e-9 if resolved is not None else None
        result.append(
            dict(
                raw=key[0], audit=key[1], seq=key[2], safety_gate=failure["gate"],
                start_ros_ns=stamp, end_ros_ns=resolved, completion=source, plan=failure["next_plan"],
                elapsed_sim_s=delay, elapsed_wall_s=failure["wait_wall_s"],
                within_2_sim_s=delay is not None and delay <= 2,
                lower_bound_sim_s_if_unresolved=(hi - stamp) * 1e-9 if delay is None else None,
            )
        )
    return dict(n=len(result), within_2_sim_s=sum(x["within_2_sim_s"] for x in result), rows=result)


def receipt_delays_and_conditions(archive, liveness, clock, runtime, tag):
    lo = clock["arm_clock_ns"]
    hi = lo + 60_000_000_000
    trial = runtime.parents[2]
    actual = json.loads((trial / "baseline/runs" / (tag + ".json")).read_bytes())["result"]
    window = actual["benchmark_window"]
    final, execution = [], []
    with ZipFile(archive) as z:
        events = markers(runtime, tag, z, window)
        for stamp, row in messages(z, "verification_outcome"):
            if lo <= stamp <= hi and row.get("result") in ("unsafe", "timeout", "protocol_invalid", "reject", "rejected"):
                final.append(dict(ros_ns=stamp, raw=row.get("raw_candidate_stamp_ns"),
                                  audit=row.get("audited_trajectory_stamp_ns"), gate=row.get("safety_gate"),
                                  condition=concrete_decision(row)))
        for stamp, row in messages(z, "execution_vbc_summary"):
            check = row.get("unified_check", "none")
            if lo <= stamp <= hi and (row.get("has_violation") == "1" or check not in ("pass", "none", "")):
                execution.append(dict(ros_ns=stamp, audit=row.get("trajectory_stamp_ns"),
                                      gate=check, condition=concrete_decision(row, True)))
    both = coverage(final + execution)
    return project_delays(liveness, events, lo, hi), dict(
        global_coverage={k: v for k, v in both.items() if k != "rows"},
        candidate=coverage(final), execution=coverage(execution),
    )
