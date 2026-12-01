"""Score one original-protocol 612 window with the 611 time and trajectory-identity conventions."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sys
from zipfile import ZipFile

import numpy as np


def extract(workspace, tag, folder, scratch, frozen_log=None):
    runtime = folder / "baseline/fixed/runtime"
    archive = next(runtime.glob("*live_" + tag + ".zip"))
    cases = runtime / "outputs/cdf_model_ab"
    trace = cases / (tag + "_observation.jsonl")
    scratch.mkdir(parents=True, exist_ok=True)
    members = [
        "run/" + s + ".csv"
        for s in (
            "local_planner_summary",
            "verification_outcome",
            "candidate_admission_status",
            "committed_trajectory",
            "raw_candidate_trajectory",
            "low_level_reference_state",
            "tracker_summary",
            "regime_summary",
        )
    ]
    members += ["logs/low_level_tracker.log", "run/goal_stop_status.json"]
    with ZipFile(archive) as z:
        for m in members:
            with z.open(m) as src, (scratch / Path(m).name).open("wb") as dest:
                shutil.copyfileobj(src, dest)
    info = dict(tag=tag, archive=str(archive), trace=str(trace))
    (scratch / "input.json").write_text(json.dumps(info))
    filtered = scratch / "ros_filtered.log"
    extras = []
    with filtered.open("w") as out:
        for log in sorted((cases / (tag + "_ros_logs")).rglob("rosout.log*")):
            if not log.is_file():
                continue
            for line in log.open(errors="replace"):
                if "] [topics: " not in line:
                    continue
                t = line.partition(" ")[0]
                msg = line.partition("] [topics: ")[2].partition("] ")[2].strip()
                if not re.fullmatch(r"[0-9]+\.[0-9]+", t):
                    continue
                if (
                    "[LocalSparseSCPPlanner] plan " in msg
                    and " started reason=" in msg
                    or "smooth look-ahead replan requested execution_stamp_ns=" in msg
                    or "accepted committed trajectory seq=" in msg
                    or msg.startswith("[SMOOTH_BUSY]")
                    or msg.startswith("[MONITOR_REFUSAL] action=raw_not_resubmitted ")
                ):
                    out.write(t + " " + msg + "\n")
                if msg.startswith(
                    (
                        "[PLAN_BLOCKED]",
                        "[PLAN_START_FAILED]",
                        "[EXECUTION_SEGMENT]",
                        "[SMOOTH_BUSY]",
                    )
                ):
                    extras.append([float(t), msg])
    if frozen_log and filtered.stat().st_size == 0:
        with filtered.open("w") as out:
            for line in frozen_log.read_text().splitlines():
                t, _, msg = line.partition(" ")
                if msg.startswith(
                    (
                        "[PLAN_BLOCKED]",
                        "[PLAN_START_FAILED]",
                        "[EXECUTION_SEGMENT]",
                        "[SMOOTH_BUSY]",
                    )
                ):
                    extras.append([float(t), msg])
                    if msg.startswith("[SMOOTH_BUSY]"):
                        out.write(line + "\n")
                else:
                    out.write(line + "\n")
    return sorted(set((t, msg) for t, msg in extras))


def continuous(episodes):
    spans = []
    for e in episodes:
        if spans and abs(spans[-1][1] - e["wall_from_s"]) < 1e-7:
            spans[-1][1] = e["wall_to_s"]
        else:
            spans.append([e["wall_from_s"], e["wall_to_s"]])
    return spans


def apply_offline_guardrails(
    result, workspace, audit_root, strict_success, elapsed_wall_s
):
    legacy = os.environ.get("CARE_OFFLINE_RELATIVE_GUARDS") == "true"
    directional = os.environ.get("CARE_DIRECTIONAL_GUARDS") == "true"
    if not (legacy or directional):
        return
    from guardrails import apply, read

    if directional:
        from directional_guards import STUDY, apply_to_score

        audit_dir = Path(os.environ.get("CARE_OFFLINE_MOUNT_AUDITS", audit_root / "a2"))
        pool_file = os.environ.get("CARE_OFFLINE_GUARD_POOL")
        if not pool_file:
            pool_file = audit_root / "guardrail_pool.json"
            if not pool_file.is_file():
                pool_file = workspace / STUDY / "612_round2" / "guardrail_pool.json"
    else:
        audit_dir = Path(os.environ["CARE_OFFLINE_MOUNT_AUDITS"])
        pool_file = os.environ["CARE_OFFLINE_GUARD_POOL"]
    audit = read(audit_dir / (result["tag"] + ".json"))
    pool = read(Path(pool_file))
    apply(result, audit, pool, strict_success, elapsed_wall_s)
    if directional:
        apply_to_score(result, audit, pool, strict_success, elapsed_wall_s)


def score(
    workspace, folder, output, scratchbase, tag=None, frozen_log=None, audit_root=None
):
    tag = tag or folder.name
    from handoff_data import load, fields
    from handoff_attribution import dd, pct, LABELS

    scratch = scratchbase / tag
    extras = extract(workspace, tag, folder, scratch, frozen_log)
    d = load(tag)
    summary, out = dd(d, tag)
    info = json.loads((folder / "baseline/runs" / (tag + ".json")).read_text())
    result = info["result"]
    if os.getenv('CARE_DIAGNOSTIC_SCORE_UNRESOLVED')=='true' and 'strict_success' not in result:
        result=dict(result,strict_success=None)
    native_strict_success=result.get('strict_success')
    if 'execution_vbc' not in result and os.getenv('CARE_DIAGNOSTIC_SCORE_UNRESOLVED')=='true':
        from slow_motion_attribution import messages
        with ZipFile(next((folder/'baseline/fixed/runtime').glob('*live_'+tag+'.zip'))) as z:
            audits=list(messages(z,'execution_vbc_summary'))
        if audits:raise ValueError('Execution audit result is absent despite a nonempty stream')
        result=dict(result,execution_vbc=dict(samples=0,records=0,safe=0,unsafe=0,scope='Verified empty recorded execution audit stream'))
    committed = out["trajectories"]
    children = [
        r
        for r in committed
        if r["next_in_window"] and r["next_tracker_accept_wall_s"] is not None
    ]
    ontime = sum(
        r["next_tracker_accept_ros_s"] <= r["brake_ros_s"] + 1e-7 for r in children
    )
    spans = continuous(out["episodes"])
    long = [b - a for a, b in spans if b - a >= 1.0]
    grants = {}
    first = []
    seeds = []
    dedicated = (
        info["actual_environment"].get("CARE_REPLACEMENT_DEDICATED_TICK") == "true"
    )
    first_event = (
        "grant_first_processed" if dedicated else "reservation_first_processed"
    )
    for x in out["replacement_events"]:
        i = x["request_id"]
        if x["event"] == "grant_received":
            grants[i] = x["wall_s"]
        if i in grants and x["event"] == first_event:
            first.append(
                json.loads(x["evidence"])["processing_delay_wall_s"]
                if dedicated
                else x["wall_s"] - grants[i]
            )
        if i in grants and x["event"] == "generation_stable_seed_ready":
            seeds.append(x["wall_s"] - grants[i])
    waits = []
    wait_events = []
    ends = Counter()
    for i, (t, f) in enumerate(d["local"]):
        if f["event"] != "state_evidence_waiting_fresh_state" or not d["inwin"](t):
            continue
        # An alternative request can clear the ticket without an explicit close summary.
        # Such an interval ends by the next plan start and has only an upper bound.
        finish = d["end"]
        reason = "window_end"
        exact = False
        for close, s in d["local"][i + 1 :]:
            if close > d["end"]:
                break
            event = s["event"]
            if event in (
                "state_evidence_fresh_state_retry",
                "state_evidence_context_changed",
                "state_evidence_retry_exhausted_hold",
            ):
                finish = close
                reason = event
                exact = True
                break
            if event in ("plan_started", "state_evidence_waiting_fresh_state"):
                finish = close
                reason = "superseded_before_" + event
                break
        elapsed = d["wall"](finish) - d["wall"](t)
        if exact and elapsed > 0.7:
            if os.getenv('CARE_DIAGNOSTIC_SCORE_UNRESOLVED')!='true':
                raise ValueError("Ambiguous close after the state evidence deadline")
            exact=False
            reason='ambiguous_late_close/'+reason
        wait_events.append(
            dict(
                start_ros_s=t,
                end_ros_s=finish,
                wall_s=elapsed,
                exact=exact,
                reason=reason,
            )
        )
        if exact:
            waits.append(elapsed)
        ends[reason] += 1
    source_cases = d["candidate_by_tx"].values()
    retry_trace = Path(d["info"]["trace"]).with_name(tag + "_continuation.jsonl")
    if retry_trace.is_file():
        audited = (json.loads(l) for l in retry_trace.read_text().splitlines())
        retries = sum(
            x["event"] == "task_prefix_reaudit"
            and d["sm"] <= x["monotonic_s"] <= d["em"]
            for x in audited
        )
    else:
        retries = sum(
            int(c["v"].get("task_prefix_retries", 0))
            for c in source_cases
            if d["inwin"](c["ver"])
        )
    reaudited = sum(
        1
        for c in source_cases
        if d["inwin"](c["ver"]) and sum(x[1] == "vbc" for x in c["events"]) > 1
    )
    blocks = []
    by_reason = Counter()
    time0 = d["b"]["start_wall_unix_s"]
    ratio = d["wallscale"]
    for t, msg in sorted(set((t, msg) for t, msg in extras)):
        if not msg.startswith("[PLAN_BLOCKED]"):
            continue
        f = fields(msg)
        a = max(0.0, (float(f["wall_s_start"]) - time0) * ratio)
        b = min(d["dur"], (float(f["wall_s_end"]) - time0) * ratio)
        if b <= a:
            continue
        row = dict(
            from_wall_s=a,
            to_wall_s=b,
            reason=f["reason"],
            requested=int(f["requested"]),
            epoch=int(f["mode_epoch"]),
        )
        blocks.append(row)
        by_reason[str(row["requested"]) + " " + f["reason"]] += b - a
    # For a missing successor distinguish actual work that delivers that successor from unrelated concurrency.
    by_track = {c["track_seq"]: c for c in committed}
    plans = {p["plan"]: p for p in out["plans"]}
    audits = {c["plan"]: c for c in out["candidates"]}
    measured_states = {
        "startup_before_first_tracker_accept",
        "committed_in_transit",
        "active_reference_above_threshold",
        "accepted_replacement_pending",
        "state_evidence_timeout_since_last_commit",
    }
    evidence = Counter()
    wide = Counter()
    ends_wide = {}
    n_wide = Counter()
    for e in out["episodes"]:
        b = e["wall_to_s"]
        a = e["wall_from_s"]
        cat = "C" if e["C_gate"] else "A" if e["A_temporal"] else e["category"]
        e["category_wide"] = cat
        wide[cat] += b - a
        if abs(ends_wide.get(cat, -10) - a) > 1e-7:
            n_wide[cat] += 1
        ends_wide[cat] = b
        for k in range(int(a), min(len(out["per_second"]), int(np.ceil(b)))):
            sr = out["per_second"][k]
            key = "wide_" + cat
            sr[key] = sr.get(key, 0.0) + max(0.0, min(k + 1, b) - max(k, a))
        if e["category"] != "U":
            continue
        spans = [
            (max(a, z["from_wall_s"]), min(b, z["to_wall_s"]), "P0 " + z["reason"])
            for z in blocks
            if z["from_wall_s"] < b and z["to_wall_s"] > a
        ]
        if sum(h - l for l, h, _ in spans) > b - a + 1e-4:
            raise ValueError("Overlapping native blocked intervals")
        successor = by_track.get(e["track_seq"], {}).get("next_plan")
        if successor in plans:
            p = plans[successor]
            c = audits.get(successor, {})
            for l, h, label in (
                (p["start_wall_s"], p["finish_wall_s"], "next_delivered_plan_running"),
                (
                    c.get("raw_wall_s"),
                    c.get("verdict_wall_s"),
                    "next_delivered_candidate_in_audit",
                ),
            ):
                if l is not None and h is not None and l < b and h > a:
                    spans.append((max(a, l), min(b, h), label))
        edges = sorted({a, b, *[t for l, h, _ in spans for t in (l, h)]})
        tail = (
            e["detail"]
            if e["detail"] in measured_states
            else "unresolved_" + e["detail"]
        )
        for l, h in zip(edges, edges[1:]):
            evidence[
                next((name for x, y, name in spans if x <= (l + h) / 2 < y), tail)
            ] += h - l
    seen = [
        x["fields"]
        for x in d["trace"]
        if x["stage"] == "seen_query" and x["fields"].get("query_status") == "ok"
    ]
    audit_root = audit_root or output.parent
    auditfile = audit_root / "repeated_body" / (tag + "_whole_body.json")
    if not auditfile.is_file():
        auditfile = audit_root / "baseline_audit" / auditfile.name

    def per_window_pose():
        from scipy.spatial.transform import Rotation

        restored = (
            workspace
            / "experiments/unknown_task_lookahead_20261117/revisions/full48_restored"
        )
        sys.path.insert(0, str(restored))
        import search_panel_observation_route as calibration

        _, kin, _, _ = calibration.transforms_and_body()
        with ZipFile(d["info"]["archive"]) as z, z.open("run/ee_target_pose.csv") as f:
            target = list(
                csv.DictReader(
                    line.decode()
                    for line in f
                    if line[0:1].isdigit() or line.startswith(b"%time,")
                )
            )
        ttarget = np.array([int(row["field.header.stamp"]) * 1e-9 for row in target])
        q = d["joints"][
            (d["joints"][:, 0] >= d["start"]) & (d["joints"][:, 0] <= d["end"])
        ][:, :8]
        # The original acceptance protocol checks raw limits with recorder receipt time.
        sys.path.insert(
            0, str(workspace / "experiments/near_prefix_observation_20261106")
        )
        from io_helpers import review_raw

        rawroot = Path(d["info"]["archive"]).parent
        relative = (
            Path("outputs/c5_5_vbc_gcdf_regime")
            / ("phase_e_goal_" + info["case"] + "_live_" + tag)
            / "run"
        )
        if not (rawroot / relative / "joint_states.csv").is_file():
            rawroot = scratch / "raw_protocol"
            (rawroot / relative).mkdir(parents=True, exist_ok=True)
            with ZipFile(d["info"]["archive"]) as z:
                for name in ("joint_states.csv", "rate_limiter_summary.csv"):
                    dest_path = rawroot / relative / name
                    with z.open("run/" + name) as src, dest_path.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
        raw = review_raw(rawroot, dict(case=info["case"], tag=tag), result)
        measured = calibration.review.link_poses(q[:, 1:], ["EE_link"], kin)[:, 0]
        valid_target = np.searchsorted(ttarget, q[:, 0], side="right") - 1
        curve = []
        for i in list(range(0, len(q), 8)) + [len(q) - 1]:
            if valid_target[i] < 0:
                continue
            z = target[valid_target[i]]
            xyz = [float(z["field.pose.position." + x]) for x in "xyz"]
            quat = [float(z["field.pose.orientation." + x]) for x in "xyzw"]
            pose = measured[i]
            angle = (
                Rotation.from_quat(quat).inv() * Rotation.from_matrix(pose[:3, :3])
            ).magnitude()
            curve.append(
                [
                    d["wall"](q[i, 0]),
                    q[i, 0],
                    float(np.linalg.norm(pose[:3, 3] - xyz)),
                    float(angle),
                ]
            )
        return curve, dict(
            samples=raw["samples"],
            outside_raw=raw["outside_raw"],
            max_excess_rad=raw["max_raw_rad"],
        )

    curve, raw = per_window_pose()
    env = info["actual_environment"]
    body = json.loads(auditfile.read_text()) if auditfile.is_file() else None
    timing_enabled = env.get("CARE_HANDOFF_TIMING") == "true"
    segment_log = {
        int(fields(msg)["execution_stamp_ns"]): fields(msg)
        for _, msg in extras
        if msg.startswith("[EXECUTION_SEGMENT]")
    }
    if timing_enabled:
        for c in committed:
            event = segment_log[c["exec_ns"]]
            pre, brake, brake_end, segment_end = [
                float(event[k])
                for k in (
                    "task_execution_prefix_s",
                    "brake_start_s",
                    "brake_end_s",
                    "segment_end_s",
                )
            ]
            if not (
                abs(pre - c["prefix_ros_s"]) < 1e-6
                and abs(brake - pre) < 1e-6
                and abs(brake_end - pre - c["brake_ramp_ros_s"]) < 1e-6
                and abs(segment_end - c["duration_ros_s"]) < 1e-6
            ):
                raise ValueError(
                    "Signed segment boundaries disagree with the recorded trajectory"
                )
    busy = Counter()
    busy_events = []
    for t, msg in extras:
        if d["inwin"](t) and msg.startswith("[SMOOTH_BUSY]"):
            f = fields(msg)
            busy["running" if f["running"] == "1" else "queued"] += 1
            busy_events.append(dict(ros_s=t, **f))
    guards = dict(
        contact_events=len(result["contact_events"]),
        contact_guard_tripped=result["contact_guard"]["tripped"],
        execution_audits=result["execution_vbc"],
        raw_joint_limits=raw,
        policy=env["CARE_VBC_UNKNOWN_POLICY"],
        valid_window=result["valid_window"],
        configured_execution_audits_passed=result["configured_audits_passed"],
        verified_signed_segments=sum(c["exec_ns"] in segment_log for c in committed),
        busy_disposition=dict(busy),
        execution_unknown_violations=(
            0
            if result["execution_vbc"]["records"] > 0
            and not result["execution_vbc"]["unsafe"]
            and env["CARE_VBC_UNKNOWN_POLICY"] == "enforce"
            else None
        ),
        measured_blocker_queries=len(seen),
        confirmed_blocker_seen=sum(bool(x.get("actual_seen")) for x in seen),
        r1_calls=summary["r1"]["calls"],
        r1_directions_published=sum(x["stage"] == "scheduled" for x in d["trace"]),
    )
    if body:
        guards.update(
            body=body["margins"],
            matched_task_tof_packets=body["exact_task_source_packets"],
            task_tof_packets=body["task_packets"],
        )
    own = summary["latency"]["own_committed"]["wall"]
    sd = summary["by_category"]
    metrics = dict(
        M0_60s_qualified=False if not result["strict_success"] else None,
        M1_on_time_fraction=ontime / len(children) if children else None,
        signed_without_tracker_acceptance=d["unaccepted"],
        M1_on_time=ontime,
        M1_eligible=len(children),
        M2_near_static_s=summary["near_static_s"],
        M2_regular_hold_s=summary["overlap_seconds"].get("regular_hold", 0.0),
        M3_count=len(long),
        M3_total_s=sum(long),
        M3_max_s=max(long, default=0.0),
        M4_grant_to_first_s=pct(first),
        M5_grant_to_seed_s=pct(seeds),
        M5_outcomes=summary["replacement"]["outcomes"],
        M6_replacement_static_s=summary["overlap_seconds"].get(
            "replacement_pending", 0.0
        ),
        M7_wait_s=pct(waits),
        M7_episode_count=len(wait_events),
        M7_total_wait_s=sum(waits),
        M7_ends=dict(ends),
        M7_upper_bound_censored_s=sum(
            e["wall_s"] for e in wait_events if not e["exact"]
        ),
        M8_own_commit_s=own,
        M8_task_prefix_retries=retries,
        M8_repeated_vbc_candidates=reaudited,
        M9_mean_committed_prefix_ros_s=(
            float(np.mean([r["prefix_ros_s"] for r in committed])) if committed else None
        ),
        M9_commits=len(committed),
        M9_commits_per_wall_s=len(committed) / d["dur"],
        M10_block_seconds=dict(by_reason),
        M11_final_position_m=result["final_position_error_m"],
        M11_final_orientation_rad=result["final_orientation_error_rad"],
    )
    if result["strict_success"] and body:
        metrics["M0_60s_qualified"] = bool(
            result["configured_audits_passed"]
            and not raw["outside_raw"]
            and all(
                x["samples"] > 0 and not x["unobserved_samples"]
                for x in body["margins"].values()
            )
            and not guards["contact_events"]
            and not result["execution_vbc"]["unsafe"]
            and d["stat"]["success_elapsed_wall_s"] is not None
            and d["stat"]["success_elapsed_wall_s"] <= 60
        )
    output.mkdir(parents=True, exist_ok=True)
    result = dict(
        tag=tag,
        scene=info["configuration"],
        metrics=metrics,
        guards=guards,
        by_source=sd,
        by_time={k: dict(wall_s=wide[k], episodes=n_wide[k]) for k in LABELS},
        residual_evidence_s=dict(evidence),
        unresolved_s=sum(v for k, v in evidence.items() if k.startswith("unresolved_")),
        timing_log=extras,
        signed_segments=[
            segment_log[c["exec_ns"]] for c in committed if c["exec_ns"] in segment_log
        ],
        busy_events=busy_events,
        state_evidence_waits=wait_events,
        blocked_intervals=blocks,
        goal_curve_wall_ros_m_rad=curve,
        timeline=out,
        summary=summary,
    )
    if os.environ.get("CARE_OFFLINE_RELATIVE_GUARDS") == "true":
        from replacement_timing import measure, set_grant_metrics

        set_grant_metrics(metrics, measure(workspace, folder, tag, dedicated))
    apply_offline_guardrails(
        result,
        workspace,
        audit_root,
        native_strict_success,
        d["stat"].get("success_elapsed_wall_s"),
    )
    path = output / (tag + ".json")
    path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print(
        tag,
        metrics["M1_on_time_fraction"],
        metrics["M2_near_static_s"],
        metrics["M3_count"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--original-611",
        action="store_true",
        help="Use the original study directory for the archived clutter run",
    )
    parser.add_argument(
        "--inputs", type=Path, help="Rescore from the durable window_inputs directory"
    )
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    scratch = workspace / ".runtime_tmp/c612metrics"
    os.environ.update(
        CARE_612_WORKSPACE=str(workspace), CARE_612_ANALYSIS_TMP=str(scratch)
    )
    for tag in args.tags:
        study = workspace / ".runtime_tmp" / tag
        if args.original_611 and tag == "full48_sensing_arrival_611_matched":
            study = workspace / "outputs/r1_unknown_task_lookahead_20261117"
        log = (
            args.output.resolve().parent / "baseline_audit" / (tag + "_ros_events.log")
        )
        if args.inputs:
            study = args.inputs.resolve() / tag
            log = study / "native_tracker_events.log"
        score(
            workspace,
            study,
            args.output.resolve(),
            scratch,
            tag,
            log if log.is_file() else None,
            args.inputs.resolve().parent if args.inputs else None,
        )
