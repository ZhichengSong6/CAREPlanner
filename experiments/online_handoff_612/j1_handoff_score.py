"""Audit each preregistered successor against both the certifier and executing tracker's clocks."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID, states_from_grid
from run_round8_regression import STUDY, load, save, digest
from score_certified_observation import EVENT
from score_oracle_step import nearest_stop
from score_round9_directed import profile_test
from score_start_motion import applied_samples
from slow_motion_attribution import archive_case, messages, rows

# The protocol spells out the rounded reference 12.127 s (the file has more digits).
TIME_LIMIT_S = 12.127 * 1.10


def ledger(n, token, path, parts, events, owners, tracker):
    chosen = [p for p in parts if p["token"] == token and p["path_id"] == path]
    by_step = defaultdict(list)
    for p in chosen:
        by_step[p["segment"]].append(p)
    relevant = [
        e for e in events if e.get("token") == token and e.get("path_id") == path
    ]
    execution = {r["execution_stamp_ns"]: r for r in owners}
    result = []
    for step in range(1, n):
        row = dict(
            predecessor_segment=step - 1,
            successor_segment=step,
            confirmed_prebrake=False,
            successor_prepared_before_contract_brake=False,
            tracker_received_before_braking=False,
            tracker_received_on_brake_boundary=False,
        )
        result.append(row)
        if len(by_step[step]) != 1 or len(by_step[step - 1]) != 1:
            row["reason"] = "missing_or_ambiguous_adjacent_segment"
            continue
        old, new = by_step[step - 1][0], by_step[step][0]
        old_id, new_id = old["execution_stamp_ns"], new["execution_stamp_ns"]
        row.update(
            old_execution_ns=old_id,
            new_execution_ns=new_id,
            successor_raw_ns=new["raw_candidate_stamp_ns"],
            successor_audit_ns=new.get("audited_trajectory_stamp_ns"),
        )
        if not all(p.get("audit_valid") for p in (old, new)):
            row["reason"] = "no_two_checked_native_signatures"
            continue
        old_sub = [
            e
            for e in relevant
            if e["event"] == "submitted"
            and e["segment"] == step - 1
            and e["raw_ns"] == old["raw_candidate_stamp_ns"]
        ]
        new_sub = [
            e
            for e in relevant
            if e["event"] == "submitted"
            and e["segment"] == step
            and e["raw_ns"] == new["raw_candidate_stamp_ns"]
        ]
        prepared = [
            e
            for e in relevant
            if e["event"] == "signed_before_brake"
            and e["segment"] == step
            and e["signed_ns"] == new["signed_ns"]
        ]
        if (
            len(old_sub) != 1
            or len(new_sub) != 1
            or len(prepared) != 1
            or int(new_sub[0]["predecessor_ns"]) != old_id
        ):
            row["reason"] = "staging_or_predecessor_owner_unproven"
            continue
        duration = round(old_sub[0]["prefix_s"] * 1.0e9)
        at = old_id + duration
        cutover = old_id + round(old_sub[0].get("advance_s",old_sub[0]["prefix_s"])*1e9)
        if cutover>at or int(new_sub[0]["handoff_ns"]) != cutover or int(prepared[0]["handoff_ns"]) != cutover:
            row["reason"] = "different_certified_handoff_instant"
            continue
        row.update(
            signed_ns=new["signed_ns"],
            contract_brake_ns=at,
            planned_cutover_ns=cutover,
            successor_prepared_before_contract_brake=bool(new["signed_ns"] < cutover <= at),
        )
        o, p = execution.get(old_id), execution.get(new_id)
        if o is None or p is None:
            row["reason"] = "no_tracker_acceptance"
            continue
        # tracker control starts at its callback's captured time. Strings are
        # rounded to six significant digits; all clocks here use a 1 ms ODE grid.
        starts = {
            t - round(phase * 1e3) * 1_000_000 for t, phase in tracker.get(old_id, [])
        }
        next_starts = {
            t - round(phase * 1e3) * 1_000_000 for t, phase in tracker.get(new_id, [])
        }
        if len(starts) != 1 or len(next_starts) != 1:
            row["reason"] = "tracker_execution_origin_unresolved"
            continue
        old_start = starts.pop()
        new_start = next_starts.pop()
        actual_brake = old_start + duration
        arrival = p["received_ns"]
        row.update(
            old_tracker_start_ns=old_start,
            new_tracker_start_ns=new_start,
            successor_received_log_ns=arrival,
            real_predecessor_brake_ns=actual_brake,
            tracker_slack_ms=(actual_brake - new_start) / 1.0e6,
            tracker_received_before_braking=bool(new_start < actual_brake),
            tracker_received_on_brake_boundary=bool(new_start == actual_brake),
            callback_to_accept_log_ms=(arrival - new_start) / 1.0e6,
            predecessor_actuated=bool(old.get("applied")),
            successor_actuated=bool(new.get("applied")),
        )
        row["confirmed_prebrake"] = bool(
            old.get("applied")
            and new.get("applied")
            and row["successor_prepared_before_contract_brake"]
            and new_start < actual_brake
        )
        row["reason"] = (
            "verified"
            if row["confirmed_prebrake"]
            else (
                "one_or_both_physical_commands_unproven"
                if not (old.get("applied") and new.get("applied"))
                else "at_brake_boundary"
                if new_start == actual_brake
                else "late_handoff"
            )
        )
    return result


def reviews_and_profiles(expected, events, verdicts, digests):
    submitted = defaultdict(list)
    for e in events:
        if e["event"] == "submitted":
            submitted[int(e["raw_ns"])].append(e)
    receipts = []
    for clock, verdict in verdicts:
        owners = submitted.get(int(verdict.get("raw_candidate_stamp_ns", 0) or 0), [])
        if len(owners) != 1:
            continue
        owner = owners[0]
        keys = (
            "result",
            "committed",
            "execution_stamp_ns",
            "safety_gate",
            "failure_kind",
            "state_evidence_subreason",
            "unified_check",
            "verification_age_s",
            "wrist_evidence",
        )
        row = {k: verdict.get(k) for k in keys}
        row.update(
            received_ros_ns=clock,
            token=owner["token"],
            path_id=owner["path_id"],
            segment=owner["segment"],
            raw_ns=owner["raw_ns"],
            submission_event_ros_ns=owner.get("ros_ns"),
            predecessor_execution_ns=owner.get("predecessor_ns"),
            scheduled_handoff_ns=owner.get("handoff_ns"),
        )
        if owner.get("ros_ns"):
            row["submit_to_received_outcome_ms"] = (clock - owner["ros_ns"]) * 1e-6
        if owner.get("ros_ns") and owner.get("handoff_ns"):
            row["handoff_lead_at_submission_ms"] = (
                owner["handoff_ns"] - owner["ros_ns"]
            ) * 1e-6
            row["outcome_observed_after_handoff_ms"] = (
                clock - owner["handoff_ns"]
            ) * 1e-6
        try:
            row["wrist_evidence"] = json.loads(row["wrist_evidence"])
        except (ValueError, TypeError):
            pass
        receipts.append(row)
    profiles = []
    for event in events:
        if event["event"] != "timed_profile":
            continue
        rec = event["record"]
        result = profile_test(expected, rec, {}, len(rec["segments"]))
        result.update(
            token=event["token"],
            map_ns=rec["map_ns"],
            clock_ns=event["ros_ns"],
            native_map_hash_attested=rec["map_sha256"]
            in digests.get(rec["map_ns"], ()),
            segment_count=len(rec["segments"]),
            independent_of_actuation=True,
        )
        profiles.append(result)
    transitions = [
        {
            k: v
            for k, v in e.items()
            if k
            in (
                "event",
                "ros_ns",
                "token",
                "path_id",
                "reason",
                "matches_registered",
                "prior_execution_ns",
                "prior_path_id",
            )
        }
        for e in events
        if e["event"]
        in (
            "audit_or_lease_failed",
            "returned_to_normal",
            "released",
            "registered_retry_profile",
            "registered_retry_refused",
        )
    ]
    return dict(
        reviews=receipts, full_native_curves=profiles, recovery_transitions=transitions
    )


def assess(root, arm, repeat, output=None, execution_profile=None):
    out = output or root / STUDY / "612_round10/j1" / ("i3" + arm)
    case = next(
        x for x in load(out / "attempts" / (str(repeat) + ".json")) if x["valid"]
    )
    tag = case["tag"]
    record = load(out / (tag + "_result.json"))
    reg = load(out / "preregistration.json")["forecasts"][repeat - 1]
    if execution_profile is not None:
        if digest(execution_profile) != reg["execution_profile_sha256"]:
            raise ValueError("Grouped profile differs from the registered execution geometry")
        expected = load(execution_profile)
    else:
        expected = load(Path(reg["profile"]))
    n = len(expected["segments"])
    if arm == "b" and n != 50:
        raise ValueError("The registered 20623 curve must have all 50 segments")
    motion = load(out / (tag + "_start_motion.json"))
    _, archive, _ = archive_case(root, tag)
    if (
        digest(archive) != record["archive_sha256"]
        or motion["archive_sha256"] != record["archive_sha256"]
    ):
        raise ValueError("Cannot combine different physical episodes")
    clocks = defaultdict(list)
    with ZipFile(archive) as z:
        for _, t in messages(z, "tracker_summary"):
            if (
                t.get("execution_state") == "EXECUTING"
                and t.get("source") == "active_trajectory"
                and t.get("execution_stamp_ns")
            ):
                clocks[int(t["execution_stamp_ns"])].append(
                    (int(t["sample_ros_ns"]), float(t["phase_s"]))
                )
        device = np.column_stack(
            applied_samples(
                rows(z, "actuator_watchdog_state"),
                "field.header.stamp",
                "field.applied_velocity",
            )
        )
        events = []
        grid_hashes = defaultdict(set)
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            for _, m, _ in bag.read_messages(topics=[EVENT]):
                events.append(json.loads(m.data))
            requested = {
                e["record"]["map_ns"] for e in events if e["event"] == "timed_profile"
            }
            for _, m, _ in bag.read_messages(topics=[GRID]):
                ns = m.header.stamp.to_nsec()
                if ns in requested:
                    grid_hashes[ns].add(
                        hashlib.sha256(states_from_grid(m).tobytes()).hexdigest()
                    )
        native = reviews_and_profiles(
            expected, events, messages(z, "verification_outcome"), grid_hashes
        )
    sessions = []
    all_rows = []
    phys = out / (tag + "_physical.npz")
    q1 = np.asarray(load(Path(reg["spec"]))["q1_star"])
    with np.load(phys) as f:
        t = f["t_ns"]
        speed = np.max(abs(f["dq"]), axis=1)
        dist = np.linalg.norm(f["q"] - q1, axis=1)
    for s in record["sessions"]:
        rate = s["certified_path_comparison"]
        token = s["token"]
        path = rate.get("observed_path_id")
        if execution_profile is not None:
            exact = [p for p in native["full_native_curves"] if p["token"]==token and p["observed_path_id"]==path]
            rate = exact[0] if len(exact)==1 else {}
        parts = record["issued_parts"]
        xs = ledger(n, token, path, parts, events, motion["owners"], clocks)
        all_rows.extend(dict(token=token, path_id=path, **x) for x in xs)
        cmd = (s.get("first_owned_command") or {}).get("t_ns")
        owned = [p for p in parts if p["path_id"] == path and token == p["token"]]
        last = [
            p
            for p in owned
            if p["segment"] == n - 1 and p.get("audit_valid") and p.get("applied")
        ]
        settled = None
        if cmd is not None and len(last) == 1:
            final = last[0]["execution_stamp_ns"]
            end = min(
                [
                    r["observed_end_ns"]
                    for r in motion["owners"]
                    if r["execution_stamp_ns"] == final
                ]
                + [s["end_ns"]]
            )
            settled = nearest_stop(t, speed, device, dist, max(cmd, final), end, True)
        elapsed = (settled - cmd) * 1e-9 if settled is not None else None
        start_ms = (
            (cmd - s["first_signed_ns"]) / 1.0e6
            if cmd is not None and s["first_signed_ns"]
            else None
        )
        verified = sum(x["confirmed_prebrake"] for x in xs)
        actual = s.get("elapsed_to_first_writer_fused_s")
        forecast = reg["first_predicted_fused_s"]
        pieces_equal = bool(
            rate.get("curve", {}).get("matched")
            and rate.get("table_sha_equal")
            and rate.get("native_snapshot_verified")
            and rate.get("max_vertex_error_rad") is not None
            and rate["max_vertex_error_rad"] <= 1e-6
        )
        complete = s.get("native_end", {}).get("event") == "certified_path_complete"
        passes = bool(
            complete
            and pieces_equal
            and verified == n - 1
            and elapsed is not None
            and elapsed <= TIME_LIMIT_S
            and record["safety_pass"]
            and start_ms is not None
            and 0 <= start_ms <= 100
            and s.get("all_owned_geometry_and_audits_pass")
            and s.get("forecast_evaluation") == "scored"
            and s.get("mission_success")
            and actual is not None
            and abs(actual - forecast) <= 0.5
        )
        sessions.append(
            dict(
                token=token,
                path_id=path,
                staged_prebrake=sum(
                    x["successor_prepared_before_contract_brake"] for x in xs
                ),
                tracker_strict_prebrake=verified,
                exact_boundary=sum(x["tracker_received_on_brake_boundary"] for x in xs),
                required=n - 1,
                signed_and_audited=len([p for p in owned if p.get("audit_valid")]),
                physical_owners=sum(bool(p.get("applied")) for p in owned),
                registered_curve_and_knots_match=pieces_equal,
                actual_first_command_ns=cmd,
                first_signed_to_motion_ms=start_ms,
                settled_with_final_owner_ns=settled,
                first_motion_to_final_rest_s=elapsed,
                native_end=s.get("native_end"),
                native_completed=complete,
                bound_total_s=TIME_LIMIT_S,
                expected_writer_s=forecast,
                actual_writer_fused_s=actual,
                original_prediction_error_s=None
                if actual is None
                else actual - forecast,
                max_P1_rad=s["geometry_p1_max_rad"],
                within_blind_prediction=bool(s.get("mission_success")),
                P3=passes if arm == "b" else None,
            )
        )
    if not sessions:
        all_rows = ledger(n, None, None, [], [], [], {})
    out_json = dict(
        tag=tag,
        arm=arm,
        archive_sha256=record["archive_sha256"],
        registered_profile_sha256=reg["profile_sha256"],
        required_handoffs=n - 1,
        sessions=sessions,
        observed_return_events=record["certifier_events"],
        candidate_review_and_profiles=native,
        first_write_evidence_file=tag + "_target_rays.json",
        missing_physics_ticks=record["missing_physics_ticks"],
        whole_window_min_d_m=record["whole_window_min_d_m"],
        safety_audit_unsafe=record["safety_audit_unsafe"],
        P3=any(s["P3"] for s in sessions) if arm == "b" else None,
        protocol_mission_success=record["mission_success"],
    )
    save(out / (tag + "_handoffs.json"), out_json)
    with (out / (tag + "_handoffs.csv")).open("w", newline="") as f:
        fields = list(dict.fromkeys(k for r in all_rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    return out_json
