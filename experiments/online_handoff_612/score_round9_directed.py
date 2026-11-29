"""Join each I3 certified owner to its applied command, closest UNKNOWN and original finite ToF write."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from audit_oracle_target_rays import inspect as raw_rays
from audit_viewpoint_windows import audit
from brake_start_trials import joint_limits
from calibrate_tracking_envelope import MODEL
from monitor_grid_replay import GRID, states_from_grid
from run_round9_directed import GEOMETRY_TOL_RAD, TARGETS, digest, load, paths, save
from score_certified_observation import (
    COMMITTED,
    EVENT,
    trajectory_digest,
    verify_segment,
)
from certified_path_contract import canonical
from score_execution_recovery import physical_nonzero
from score_hard_floor import RobotGeometry, score as hard_floor
from score_oracle_step import nearest_stop
from score_start_motion import applied_samples, score as start_motion
from slow_motion_attribution import archive_case, messages, rows


def curve_hash(source):
    return hashlib.sha256(
        canonical({k: v for k, v in source.items() if k != "path_id"}).encode()
    ).hexdigest()


def compare_segments(truth, live):
    """Geometry tolerance is P1's 1 microradian. Time tolerance is ROS wire resolution."""
    if len(truth) != len(live):
        return dict(
            matched=False,
            reason="segment_count",
            expected=len(truth),
            observed=len(live),
        )
    maxima = np.zeros(4)
    for a, b in zip(truth, live):
        if any(a[k] != b[k] for k in ("edge", "index", "final")) or len(
            a["points"]
        ) != len(b["points"]):
            return dict(
                matched=False, reason="different_knots_or_edge", segment=a["index"]
            )
        maxima[0] = max(
            maxima[0],
            abs(a["prefix_s"] - b["prefix_s"]),
            abs(a["brake_end_s"] - b["brake_end_s"]),
        )
        for ka, kb in zip(a["points"], b["points"]):
            for i in range(4):
                data = np.asarray(ka[i])
                actual = np.asarray(kb[i])
                if data.shape != actual.shape or not np.all(np.isfinite(actual)):
                    return dict(
                        matched=False,
                        reason="invalid_timed_profile_knot",
                        segment=a["index"],
                    )
                maxima[i] = max(maxima[i], float(np.max(abs(data - actual))))
    finite = bool(np.isfinite(maxima).all())
    return dict(
        matched=bool(
            finite and maxima[0] <= 1.01e-9 and (maxima[1:] <= GEOMETRY_TOL_RAD).all()
        ),
        reason="full_numeric_comparison",
        max_time_s=float(maxima[0]),
        max_q_rad=float(maxima[1]),
        max_dq_rad_s=float(maxima[2]),
        max_ddq_rad_s2=float(maxima[3]),
    )


def profile_test(expected, record, pieces, declared_count):
    a = np.asarray(expected["vertices"])
    b = np.asarray(record["vertices"])
    error = float(abs(a - b).max()) if a.shape == b.shape else None
    same_metadata = expected["envelope_sha256"] == record["envelope_sha256"]
    map_equal = expected["map_sha256"] == record["map_sha256"]
    # The producer hashes every prefix, brake and hold, plus its live native map stamp.
    # Only the metadata of this actual binding may be substituted; never substitute
    # new samples in the frozen measurement.
    adjusted = dict(record, segments=expected["segments"])
    digits = curve_hash(adjusted) == record["path_id"]
    if digits:
        curve = dict(
            matched=True,
            reason="complete_parameterization_digest_equal_after_metadata_binding",
        )
    elif "segments" in record and curve_hash(record) == record["path_id"]:
        curve = compare_segments(expected["segments"], record["segments"])
    elif set(pieces) == set(range(declared_count)) and declared_count == len(
        expected["segments"]
    ):
        curve = compare_segments(
            expected["segments"], [pieces[i] for i in range(declared_count)]
        )
    else:
        curve = dict(
            matched=False,
            reason="complete_profile_differs_or_unobservable",
            observed_piece_indices=sorted(pieces),
        )
    return dict(
        matched=bool(
            map_equal
            and same_metadata
            and error is not None
            and error <= GEOMETRY_TOL_RAD
            and curve["matched"]
        ),
        map_sha_equal=map_equal,
        table_sha_equal=same_metadata,
        max_vertex_error_rad=error,
        expected_map_sha256=expected["map_sha256"],
        observed_map_sha256=record["map_sha256"],
        expected_path_id=expected["path_id"],
        observed_path_id=record["path_id"],
        curve=curve,
    )


def first_write(history, begin, end, proofs):
    before = [r for r in history if r[0] <= begin]
    if not before or before[-1][1] != 0:
        return None, [], False
    prior = before[-1][0]
    for stamp, state in history:
        if not begin < stamp <= end:
            continue
        if state:
            # A later confirmed packet cannot establish who made the first transition.
            earliest = [
                p
                for p in proofs
                if p["replay"]["qualified"] and prior < p["evidence"]["map_ns"] <= stamp
            ]
            return (
                dict(stamp_ns=stamp, state=state, previous_unknown_ns=prior),
                earliest,
                True,
            )
        prior = stamp
    return None, [], True


def verified_negative(rays, history, cmd_ns, settled_ns, end):
    if not cmd_ns or not settled_ns or end < cmd_ns + 20_000_000_000:
        return False
    heads = rays.get("physical_head_coverage", {})
    after = [t for t, v in history if cmd_ns <= t <= end]
    if not after:
        return False
    coverage = np.diff([cmd_ns, *after, end])
    return bool(
        set(heads) == {str(i) for i in range(8)}
        and all(h["last_ns"] >= settled_ns for h in heads.values())
        and not rays.get("adapter_tokens_missing_archived_pair")
        and rays.get("original_head_frames_without_adapter_pair") == 0
        and max(coverage) <= 100_000_000
        and not any(v for t, v in history if cmd_ns <= t <= end)
    )


def decide(
    arm,
    forecast,
    source_ok,
    actual_write,
    write_ns,
    cmd,
    signed_ns,
    negative,
    common,
    arrival,
):
    delay = (write_ns - cmd) / 1e9 if cmd is not None and write_ns is not None else None
    signed_ms = (
        (cmd - signed_ns) / 1e6 if cmd is not None and signed_ns is not None else None
    )
    predicted = forecast["first_predicted_fused_s"]
    diff = (delay - predicted) if delay is not None and predicted is not None else None
    if forecast["predicted_write"] is None:
        match = None
    else:
        match = (
            actual_write and diff is not None and delay >= 0 and abs(diff) <= 0.5
            if forecast["predicted_write"]
            else not actual_write and negative
        )
    agreement = bool(common and source_ok and cmd and match)
    b = bool(
        agreement and actual_write and signed_ms is not None and 0 <= signed_ms <= 100
    )
    return dict(
        first_write_from_owned_command_s=delay,
        predicted_from_command_s=predicted,
        signed_to_first_applied_ms=signed_ms,
        actual_minus_prediction_s=diff,
        observed_write=actual_write,
        negative_complete=negative,
        observed_result_matches_timing=match,
        forecast_qualified=agreement,
        O5=(b if arm == "b" else None),
        O4=(agreement if arm == "c" else None),
        mission_success=b if arm == "b" else bool(agreement and arrival),
    )


def bound_parts(events, issued, verdicts, applied, table_sha):
    bounds = {
        (e["token"], e["record"]["path_id"]): e
        for e in events
        if e["event"] == "path_bound"
    }
    for event in events:
        if event["event"] != "timed_profile":
            continue
        key = event["token"], event["path_id"]
        record = event["record"]
        if (
            key in bounds
            and record.get("path_id") == key[1]
            and curve_hash(record) == key[1]
        ):
            if {k: v for k, v in record.items() if k != "segments"} == bounds[key][
                "record"
            ]:
                bounds[key] = dict(bounds[key], record=record)
    proposed = {e["raw_ns"]: e for e in events if e["event"] == "submitted"}
    parts = []
    for e in events:
        if e["event"] != "committed":
            continue
        raw = e["raw_ns"]
        owner = e["execution_ns"]
        path = e["path_id"]
        token = e["token"]
        out = dict(
            token=token,
            path_id=path,
            segment=e["segment"],
            raw_candidate_stamp_ns=raw,
            execution_stamp_ns=owner,
            signed_ns=e["signed_ns"],
            audit_valid=False,
        )
        parts.append(out)
        b = bounds.get((token, path))
        desc = proposed.get(raw)
        live = issued.get(owner)
        v = verdicts.get((raw, owner), [])
        if not (b and desc and live is not None and v) or any(
            desc[k] != e[k] for k in ("path_id", "segment", "token", "curve_sha256")
        ):
            out["reason"] = "missing_or_mismatched_bound_submitted_signed_identity"
            continue
        audits = {
            int(s["audited_trajectory_stamp_ns"])
            for s in v
            if s.get("unified_check") == "pass"
            and s.get("unified_envelope_sha256") == table_sha
            and s.get("result") == "safe"
            and s.get("committed") == "1"
        }
        if len(audits) != 1 or 0 in audits:
            out["reason"] = "no_unique_safe_full_review"
            continue
        try:
            p1 = verify_segment(b["record"], desc, live)
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            out["reason"] = str(exc)
            continue
        out.update(
            audit_valid=True,
            audited_trajectory_stamp_ns=audits.pop(),
            path_error_rad=p1,
            curve_sha256=trajectory_digest(live),
            applied=applied.get(owner),
        )
        piece = dict(
            index=desc["segment"],
            edge=desc["edge"],
            prefix_s=desc["prefix_s"],
            brake_end_s=desc["brake_end_s"],
            final=desc["segment"] + 1 == b["segments"],
            points=[],
        )
        for p in live.points:
            piece["points"].append(
                [
                    p.time_from_start.to_nsec() / 1e9,
                    list(p.positions),
                    list(p.velocities),
                    list(p.accelerations),
                ]
            )
        out["_piece"] = piece
    acknowledged = {
        (p["raw_candidate_stamp_ns"], p["execution_stamp_ns"]) for p in parts
    }
    for (raw, owner), reviews in verdicts.items():
        if raw not in proposed or (raw, owner) in acknowledged:
            continue
        if not any(v.get("committed") == "1" for v in reviews):
            continue
        desc = proposed[raw]
        parts.append(
            dict(
                token=desc["token"],
                path_id=desc["path_id"],
                segment=desc["segment"],
                raw_candidate_stamp_ns=raw,
                execution_stamp_ns=owner,
                signed_ns=owner,
                audit_valid=False,
                reason="actual_safety_commit_without_certified_owner_ack",
            )
        )
    return bounds, parts


def score(root, arm, repeat):
    from blind_directed_prediction import seal

    stage, out, spec = paths(root, arm)
    reg = load(out / "preregistration.json")
    forecast = reg["forecasts"][repeat - 1]
    attempts = load(out / "attempts" / (str(repeat) + ".json"))
    valid = [r for r in attempts if r["valid"]]
    if len(valid) != 1:
        raise ValueError(
            "An arm-confirmed window with complete world contacts is required"
        )
    window = valid[0]
    tag = window["tag"]
    if (
        digest(out / "preregistration.json") != window["preregistration_sha256"]
        or digest(out / "deployment_revision.json")
        != window["deployment_revision_sha256"]
        or digest(Path(forecast["profile"])) != forecast["profile_sha256"]
        or digest(spec) != forecast["spec_sha256"]
        or digest(Path(forecast["prediction"])) != forecast["prediction_sha256"]
    ):
        raise ValueError("Directed prediction or source changed after registration")
    blind = seal(root, arm, repeat)
    profile = load(Path(forecast["profile"]))
    oracle = load(spec)
    case, archive, _ = archive_case(root, tag)
    runtime = case / "baseline/fixed/runtime"
    receipt = load(case / "baseline/runs" / (tag + ".json"))["result"]
    win = receipt["benchmark_window"]
    if receipt["archive_sha256"] != window["archive_sha256"]:
        raise ValueError("Different directed archive")
    safe = hard_floor(root, tag, out, runtime / "brake_start_envelope.json")
    owner = start_motion(root, tag, out)
    views = audit(root, tag)
    save(out / (tag + "_viewpoint.json"), views)
    with np.load(out / (tag + "_physical.npz")) as f:
        times, q, dq = f["t_ns"], f["q"], f["dq"]
    limits = joint_limits(RobotGeometry(runtime / MODEL))
    limit_frames = int(np.any((q < limits[:, 0]) | (q > limits[:, 1]), axis=1).sum())
    speed = np.max(np.abs(dq), axis=1)
    distance = np.linalg.norm(q - np.asarray(oracle["q1_star"]), axis=1)
    cell = TARGETS[arm]
    grids = {}
    events = []
    issued = {}
    with ZipFile(archive) as z:
        physical = physical_nonzero(z, owner["owners"])
        device = np.column_stack(
            applied_samples(
                rows(z, "actuator_watchdog_state"),
                "field.header.stamp",
                "field.applied_velocity",
            )
        )
        verdicts = defaultdict(list)
        for _, r in messages(z, "verification_outcome"):
            if r.get("committed") == "1":
                verdicts[
                    (int(r["raw_candidate_stamp_ns"]), int(r["execution_stamp_ns"]))
                ].append(r)
        trace = [
            json.loads(line)
            for line in z.read("run/projector_traces/viewpoint_goal.jsonl").splitlines()
            if line
        ]
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            for topic, msg, _ in bag.read_messages(topics=[GRID, EVENT, COMMITTED]):
                if topic == GRID:
                    grids[msg.header.stamp.to_nsec(), int(msg.header.seq)] = (
                        states_from_grid(msg)
                    )
                elif topic == EVENT:
                    events.append(json.loads(msg.data))
                else:
                    issued[msg.header.stamp.to_nsec()] = msg
    bounds, parts = bound_parts(events, issued, verdicts, physical, reg["model_sha256"])
    history = [(k[0], int(grid[cell])) for k, grid in sorted(grids.items())]
    contacts = window["whole_world_contact"]
    safe_all = bool(
        safe["d_min_m"] >= 0.005
        and receipt["execution_vbc"]["unsafe"] == 0
        and limit_frames == 0
        and contacts["whole_window_source_verified"]
        and contacts["missing_ticks"] == 0
        and contacts["moving_robot_contact_frames"] == 0
    )
    clean = []
    sessions = []
    for offer in views["sessions"]:
        token = offer["token"]
        ident = int(offer["id"])
        native = [
            n
            for n in offer["native"]
            if n.get("observation_token") == token and int(n["id"]) == ident
        ]
        starts = [
            int(n["ros_ns"])
            for n in native
            if n["event"] in ("request_normal", "started")
        ]
        if not starts:
            continue
        begin = min(starts)
        finals = [
            n
            for n in native
            if int(n["ros_ns"]) >= begin
            and n["event"] not in ("started", "request_normal", "at_view")
        ]
        final = min(finals, key=lambda n: int(n["ros_ns"])) if finals else {}
        end = int(final.get("ros_ns", win["end_ros_ns"]))
        walls = [
            r["wall"]
            for r in trace
            if r.get("event") == "native"
            and r.get("receipt") == final
            and r.get("id") == ident
        ]
        final_wall_s = min(walls) - win["start_monotonic_s"] if walls else None
        total_wall = win["end_monotonic_s"] - win["start_monotonic_s"]
        proofs = [
            r
            for r in offer["observations"]
            if r["replay"]["qualified"] and r.get("token") == token
        ]
        known, first_proofs, initial_unknown = first_write(history, begin, end, proofs)
        source_map = [
            g
            for (stamp, _), g in grids.items()
            if stamp == int(offer["frontier_stamp_ns"])
        ]
        identity = bool(
            offer.get("oracle_sha") == forecast["spec_sha256"]
            and list(offer["cell"]) == oracle["suggested_cell"]["index"]
            and np.max(np.abs(np.asarray(offer["q"]) - oracle["q1_star"]))
            <= GEOMETRY_TOL_RAD
            and source_map
            and all(g[cell] == 0 for g in source_map)
            and initial_unknown
        )
        owned = [
            p
            for p in parts
            if p["token"] == token and begin <= p["execution_stamp_ns"] <= end
        ]
        motion = [
            p
            for p in owned
            if p.get("audit_valid")
            and p.get("applied")
            and begin <= p["applied"]["t_ns"] <= end
        ]
        first = min(motion, key=lambda p: p["applied"]["t_ns"]) if motion else {}
        cmd = first.get("applied", {}).get("t_ns")
        beginning = min((p["signed_ns"] for p in owned), default=None)
        source_path = first.get("path_id")
        used = bounds.get((token, source_path))
        side = {}
        if used:
            observed = {
                p["segment"]: p["_piece"]
                for p in owned
                if p.get("_piece") and p["path_id"] == source_path
            }
            side = profile_test(profile, used["record"], observed, used["segments"])
            at = [
                g
                for (stamp, _), g in grids.items()
                if stamp == int(used["record"]["map_ns"])
            ]
            online_hashes = {hashlib.sha256(g.tobytes()).hexdigest() for g in at}
            side["native_recorded_snapshot_sha256"] = sorted(online_hashes)
            side["native_snapshot_verified"] = (
                used["record"]["map_sha256"] in online_hashes
            )
            side["matched"] &= side["native_snapshot_verified"]
            if at:
                frozen = load(Path(forecast["prediction"]))
                with np.load(
                    Path(forecast["prediction"]).with_name(frozen["maps"])
                ) as m:
                    base = m["initial"]
                    same = [
                        g
                        for g in at
                        if hashlib.sha256(g.tobytes()).hexdigest()
                        == used["record"]["map_sha256"]
                    ]
                    side["number_of_changed_native_cells"] = (
                        int(np.sum(base != same[-1])) if same else None
                    )
        resident = (times >= begin) & (times <= end)
        settled = (
            nearest_stop(
                times, speed, device, distance, max(begin, cmd or begin), end, True
            )
            if cmd
            else None
        )
        p1 = max((p["path_error_rad"] for p in owned if p["audit_valid"]), default=None)
        signed_valid = bool(
            owned
            and all(p["audit_valid"] for p in owned)
            and p1 is not None
            and p1 <= GEOMETRY_TOL_RAD
        )
        same_motion = bool(
            first
            and all(p["path_id"] == source_path for p in motion)
            and min(p["segment"] for p in motion) == 0
        )
        deadline = (
            win.get("directed_deadline_monotonic_s", 0.0) - win["start_monotonic_s"]
        )
        native_return = bool(
            final
            and final_wall_s is not None
            and 0 <= final_wall_s <= 20.0
            and win.get("directed_budget_s") == 20.0
            and abs(deadline - 20.0) < 1e-6
        )
        clean.append(
            dict(
                id=ident,
                token=token,
                accepted=True,
                begin_ns=begin,
                end_ns=end,
                target_first_known_snapshot=known,
                raw_packet_proofs=proofs,
            )
        )
        sessions.append(
            dict(
                id=ident,
                token=token,
                begin_ns=begin,
                end_ns=end,
                source_identity=identity,
                declared_input_source_map_ns=offer["frontier_stamp_ns"],
                certified_path_comparison=side,
                first_owned_command=first.get("applied"),
                first_signed_ns=beginning,
                geometry_p1_max_rad=p1,
                all_owned_geometry_and_audits_pass=signed_valid,
                native_end=final,
                task_start_to_native_disposition_wall_s=final_wall_s,
                native_release_confirmed=bool(final),
                recorder_termination=win.get("directed_termination"),
                registered_deadline_after_task_start_wall_s=deadline,
                task_start_to_record_end_wall_s=total_wall,
                bounded_native_handback=native_return,
                settled_q1_ns=settled,
                closest_q1_rad=float(distance[resident].min())
                if np.any(resident)
                else None,
                checked_first_known_snapshot=known,
                first_transition_proofs=first_proofs,
                all_proofs=len(proofs),
                _common=bool(
                    native_return and safe_all and signed_valid and same_motion
                ),
                _source=bool(
                    identity
                    and side.get("native_snapshot_verified")
                    and side.get("table_sha_equal")
                ),
            )
        )
    save(
        out / (tag + "_directed.json"),
        dict(
            tag=tag,
            archive_sha256=receipt["archive_sha256"],
            cell=oracle["suggested_cell"],
            sessions=clean,
        ),
    )
    photons = raw_rays(root, out, tag)
    by_token = {s["token"]: s for s in photons["sessions"]}
    for s in sessions:
        cmd = (s["first_owned_command"] or {}).get("t_ns")
        candidates = s["first_transition_proofs"]
        write = min((p["evidence"]["map_ns"] for p in candidates), default=None)
        fused = min(
            (
                p["evidence"]["fused_ns"]
                for p in candidates
                if p["evidence"]["map_ns"] == write
            ),
            default=None,
        )
        lights = by_token.get(s["token"], {})
        negative = verified_negative(
            lights, history, cmd, s["settled_q1_ns"], s["end_ns"]
        )
        src_ok = s.pop("_source")
        common = s.pop("_common")
        known = s["checked_first_known_snapshot"] is not None
        arrived = s["settled_q1_ns"] is not None
        absolute = decide(
            arm,
            forecast,
            src_ok,
            known,
            write,
            cmd,
            s["first_signed_ns"],
            negative,
            common,
            arrived,
        )
        live = blind["sessions"].get(
            s["token"], {"available": False, "reason": "no_attested_session"}
        )
        exact = bool(
            live.get("available")
            and s["first_owned_command"] == live.get("first_owned_command")
            and s["certified_path_comparison"].get("observed_path_id")
            == live.get("live_path_id")
        )
        live_prediction = dict(
            predicted_write=live.get("predicted_write"),
            first_predicted_fused_s=live.get("first_predicted_fused_s"),
        )
        s.update(
            decide(
                arm,
                live_prediction,
                src_ok and exact,
                known,
                write,
                cmd,
                s["first_signed_ns"],
                negative,
                common,
                arrived,
            )
        )
        s["absolute_preregistered_comparison"] = absolute
        s["blind_window_forecast"] = dict(
            available=bool(exact),
            reason=live.get("reason"),
            predicted_write=live.get("predicted_write"),
            first_predicted_fused_s=live.get("first_predicted_fused_s"),
        )
        s["forecast_evaluation"] = "scored" if exact else "unresolved"
        s.update(
            first_confirmed_map_update_ns=write,
            first_writer_fused_ns=fused,
            elapsed_to_first_writer_fused_s=(fused - cmd) / 1e9
            if cmd and fused
            else None,
        )
    result = dict(
        tag=tag,
        arm=arm,
        repeat=repeat,
        target_flat=cell,
        archive_sha256=receipt["archive_sha256"],
        spec_sha256=forecast["spec_sha256"],
        source_prediction_sha256=forecast["prediction_sha256"],
        expected_profile_sha256=forecast["profile_sha256"],
        qualified_envelope_sha256=reg["model_sha256"],
        blinded_window_prediction_file="blind/" + tag + ".json",
        blinded_prediction_sha256=digest(out / "blind" / (tag + ".json")),
        whole_world_verified=contacts["whole_window_source_verified"],
        missing_physics_ticks=contacts["missing_ticks"],
        moving_contact_frames=contacts["moving_robot_contact_frames"],
        joint_limit_frames=limit_frames,
        whole_window_min_d_m=safe["d_min_m"],
        cell_penetration_upper_m=safe["max_cell_penetration_m"],
        safety_audit_unsafe=receipt["execution_vbc"]["unsafe"],
        safety_pass=safe_all,
        benchmark_window=win,
        sessions=sessions,
        issued_parts=[{k: v for k, v in p.items() if k != "_piece"} for p in parts],
        ray_evidence=tag + "_target_rays.json",
        no_accepted_offer=not sessions,
        certifier_events=[
            e
            for e in events
            if e["event"] in ("certification", "invalidated", "returned_to_normal")
        ],
        O5=any(s["O5"] for s in sessions) if arm == "b" else None,
        O4=any(s["O4"] for s in sessions) if arm == "c" else None,
        mission_success=any(s["mission_success"] for s in sessions),
    )
    save(out / (tag + "_result.json"), result)
    return result


def check_registered_profiles(root, arm):
    import rospy
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from certified_path_contract import JOINTS
    from blind_directed_prediction import forecast, allowed_clocks, source_order
    from h4_scene import Scene

    _, out, _ = paths(root, arm)
    reg = load(out / "preregistration.json")
    results = []
    scene = Scene(root, "height_clutter")
    for item in reg["forecasts"]:
        path = Path(item["profile"])
        rec = load(path)
        if digest(path) != item["profile_sha256"] or curve_hash(rec) != rec["path_id"]:
            raise ValueError("Registered I2 path hash mismatch")
        errors = []
        knots = 0
        for p in rec["segments"]:
            msg = JointTrajectory()
            msg.joint_names = list(JOINTS)
            for t, q, v, a in p["points"]:
                msg.points.append(
                    JointTrajectoryPoint(
                        positions=q,
                        velocities=v,
                        accelerations=a,
                        time_from_start=rospy.Duration.from_sec(t),
                    )
                )
            descriptor = dict(
                path_id=rec["path_id"],
                edge=p["edge"],
                prefix_s=p["prefix_s"],
                brake_end_s=p["brake_end_s"],
                curve_sha256=trajectory_digest(msg),
            )
            errors.append(verify_segment(rec, descriptor, msg))
            knots += len(msg.points)
        scene.load_source_clock(item["source_tag"])
        origin = scene.tick["map_origin_ros_ns"]
        clock = [
            dict(
                head=e["head"],
                source_ns=e["physical_stamp_ns"],
                fused_ns=e["fused_stamp_ns"],
                raw_sha256=e["input_sha256"],
                adapted_sha256=e["adapted_sha256"],
            )
            for e in scene.tick["head_source_identities"]
        ]
        clock.sort(key=source_order)
        case, archive, _ = archive_case(root, item["source_tag"])
        adapter = next(
            (case / "baseline/fixed/runtime/logs").glob(
                "*/*/run/valid_interval_rays.jsonl"
            )
        )
        adapter_rows = (
            json.loads(line) for line in adapter.read_bytes().splitlines() if line
        )
        with ZipFile(archive) as z:
            with open_bag(z.read("run/geometry_observations.bag")) as bag:
                recovered, missing = allowed_clocks(bag, adapter_rows)
        limit = origin + 20_000_000_000
        seen = set()
        actual = []
        for e in recovered:
            key = e["head"], e["source_ns"]
            if origin < e["source_ns"] <= e["fused_ns"] <= limit and key not in seen:
                seen.add(key)
                actual.append(e)
        reference = [
            e for e in clock if origin < e["source_ns"] <= e["fused_ns"] <= limit
        ]
        if reference != actual or any(origin < t <= limit for t in missing):
            raise ValueError(
                "Actual decoded eight-head clocks differ from the sealed H4 source clock"
            )
        result = forecast(
            scene,
            rec,
            item["target_flat"],
            clock,
            origin,
            origin + 20_000_000_000,
            [],
            int(scene.grid[item["target_flat"]]),
        )
        if (
            not result["available"]
            or result["predicted_write"] != item["predicted_write"]
            or (
                result["predicted_write"]
                and abs(
                    result["first_predicted_fused_s"] - item["first_predicted_fused_s"]
                )
                > 1e-9
            )
        ):
            raise ValueError(
                "Blind source-clock predictor differs from the registered I4 calculation "
                + item["source_tag"]
            )
        results.append(
            dict(
                source_tag=item["source_tag"],
                profile_sha256=item["profile_sha256"],
                target_flat=item["target_flat"],
                segments=len(errors),
                knots=knots,
                maximum_P1_on_registered_curve_rad=max(errors),
                motion_duration_s=sum(p["prefix_s"] for p in rec["segments"]),
                predicted_first_known_s=item["first_predicted_fused_s"],
                blind_algorithm_fused_s=result["first_predicted_fused_s"],
                independently_recovered_original_head_clock_frames=len(actual),
                blind_first_sources=result["first_source_witnesses"],
            )
        )
    output = dict(
        source="Frozen production I2 segments encoded as ROS JointTrajectory for an offline curve check",
        online_windows=0,
        reference_library_sha256=reg["library_sha256"],
        results=results,
    )
    save(out / "offline_profile_check.json", output)
    return output


def summary(root, arm):
    _, out, _ = paths(root, arm)
    results = []
    for repeat in (1, 2, 3):
        attempts = out / "attempts" / (str(repeat) + ".json")
        for attempt in load(attempts) if attempts.exists() else []:
            item = out / (attempt["tag"] + "_result.json")
            if attempt["valid"] and item.is_file():
                results.append(load(item))
    rows = []
    for r in results:
        for x in r["sessions"] or [{}]:
            rows.append(
                dict(
                    tag=r["tag"],
                    repeat=r["repeat"],
                    target=r["target_flat"],
                    token=x.get("token"),
                    preregistered_s=x.get("absolute_preregistered_comparison", {}).get(
                        "predicted_from_command_s"
                    ),
                    predicted_s=x.get("predicted_from_command_s"),
                    forecast_evaluation=x.get("forecast_evaluation"),
                    observed_s=x.get("first_write_from_owned_command_s"),
                    difference_s=x.get("actual_minus_prediction_s"),
                    sign_to_first_applied_ms=x.get("signed_to_first_applied_ms"),
                    P1_rad=x.get("geometry_p1_max_rad"),
                    d_min_m=r["whole_window_min_d_m"],
                    contact_frames=r["moving_contact_frames"],
                    raw_first_writers=len(x.get("first_transition_proofs", [])),
                    settled_q1_ns=x.get("settled_q1_ns"),
                    handback=x.get("bounded_native_handback"),
                    O4=r["O4"],
                    O5=r["O5"],
                    mission_success=r["mission_success"],
                )
            )
    if rows:
        with (out / "by_window.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    gate = "O5" if arm == "b" else "O4"
    count = sum(r[gate] for r in results)
    output = dict(
        arm=arm,
        valid_scored=len(results),
        required=3,
        numerator=count,
        criterion=gate,
        status="scored" if len(results) == 3 else "awaiting_online_evidence",
        qualified=count >= (2 if arm == "b" else 3) if len(results) == 3 else None,
        reached_episode_objective=sum(r["mission_success"] for r in results),
    )
    save(out / "summary.json", output)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("--arm", choices=tuple(TARGETS), required=True)
    cli.add_argument("--repeat", type=int, choices=(1, 2, 3))
    cli.add_argument("--check-registered-profiles", action="store_true")
    cli.add_argument("--seal-blind-prediction", action="store_true")
    opts = cli.parse_args()
    root = opts.workspace.resolve()
    if opts.check_registered_profiles:
        check_registered_profiles(root, opts.arm)
    if opts.seal_blind_prediction:
        if opts.repeat is None:
            cli.error("--seal-blind-prediction needs the replicate")
        from blind_directed_prediction import seal

        seal(root, opts.arm, opts.repeat)
    elif opts.repeat is not None:
        score(root, opts.arm, opts.repeat)
    print(json.dumps(summary(root, opts.arm)), flush=True)
