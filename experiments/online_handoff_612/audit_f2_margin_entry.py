"""Associate confirmed physical F2 tube entries with native signed segments and stopping decisions."""

import argparse
from math import factorial
import re
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from calibrate_tracking_envelope import MODEL, reference_stream, save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, read
from f2_speed_calibration import ee_speed, group_speed, velocity_states
from f2_speed_margins import interval_margins
from replay_tracking_envelope_incident import support_point, stop_path
from report_f2_prospective import episodes
from score_tracking_stops import tracker_events
from signed_path_clearance import SignedGeometry, center_curve, midpoints_and_bounds
from slow_motion_attribution import messages, rows
from unknown_distance_tracking import endpoint_transform


def predicted_tube(geometry, g, artifact, curve, center, link):
    q = curve[:, :7]
    v = curve[:, 7:14]
    t = curve[:, -1] * 1e-9
    dt = np.diff(t)
    c = center_curve(q, v, t)
    ep = endpoint_transform(g)
    chosen = np.array([p["link"] == link for p in geometry.primitives])
    linkcol = geometry.links.index(link)
    m = np.asarray(artifact["links"][link]["margin_m"])
    knot_positions = geometry.link_distances(q, center[None])[:, 0, linkcol]
    sk = ee_speed(g, q, v, ep)
    bk = group_speed(sk)
    upper = float(np.min(knot_positions - m[bk]))
    lower = -np.inf
    raw_upper = float(knot_positions.min())
    raw_lower = -np.inf
    k = int(np.argmin(knot_positions - m[bk]))
    w = dict(
        t_after_measured_s=float(t[k]),
        raw_distance_m=float(knot_positions[k]),
        ee_speed_mps=float(sk[k]),
        margin_m=float(m[bk[k]]),
    )
    for divisions in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        inds = np.repeat(np.arange(len(dt)), divisions)
        start = np.tile(np.arange(divisions), len(dt)) / divisions
        finish = start + 1 / divisions
        mid, bound = midpoints_and_bounds(q, c, divisions, geometry.lever[chosen])
        raw = geometry.solid_distances(mid, center[None])[:, 0, chosen]
        sure = (raw - bound).min(axis=1)
        seen = raw.min(axis=1)
        lo, hi, margins = interval_margins(
            g, artifact, q[inds], q[inds + 1], c[inds], dt[inds], start, finish, ep
        )
        lower = max(lower, float(np.min(sure - margins[link])) - 1e-10)
        v = (
            q[inds + 1] - q[inds] + (4 - 8 * (start + finish)[:, None] * 0.5) * c[inds]
        ) / dt[inds, None]
        exact_speed = ee_speed(g, mid, v, ep)
        used = m[group_speed(exact_speed)]
        j = int(np.argmin(seen - used))
        if seen[j] - used[j] < upper:
            upper = float(seen[j] - used[j])
            w = dict(
                t_after_measured_s=float(
                    t[inds[j]] + (start[j] + finish[j]) * 0.5 * dt[inds[j]]
                ),
                raw_distance_m=float(seen[j]),
                ee_speed_mps=float(exact_speed[j]),
                margin_m=float(used[j]),
            )
        raw_lower = max(raw_lower, float(sure.min()) - 1e-10)
        raw_upper = min(raw_upper, float(seen.min()))
        if upper - lower < 5e-6:
            break
    return dict(
        continuous_effective_clearance_interval_m=[lower, upper],
        continuous_raw_distance_interval_m=[raw_lower, raw_upper],
        same_target_predicted_violation_certain=upper < 0,
        original_curve_proved_positive=lower > 0,
        subdivisions_per_knot=divisions,
        closest_sample=w,
        method="Original measured-state reaction and acceleration-limited brake. URDF analytic distances at interpolation midpoints, certified pose excursion and native-compatible enclosed speed bins, all original knots.",
    )


def model_at(q, v, acc, reaction, t):
    t = np.asarray(t)[:, None]
    brake = np.maximum(0.0, np.minimum(t - reaction, np.abs(v) / acc))
    return (
        q + v * np.minimum(t, reaction) + v * brake - 0.5 * np.sign(v) * acc * brake**2,
        v - np.sign(v) * acc * brake,
    )


def joint_contributions(geom, actual, model, center, link):
    # Symmetric finite replacements give an additive decomposition of the exact
    # nonlinear distance change, independent of the order of joint replacement.
    affected = [
        j
        for j in range(7)
        if any(
            geom.lever[i, j] > 0
            for i, p in enumerate(geom.primitives)
            if p["link"] == link
        )
    ]
    n = len(affected)
    poses = np.tile(model, (2**n, 1))
    for bit, j in enumerate(affected):
        take = (np.arange(2**n) & (1 << bit)) != 0
        poses[take, j] = actual[j]
    dist = geom.link_distances(poses, center[None])[:, 0, geom.links.index(link)]
    out = np.zeros(7)
    for bit, j in enumerate(affected):
        for mask in range(2**n):
            if mask & (1 << bit):
                continue
            k = bin(mask).count("1")
            out[j] += (
                factorial(k)
                * factorial(n - k - 1)
                / factorial(n)
                * (dist[mask | (1 << bit)] - dist[mask])
            )
    if abs(out.sum() - (dist[-1] - dist[0])) > 1e-11:
        raise AssertionError("Joint contribution sum changed")
    return out


def diagnose_response(
    geom,
    g,
    art,
    stamps,
    states,
    z,
    native,
    worst,
    first,
    last,
    center,
    link,
    period,
    acc,
):
    seed = int(native["joint_stamp_ns"])
    decision = int(native["decision_ros_ns"])
    q0 = np.array(native["used_q"])
    v0 = np.array(native["used_dq"])
    dt = (decision - seed) * 1e-9 + period
    end = max(last + 60000000, seed + int((dt + max(abs(v0) / acc) + 0.08) * 1e9))
    keep = (stamps >= seed) & (stamps <= end)
    t = stamps[keep]
    x = states[keep, :7]
    v = states[keep, 7:]
    sec = (t - seed) * 1e-9
    qhat, vhat = model_at(q0, v0, acc, dt, sec)
    ep = endpoint_transform(g)
    speed = ee_speed(g, x, v, ep)
    speedhat = ee_speed(g, qhat, vhat, ep)
    margins = np.asarray(art["links"][link]["margin_m"])
    gaps = geom.link_distances(np.vstack([x, qhat]), center[None])[
        :, 0, geom.links.index(link)
    ]
    measured_gap, model_gap = np.split(gaps, 2)
    frames = []
    for i, when in enumerate(t):
        frames.append(
            dict(
                ros_ns=int(when),
                since_decision_s=(int(when) - decision) * 1e-9,
                measured_q=x[i].tolist(),
                measured_dq=v[i].tolist(),
                model_q=qhat[i].tolist(),
                model_dq=vhat[i].tolist(),
                measured_mps=float(speed[i]),
                model_mps=float(speedhat[i]),
                measured_center_gap_m=float(measured_gap[i]),
                model_center_gap_m=float(model_gap[i]),
                measured_margin_m=float(margins[group_speed(speed[i])]),
                model_margin_m=float(margins[group_speed(speedhat[i])]),
                difference_measured_minus_predicted_raw_m=float(
                    measured_gap[i] - model_gap[i]
                ),
            )
        )
    key_times = {
        "seed": seed,
        "decision": decision,
        "predicted_deceleration_onset": int(round(seed + dt * 1e9)),
        "one_tick_after_predicted_onset": int(round(seed + (dt + period) * 1e9)),
        "two_ticks_after_predicted_onset": int(round(seed + (dt + 2 * period) * 1e9)),
        "first_actual_entry": first,
        "worst_actual_entry": worst,
        "last_actual_entry": last,
    }
    selected = {}
    for name, when in key_times.items():
        i = int(np.argmin(abs(t - when)))
        if abs(int(t[i]) - when) > max(10000000, round(period * 1e9)):
            raise ValueError("No matching physical checkpoint")
        phi = joint_contributions(geom, x[i], qhat[i], center, link)
        selected[name] = dict(
            target_ros_ns=when,
            physical_ros_ns=int(t[i]),
            time_mismatch_ns=int(t[i] - when),
            measured_minus_predicted_q_rad=(x[i] - qhat[i]).tolist(),
            raw_gap_difference_m=float(measured_gap[i] - model_gap[i]),
            geometry_contribution_m_by_joint=dict(zip(g.joints, phi.tolist())),
            actual_net_m=float(measured_gap[i] - margins[group_speed(speed[i])]),
            same_time_model_net_m=float(
                model_gap[i] - margins[group_speed(speedhat[i])]
            ),
        )
    controls = {}
    for topic in ("tracker_desired_velocity", "actuator_command"):
        packets = []
        for r in rows(z, topic):
            s = int(r["%time"])
            if seed - 80000000 <= s <= end:
                packets.append(
                    dict(
                        recorder_ros_ns=s,
                        velocity_rad_s=[
                            float(r["field.data" + str(j)]) for j in range(7)
                        ],
                    )
                )
        controls[topic] = packets
    dynamics = []
    for j, name in enumerate(g.joints):
        # Settling time is the first measured header after which every retained
        # subsequent sample stays below this explicit diagnostic 1 mrad/s.
        above = np.flatnonzero(abs(v[:, j]) > 0.001)
        settle = 0 if not len(above) else int(above[-1]) + 1
        lasti = int(np.argmin(abs(t - worst)))
        commanded = controls["actuator_command"]
        zero = [
            r["recorder_ros_ns"]
            for i, r in enumerate(commanded)
            if r["recorder_ros_ns"] >= decision
            and max(abs(a["velocity_rad_s"][j]) for a in commanded[i:]) <= 1e-6
        ]
        start_v = float(v0[j])
        dynamics.append(
            dict(
                joint=name,
                initial_rad_s=start_v,
                model_deceleration_rad_s2=float(acc[j]),
                model_motion_duration_after_seed_s=dt + abs(start_v) / acc[j],
                actual_settled_below_0p001_ros_ns=int(t[settle])
                if settle < len(t)
                else None,
                post_decision_actuator_output_settled_below_0p000001_receipt_ns=zero[0]
                if zero
                else None,
                physical_header_worst_displacement_rad=float(x[lasti, j] - q0[j]),
                predicted_worst_displacement_rad=float(qhat[lasti, j] - q0[j]),
                largest_absolute_actual_dq_rad_s=float(np.max(abs(v[:, j]))),
                actual_minus_model_displacement_at_worst_rad=float(
                    x[lasti, j] - qhat[lasti, j]
                ),
            )
        )
    return dict(
        stop_decision_ros_ns=decision,
        original_physical_seed_ros_ns=seed,
        original_grid_stamp_ns=native["grid_stamp_ns"],
        measured_state_age_s=(decision - seed) * 1e-9,
        controller_period_s=period,
        predicted_reaction_from_physical_seed_s=dt,
        initial_model_measured_q_match=bool(np.allclose(x[0], q0, atol=1e-12, rtol=0)),
        kinematics="same deployed URDF primitive distance and matched full joint vectors on both paths",
        checkpoints=selected,
        physical_vs_assumed_frames=frames,
        joint_dynamics=dynamics,
        command_streams=controls,
        causal_scope="Tracker/actuator Float64MultiArray topics have no source headers. Their CSV ROS times are recorder stamps; simultaneous deliveries and asynchronous simulation clocks prevent identifying exact actuator uptake latency. Position and velocity comparison uses physical joint-message headers. The measured joint path identifies the physical shortfall, not a unique split between transport, controller and plant dynamics.",
    )


def run(root, stage, tag):
    d = root / STUDY / "612_round6"
    case = d / stage / "window_inputs" / tag
    res = d / "f2/new_windows" / (tag + ".json")
    result = read(res)
    if not result["actual_speed_schedule_enabled"]:
        raise ValueError("Only actual online F2 windows use this diagnosis")
    artifact = read(d / "f2/tracking_speed_envelope.json")
    runtime = case / "baseline/fixed/runtime"
    model = runtime / MODEL
    if not model.exists():
        model = root / STUDY / "612_round3/replay_runtime" / MODEL
    g = RobotGeometry(model)
    sys.path.insert(
        0,
        str(
            root
            / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/egocentric_arm_planner/scripts"
        ),
    )
    geom = SignedGeometry(model.parents[3], root)
    (archive,) = runtime.glob("*live_" + tag + ".zip")
    if sha(archive) != result["archive_sha256"] or g.sha != artifact["urdf_sha256"]:
        raise ValueError("Unexpected actual runtime")
    events = []
    ep = endpoint_transform(g)
    with np.load(res.parent / "clearance_frames" / (tag + ".npz")) as f:
        tt = np.array(f["t_ns"])
        gap = np.array(f["deployed_definite"])
    with ZipFile(archive) as z:
        log = z.read("logs/low_level_tracker.log").decode(errors="replace")
        stops = tracker_events(log)
        tracker = sorted(
            [
                (int(row["sample_ros_ns"]), row)
                for _t, row in messages(z, "tracker_summary")
            ],
            key=lambda r: r[0],
        )
        outcomes = [
            (s, row)
            for s, row in messages(z, "verification_outcome")
            if row.get("committed") == "1"
        ]
        stamps, receipts, states, bhash = velocity_states(z, g.joints)
        if bhash != result["bag_sha256"]:
            raise ValueError("Wrong measured bag")
        refs = reference_stream(z, g.joints)
        byref = {t: (q, v) for t, q, v in refs}
        ref_t = sorted(byref)
        track_t = [x[0] for x in tracker]

        def get_param(key):
            s = re.findall(
                r"\* /trajectory_execution_manager_node/"
                + re.escape(key)
                + r": ([.0-9eE+-]+)",
                log,
            )
            if len(s) != 1:
                raise ValueError("Incomplete physical stopping contract " + key)
            return float(s[0])

        acc = np.array(
            [get_param("mpc/joint_acceleration_limits/" + j) for j in g.joints]
        )
        period = 1 / get_param("execution/rate")
        for a, b in zip(*episodes(gap)):
            start, end, worst = (
                int(tt[a]),
                int(tt[b]),
                int(tt[a + np.argmin(gap[a : b + 1])]),
            )
            token = int(
                tracker[np.searchsorted(track_t, start, side="right") - 1][1][
                    "execution_stamp_ns"
                ]
            )
            relevant = sorted(
                [
                    s
                    for s in stops
                    if s["stamp_ns"] <= start and s["execution_stamp_ns"] == token
                ],
                key=lambda s: s["stamp_ns"],
            )
            # A matching token alone does not prove it was the same cell or link.
            global_worst = result["s2_deployed"]["worst_definite_unknown"]
            first = result["s2_deployed"]["first_definite_unknown_violation"]
            typed = next(
                (v for v in (global_worst, first) if v and start <= v["ros_ns"] <= end),
                None,
            )
            entry = dict(
                start_ros_ns=start,
                end_ros_ns=end,
                frames=int(b - a + 1),
                worst_ros_ns=worst,
                minimum_net_clearance_m=float(gap[a : b + 1].min()),
                execution_stamp_ns=token,
            )
            if not typed:
                entry["reconstruction"] = (
                    "No preserved link/cell witness for this episode"
                )
                events.append(entry)
                continue
            link = typed["link"]
            center = np.array(typed["center_m"])
            entry["link"] = link
            entry["center_m"] = center.tolist()
            matches = [
                s
                for s in relevant
                if s.get("link") == link
                and np.allclose(
                    s.get("center_m", np.full(3, np.inf)), center, atol=1e-7, rtol=0
                )
            ]
            native = matches[-1] if matches else None
            entry["same_token_cell_link_native_stop"] = native
            entry["native_stop_lead_before_entry_ms"] = (
                (start - native["stamp_ns"]) * 1e-6 if native else None
            )
            issued = [
                (s, q)
                for s, q in outcomes
                if int(q.get("execution_stamp_ns", "0")) == token
            ]
            entry["signed_identity"] = [
                dict(
                    receipt_ros_ns=s,
                    raw_stamp_ns=int(x["raw_candidate_stamp_ns"]),
                    audited_stamp_ns=int(x["audited_trajectory_stamp_ns"]),
                    execution_stamp_ns=token,
                )
                for s, x in issued
            ]
            trace = []
            for t in tt[max(0, a - 2) : min(len(tt), b + 4)]:
                idx = np.searchsorted(stamps, t)
                assert stamps[idx] == t
                refid = np.searchsorted(ref_t, t, side="right") - 1
                clock = ref_t[refid]
                rq, rv = byref[clock]
                point = support_point(geom, states[idx, :7], center, link)
                rsp = support_point(geom, rq, center, link)
                vel = float(
                    ee_speed(
                        g, states[idx : idx + 1, :7], states[idx : idx + 1, 7:], ep
                    )[0]
                )
                code = int(group_speed(vel))
                rs = float(ee_speed(g, np.array(rq)[None], np.array(rv)[None], ep)[0])
                rb = int(group_speed(rs))
                row = tracker[np.searchsorted(track_t, t, side="right") - 1][1]
                trace.append(
                    dict(
                        physical_ros_ns=int(t),
                        bag_receipt_ros_ns=int(receipts[idx]),
                        measured_q=states[idx, :7].tolist(),
                        measured_dq=states[idx, 7:].tolist(),
                        measured_ee_mps=vel,
                        measured_bin=code,
                        measured_margin_m=artifact["links"][link]["margin_m"][code],
                        distance_m=point["signed_distance_m"],
                        measured_net_m=point["signed_distance_m"]
                        - artifact["links"][link]["margin_m"][code],
                        target_primitive=point["primitive"],
                        reference_stamp_ns=int(clock),
                        reference_q=rq,
                        reference_dq=rv,
                        reference_ee_mps=rs,
                        reference_bin=rb,
                        reference_to_center_m=rsp["signed_distance_m"],
                        reference_net_m=rsp["signed_distance_m"]
                        - artifact["links"][link]["margin_m"][rb],
                        tracker_sample_ns=int(row["sample_ros_ns"]),
                        tracker_source=row["source"],
                        tracker_state=row["execution_state"],
                    )
                )
            entry["actual_frames_with_surroundings"] = trace
            if native and "used_q" in native:
                actual_id = np.searchsorted(stamps, native["joint_stamp_ns"])
                seed = np.r_[native["used_q"], native["used_dq"]]
                if stamps[actual_id] != native["joint_stamp_ns"] or not np.allclose(
                    states[actual_id], seed, rtol=0, atol=5e-13
                ):
                    raise ValueError(
                        "Native stop seed does not match the physical source"
                    )
                curve = stop_path(
                    seed[:7],
                    seed[7:],
                    acc,
                    (native["decision_ros_ns"] - native["joint_stamp_ns"]) * 1e-9,
                    period,
                )
                entry["native_seed_predicted_centerline"] = predicted_tube(
                    geom, g, artifact, curve, center, link
                )
                entry["measured_vs_brake_model"] = diagnose_response(
                    geom,
                    g,
                    artifact,
                    stamps,
                    states,
                    z,
                    native,
                    worst,
                    start,
                    end,
                    center,
                    link,
                    period,
                    acc,
                )
            events.append(entry)
    out = dict(
        schema="care_f2_measured_margin_entry_v1",
        tag=tag,
        stage=stage,
        record_sha256=sha(res),
        archive_sha256=sha(archive),
        artifact_sha256=result["artifact_sha256"],
        raw_and_margin_guard=[
            result["s2_raw"]["confirmed_violating_frames"],
            result["s2_deployed"]["confirmed_violating_frames"],
        ],
        map_evidence=result["coverage"],
        events=events,
        scope="Strict measured margin entry remains a failure when a native stop preceded it. A tracking stop, a predicted physical centerline and an executed physical stop have separate evidence.",
    )
    save_json(d / "f2/measured_incidents" / (tag + ".json"), out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--stage", required=True)
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    run(a.workspace.resolve(), a.stage, a.tag)
