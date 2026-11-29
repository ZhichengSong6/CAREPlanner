"""Reconstruct each E1r tracker stop from the native ownership, map and physical joint streams."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile
import numpy as np

from audit_mount_envelope import open_bag, replay
from calibrate_tracking_envelope import MODEL
from compute_fixed_mount_mask import RobotGeometry, distance, radius
from observation_gain import STUDY, read, sha, write
from replay_tracking_envelope_incident import stop_path
from score_tracking_stops import (
    known_bounds,
    native_knowledge,
    possible_inputs,
    stop_bounds,
)
from signed_path_clearance import SignedGeometry
from slow_motion_attribution import messages, write_csv

JOINT = "/care_arm/joint_states"


def atom(q, dq, stamp):
    return dict(
        stamp_ns=int(stamp),
        q_rad=q.tolist(),
        dq_rad_s=dq.tolist(),
        maximum_joint_speed_rad_s=float(np.abs(dq).max()),
    )


def physical_stream(z, joints, stamps):
    samples, tf_at_tick, tf_counts = {}, defaultdict(set), Counter()
    with open_bag(z.read("run/geometry_observations.bag")) as bag:
        topics = {
            k: v.message_count for k, v in bag.get_type_and_topic_info().topics.items()
        }
        for topic, m, _ in bag.read_messages(topics=[JOINT, "/tf"]):
            if topic == "/tf":
                for tr in m.transforms:
                    t = tr.header.stamp.to_nsec()
                    if t in stamps:
                        tf_at_tick[t].add(tr.child_frame_id.lstrip("/"))
                        tf_counts[t] += 1
                continue
            order = [m.name.index(k) for k in joints]
            q, dq = np.array(m.position)[order], np.array(m.velocity)[order]
            t = m.header.stamp.to_nsec()
            if t in samples and not all(
                np.array_equal(a, b) for a, b in zip(samples[t], (q, dq))
            ):
                raise ValueError(
                    "Contradictory measured physical state at one simulator timestamp"
                )
            samples[t] = (q, dq)
    return samples, {k: sorted(v) for k, v in tf_at_tick.items()}, topics


def interval_frames(stamps, event, settled, next_receive, window_end):
    end = min(t for t in (settled, next_receive, window_end) if t is not None)
    a = int(np.searchsorted(stamps, event))
    b = int(
        np.searchsorted(stamps, end, side="left" if end == next_receive else "right")
    )
    return a, b, end


def measured_clearance(geometry, times, poses_q, knowledge, margins):
    """Distance envelopes at actual physical headers, counting grid exterior as forbidden."""
    states = [known_bounds(int(t), *knowledge)[2:] for t in times]
    n = len(times)
    if not n:
        return []
    cap = 0.04
    answers = [
        dict(
            measured_stamp_ns=int(t),
            lower_extra_m=cap,
            upper_extra_m=None,
            possible_witness=None,
            definite_witness=None,
        )
        for t in times
    ]
    poses = geometry.poses(geometry.geometry_by_link, poses_q)
    for primitive in geometry.primitives:
        link = primitive["link"]
        if link not in margins:
            continue
        mat = poses[link] @ primitive["origin"]
        centers = mat[:, :3, 3]
        rad = radius(primitive) + margins[link] + cap
        lo = np.ceil(
            (centers.min(axis=0) - rad - replay.LO) / replay.RES - 1e-9
        ).astype(int)
        hi = np.floor(
            (centers.max(axis=0) + rad - replay.LO) / replay.RES + 1e-9
        ).astype(int)
        idx = np.stack(
            np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(lo, hi)), indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
        if not len(idx):
            continue
        inside = np.all((idx >= 0) & (idx < np.asarray(replay.SHAPE)), axis=1)
        ids = np.ravel_multi_index(idx[inside].T, replay.SHAPE)
        xyz = replay.LO + idx * replay.RES
        local = np.einsum("nci,nij->ncj", xyz[None] - centers[:, None], mat[:, :3, :3])
        values = distance(primitive, local) - margins[link]
        for i, (sure, maybe) in enumerate(states):
            for mask, bound, which in (
                (maybe, "lower_extra_m", "possible_witness"),
                (sure, "upper_extra_m", "definite_witness"),
            ):
                free = np.zeros(len(idx), bool)
                free[inside] = ~mask[ids]
                ds = np.where(free, np.inf, values[i])
                k = int(np.argmin(ds))
                val = float(ds[k])
                prev = answers[i][bound]
                if val > cap or (prev is not None and val >= prev):
                    continue
                answers[i][bound] = val
                answers[i][which] = dict(
                    link=link,
                    primitive=primitive["name"],
                    index=idx[k].tolist(),
                    center_m=xyz[k].tolist(),
                    signed_distance_m=val + margins[link],
                    margin_m=margins[link],
                )
    for r in answers:
        r["status"] = (
            "far"
            if r["lower_extra_m"] > 1e-9
            else "within"
            if r["upper_extra_m"] is not None and r["upper_extra_m"] < -1e-9
            else "unresolved"
        )
    return answers


def native_sample_stamp(e):
    if "measured_stamp_ns" in e:
        return int(e["measured_stamp_ns"]), "explicit_native_header"
    if "measured_age_s" in e and (
        "decision_stamp_ns" in e
        or e.get("ros_log_emit_ns") == e["replayed_decision_ns"]
    ):
        return e["replayed_decision_ns"] - round(
            e["measured_age_s"] * 1e9
        ), "native_age_and_same_ROS_decision_clock"
    return None, None


def minimum_frame(frames, bound):
    f = [p for p in frames if p[bound] is not None]
    return min(f, key=lambda p: p[bound]) if f else None


def analyze(workspace, stage, out, tag):
    case = stage / "window_inputs" / tag
    rt = case / "baseline/fixed/runtime"
    rows = read(stage / "online_windows" / (tag + ".json"))
    rec = read(case / "baseline/runs" / (tag + ".json"))
    w = rec["result"]["benchmark_window"]
    r3 = read(stage / "window_scores" / (tag + ".json"))
    src = read(stage / "c0" / (tag + ".json"))["unknown_distance"]["source"]
    model = RobotGeometry(rt / MODEL)
    sys.path.insert(
        0,
        str(
            workspace
            / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/egocentric_arm_planner/scripts"
        ),
    )
    signed = SignedGeometry(rt, workspace)
    cal = read(workspace / STUDY / "612_round5/e1/tracking_envelope.json")
    if sha((rt / MODEL).read_bytes()) != cal["urdf_sha256"]:
        raise ValueError("Unmatched collision model")
    margins = {k: v["tracking_inflation_m"] for k, v in cal["links"].items()}
    ar = next(rt.glob("*RESULT*.zip"))
    if sha(ar.read_bytes()) != rows["archive_sha256"]:
        raise ValueError("Changed native archive")
    with ZipFile(ar) as z:
        log = z.read("logs/low_level_tracker.log").decode(errors="replace")

        def param(name):
            values = re.findall(
                r"\* /trajectory_execution_manager_node/"
                + re.escape(name)
                + r": ([\d.eE+-]+)",
                log,
            )
            if len(values) != 1:
                raise ValueError("Missing control parameter " + name)
            return float(values[0])

        accel = np.array(
            [param("mpc/joint_acceleration_limits/" + j) for j in model.joints]
        )
        rate = param("execution/rate")
        prior, possible, hit, complete = possible_inputs(z, stage, tag)
        known, through, occupied, origin = native_knowledge(
            case, prior, src["initial_snapshot_ros_ns"]
        )
        knowledge = (prior, known, through, occupied, possible, hit, complete)
        samples, tf, topics = physical_stream(
            z, model.joints, set(e["replayed_decision_ns"] for e in rows["stops"])
        )
        tr = {int(d["sample_ros_ns"]): d for _, d in messages(z, "tracker_summary")}
    times = np.array(sorted(samples), dtype=np.int64)
    trtimes = np.array(sorted(tr), dtype=np.int64)
    by_exec = {v["exec_ns"]: v for v in r3["timeline"]["trajectories"]}
    full = []
    for e in rows["stops"]:
        owner = e["execution_stamp_ns"]
        t = e["replayed_decision_ns"]
        traj = by_exec.get(owner)
        next_ros = traj.get("next_tracker_accept_ros_s") if traj else None
        next_ns = round(next_ros * 1e9) if next_ros is not None else None
        settled = min(
            (
                x
                for x, v in tr.items()
                if x >= t
                and int(v["execution_stamp_ns"]) == owner
                and v["execution_state"] == "STOPPED_HOLD"
            ),
            default=None,
        )
        ia, ib, end = interval_frames(times, t, settled, next_ns, w["end_ros_ns"])
        ids = times[ia:ib]
        physical = [atom(*samples[int(h)], h) for h in ids]
        geom = measured_clearance(
            model, ids, np.array([samples[int(h)][0] for h in ids]), knowledge, margins
        )
        for i, r in enumerate(physical):
            r.update(geom[i])
        hdr, hdr_source = native_sample_stamp(e)
        active = atom(*samples[hdr], hdr) if hdr in samples else None
        source_replay = None
        if active and e["reason"] == "measured_state_unavailable":
            _, _, sure, maybe = known_bounds(t, *knowledge)
            q, dq = samples[hdr]
            source_replay = stop_bounds(
                model,
                signed,
                stop_path(q, dq, accel, max(0, (t - hdr) / 1e9), 1 / rate),
                sure,
                maybe,
                margins,
            )
        before = [int(x) for x in times[max(0, ia - 1) : ia + 1]]
        around = []
        for h in before:
            around.append(atom(*samples[h], h))
        trial = e.get("plausible_measured_states", [])
        if active is None and trial:
            plausible = [
                abs(samples[p["measured_stamp_ns"]][1]).max()
                for p in trial
                if p["measured_stamp_ns"] in samples
            ]
        else:
            plausible = []
        trx = int(np.searchsorted(trtimes, t))
        nearby = [
            dict(
                sample_stamp_ns=int(h),
                state=tr[int(h)]["execution_state"],
                source=tr[int(h)]["source"],
                execution_stamp_ns=int(tr[int(h)]["execution_stamp_ns"]),
            )
            for h in trtimes[max(0, trx - 1) : trx + 2]
        ]
        low = minimum_frame(physical, "lower_extra_m")
        upper = minimum_frame(physical, "upper_extra_m")
        minimum_actual = dict(
            lower_extra_m=low["lower_extra_m"] if low else None,
            upper_extra_m=upper["upper_extra_m"] if upper else None,
            possible_witness=(low or {}).get("possible_witness"),
            definite_witness=(upper or {}).get("definite_witness"),
            min_lower_stamp=(low or {}).get("stamp_ns"),
            min_upper_stamp=(upper or {}).get("stamp_ns"),
        )
        end_reason = (
            "settled"
            if end == settled
            else "replaced"
            if end == next_ns
            else "right_censored"
        )
        full.append(
            dict(
                tag=tag,
                execution_stamp_ns=owner,
                decision_ros_ns=t,
                reason=e["reason"],
                trigger=e["trigger"],
                native_link=e.get("link"),
                native_center_m=e.get("center_m"),
                native_map_stamp_ns=e.get("map_stamp_ns"),
                map_age_s=e.get("map_age_s"),
                native_measured_header=hdr,
                header_source=hdr_source,
                native_measured_age_s=e.get(
                    "measured_age_s", (t - hdr) / 1e9 if hdr is not None else None
                ),
                latest_controller_physical_state=active,
                native_candidate_speed_range_rad_s=[
                    float(min(plausible)),
                    float(max(plausible)),
                ]
                if plausible
                else None,
                exact_independent_joint_state_at_decision=t in samples,
                independent_adjacent_physics=around,
                tf_children_exact=tf.get(t, []),
                root_source_replay_if_using_stale_state=source_replay,
                predicted_margin_result=e["spatial_status"],
                predicted_lower_extra_m=e.get("lower_extra_m"),
                predicted_upper_extra_m=e.get("upper_extra_m"),
                predicted_geometry_sources=trial
                if trial
                else e.get("independent_physics_samples", []),
                actual_settlement_ns=settled,
                actual_observed_through_ns=end,
                end_reason=end_reason,
                actual_measured_sweep=minimum_actual,
                actual_sweep_poses=physical,
                actual_pose_count=len(physical),
                maximum_actual_header_gap_ms=float(np.diff(ids).max() * 1e-6)
                if len(ids) > 1
                else None,
                actual_sample_inside_margin=sum(
                    r["status"] == "within" for r in physical
                ),
                actual_sample_inconclusive=sum(
                    r["status"] == "unresolved" for r in physical
                ),
                tracker_before_and_after=nearby,
                retained_native_cause_proven=True,
                native_cause_has_spatial_test=e["trigger"] == "geometry",
            )
        )
    write(
        out / "windows" / (tag + ".json"),
        dict(
            tag=tag,
            raw_archive_sha256=rows["archive_sha256"],
            bag_sha256=rows["bag_sha256"],
            topics=topics,
            map_receipts=origin,
            joints=model.joints,
            stops=full,
        ),
    )
    return full


def summary(out):
    records = [
        e for p in sorted((out / "windows").glob("*.json")) for e in read(p)["stops"]
    ]
    flat = []
    for e in records:
        actual = e["actual_measured_sweep"]
        evidence = e["latest_controller_physical_state"] or {}
        witness = actual["definite_witness"] or {}
        flat.append(
            dict(
                tag=e["tag"],
                execution_stamp_ns=e["execution_stamp_ns"],
                decision_ros_ns=e["decision_ros_ns"],
                reason=e["reason"],
                native_trigger_link=e["native_link"],
                native_trigger_center=json.dumps(e["native_center_m"]),
                map_age_s=e["map_age_s"],
                native_measured_header_ns=e["native_measured_header"],
                native_measured_age_s=e["native_measured_age_s"],
                native_speed_rad_s=evidence.get("maximum_joint_speed_rad_s"),
                possible_native_speed_rad_s=json.dumps(
                    e["native_candidate_speed_range_rad_s"]
                ),
                predicted_margin_status=e["predicted_margin_result"],
                predicted_clearance_lower_m=e["predicted_lower_extra_m"],
                predicted_clearance_upper_m=e["predicted_upper_extra_m"],
                exact_decision_pose=e["exact_independent_joint_state_at_decision"],
                actual_samples=e["actual_pose_count"],
                nearest_definite_forbidden_link=witness.get("link"),
                nearest_definite_forbidden_center=json.dumps(witness.get("center_m")),
                actual_sampled_clearance_lower_m=actual["lower_extra_m"],
                actual_sampled_clearance_upper_m=actual["upper_extra_m"],
                actual_samples_inside=e["actual_sample_inside_margin"],
                actual_sampled_undecided=e["actual_sample_inconclusive"],
                settled_ros_ns=e["actual_settlement_ns"],
                end_reason=e["end_reason"],
            )
        )
    write_csv(out / "stop_attribution.csv", flat)
    counts = {
        reason: dict(
            count=sum(x["reason"] == reason for x in records),
            result=dict(
                Counter(
                    x["predicted_margin_result"]
                    for x in records
                    if x["reason"] == reason
                )
            ),
        )
        for reason in sorted({x["reason"] for x in records})
    }
    write(
        out / "stop_attribution.json",
        dict(
            by_native_reason=counts,
            windows=sorted({e["tag"] for e in records}),
            map_deadline_s=0.1,
            joint_deadline_s=0.05,
            scope="The actual sweep is over real physics headers through the first settled owner report. Its gaps are stated. A command or a source-state calculation cannot fill a missing physical observation at the stop instant. Missing evidence short-circuits before a link or target is tested.",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    if os.environ.get("CARE_STOP_CAUSE_AUDIT") != "true":
        p.error("Set CARE_STOP_CAUSE_AUDIT=true for offline scoring")
    for tag in a.tags:
        rows = analyze(
            a.workspace.resolve(), a.stage.resolve(), a.output.resolve(), tag
        )
        print(tag, len(rows), flush=True)
    summary(a.output)


if __name__ == "__main__":
    main()
