"""Freeze stop-model physical residuals on six F2 windows; verify F3 on a separate data path."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from audit_f2_margin_entry import model_at
from attribute_stop_causes_f3 import interval_frames
from calibrate_tracking_envelope import (
    MODEL,
    displacements,
    primitive_samples,
    save_json,
    sha,
)
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, read
from f2_speed_calibration import ee_speed, velocity_states
from score_tracking_stops import tracker_events
from slow_motion_attribution import messages
from unknown_distance_tracking import endpoint_transform

TRAIN = (
    "c616f2clutter1",
    "c616f2clutter2",
    "c616f2clutter3",
    "c616f2empty1",
    "c616f2rempty2",
    "c616f2empty3",
)
SCHEMA = "care_braking_response_v1"


def link_errors(g, links, ref, act):
    fk = g.poses(links, ref)
    actual = g.poses(links, act)
    lower = np.zeros((len(ref), len(links)))
    upper = np.zeros_like(lower)
    for j, lname in enumerate(links):
        shapes = [primitive_samples(p) for p in g.geometry_by_link[lname]]
        lower[:, j], upper[:, j] = displacements(fk[lname], actual[lname], shapes)
    return lower, upper


def valid_slice(stamps, now, owner, tr, trajectory, stop_end):
    settled = min(
        (
            s
            for s, who, mode in tr
            if s >= now and who == owner and mode == "STOPPED_HOLD"
        ),
        default=None,
    )
    announced = min(
        (
            s
            for s, who, mode in tr
            if s >= now and who == owner and mode in ("STOPPING", "STOPPED_HOLD")
        ),
        default=None,
    )
    next_stamp = trajectory.get("next_tracker_accept_ros_s")
    next_stamp = round(next_stamp * 1e9) if next_stamp is not None else None
    a, b, cutoff = interval_frames(stamps, now, settled, next_stamp, stop_end)
    if next_stamp is not None and cutoff == next_stamp:
        outcome = "replaced_before_recorded_settle"
    elif settled is not None and cutoff == settled:
        outcome = "tracker_confirmed_settle"
    else:
        outcome = "right_censored_window_end"
    return (
        a,
        b,
        dict(
            end_ros_ns=int(cutoff),
            first_tracker_stopping_ros_ns=announced,
            tracker_confirmed_settle_ns=settled,
            next_tracker_accept_ros_ns=next_stamp,
            scope=outcome,
        ),
    )


def source(root, stage, out, tag):
    d = root / STUDY / "612_round6"
    case = d / stage / "window_inputs" / tag
    runtime = case / "baseline/fixed/runtime"
    rec = read(case / "baseline/runs" / (tag + ".json"))
    win = rec["result"]["benchmark_window"]
    if (
        not win["valid"]
        or rec["actual_environment"].get("CARE_SPEED_SCHEDULED_MARGIN") != "true"
    ):
        raise ValueError("Model requires valid speed-scheduled tracking")
    (path,) = runtime.glob("*live_" + tag + ".zip")
    model = runtime / MODEL
    if not model.exists():
        model = root / STUDY / "612_round3/replay_runtime" / MODEL
    g = RobotGeometry(model)
    links = sorted(set(g.geometry_by_link) - set(g.fixed_links))
    ep = endpoint_transform(g)
    scores = d / stage / "window_scores" / (tag + ".json")
    timeline = {r["exec_ns"]: r for r in read(scores)["timeline"]["trajectories"]}
    deploy = read(case / "deployment.json")
    if sha(path) != rec["result"]["archive_sha256"]:
        raise ValueError("Archive hash mismatch")
    lower = []
    upper = []
    ts = []
    seqs = []
    measured_ee = []
    nominal_ee = []
    events = []
    with ZipFile(path) as z:
        log = z.read("logs/low_level_tracker.log").decode(errors="replace")

        def param(key):
            s = re.findall(
                r"\* /trajectory_execution_manager_node/"
                + re.escape(key)
                + r": ([.0-9eE+-]+)",
                log,
            )
            if len(s) != 1:
                raise ValueError("Missing native control parameter " + key)
            return float(s[0])

        period = 1 / param("execution/rate")
        acc = np.array([param("mpc/joint_acceleration_limits/" + j) for j in g.joints])
        sm, rx, state, baghash = velocity_states(z, g.joints)
        trace = [
            (
                int(v["sample_ros_ns"]),
                int(v["execution_stamp_ns"]),
                v["execution_state"],
            )
            for _, v in messages(z, "tracker_summary")
        ]
        for event in tracker_events(log):
            now = int(event.get("decision_ros_ns", event["stamp_ns"]))
            owner = int(event["execution_stamp_ns"])
            if now < win["start_ros_ns"] or now > win["end_ros_ns"]:
                continue
            r = dict(
                tracker_token_ns=owner,
                stop_decision_ros_ns=now,
                reason=event["reason"],
                native_event=event,
            )
            events.append(r)
            if not (
                "joint_stamp_ns" in event
                and "used_q" in event
                and "used_dq" in event
                and owner in timeline
            ):
                r["excluded"] = (
                    "missing exact native control seed or accepted trajectory"
                )
                continue
            seed = int(event["joint_stamp_ns"])
            age = (now - seed) * 1e-9
            idx = int(np.searchsorted(sm, seed))
            if not (0 <= age <= 0.05 and idx < len(sm) and sm[idx] == seed):
                r["excluded"] = "no valid fresh measured seed"
                continue
            joint = np.r_[event["used_q"], event["used_dq"]]
            if not np.allclose(joint, state[idx], atol=1e-12, rtol=0):
                raise ValueError("Native q/dq differs from measured bag")
            a, b, span = valid_slice(
                sm, now, owner, trace, timeline[owner], win["end_ros_ns"]
            )
            r.update(span)
            if (
                not span["first_tracker_stopping_ros_ns"]
                or span["first_tracker_stopping_ros_ns"] > span["end_ros_ns"]
                or b <= a
            ):
                r["excluded"] = "missing matched stopping activity or physical samples"
                continue
            tm = sm[a:b]
            meas = state[a:b, :7]
            reaction = age + period
            actual_speed = ee_speed(g, joint[None, :7], joint[None, 7:], ep)[0]
            qhat, vhat = model_at(
                joint[:7], joint[7:], acc, reaction, (tm - seed) * 1e-9
            )
            expected_speed = ee_speed(g, qhat, vhat, ep)
            observed_speed = ee_speed(g, meas, state[a:b, 7:], ep)
            speed_error = np.abs(observed_speed - expected_speed)
            measured_ee.append(observed_speed)
            nominal_ee.append(expected_speed)
            lo, hi = link_errors(g, links, qhat, meas)
            if not np.isfinite(hi).all():
                raise ValueError("Nonfinite physical residual")
            off = sum(map(len, ts))
            ts.append(tm)
            upper.append(hi)
            lower.append(lo)
            seqs.append(np.full(len(tm), owner, np.int64))
            r.update(
                physical_samples=len(tm),
                first_physical_ros_ns=int(tm[0]),
                last_physical_ros_ns=int(tm[-1]),
                array_offset=off,
                max_by_link_m=dict(zip(links, hi.max(axis=0).tolist())),
                lower_at_global_max_m={
                    link: float(lo[np.argmax(hi[:, i]), i])
                    for i, link in enumerate(links)
                },
                witness_by_link_ros_ns={
                    link: int(tm[np.argmax(hi[:, i])]) for i, link in enumerate(links)
                },
                native_q=joint[:7].tolist(),
                native_dq=joint[7:].tolist(),
                max_abs_joint_speed_rad_s=float(abs(joint[7:]).max()),
                max_ee_speed_error_mps=float(speed_error.max()),
                ee_speed_error_witness_ros_ns=int(tm[np.argmax(speed_error)]),
                ee_speed_witness_nominal_mps=float(
                    expected_speed[np.argmax(speed_error)]
                ),
                ee_speed_witness_physical_mps=float(
                    observed_speed[np.argmax(speed_error)]
                ),
                seed_ee_mps=float(actual_speed),
                reaction_s=reaction,
                age_s=age,
                physical_seed_ros_ns=seed,
                first_recorded_actor_receipt_ros_ns=int(rx[idx]),
                state_ros_ns_scope="actual simulator header at every frame, including confirmed settled endpoint",
                trajectory_seq=timeline[owner].get("track_seq"),
                track_source_sha256=sha(scores),
            )
    low = np.vstack(lower) if lower else np.zeros((0, len(links)))
    high = np.vstack(upper) if upper else low.copy()
    f = out / "frames" / (tag + ".npz")
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        f,
        ros_ns=np.concatenate(ts) if ts else np.array([], np.int64),
        token_ns=np.concatenate(seqs) if seqs else np.array([], np.int64),
        measured_ee_mps=np.concatenate(measured_ee) if measured_ee else np.zeros(0),
        nominal_ee_mps=np.concatenate(nominal_ee) if nominal_ee else np.zeros(0),
        lower_m=low,
        upper_m=high,
    )
    ds = [{"path": f.name, "sha256": sha(f)}]
    refs = [
        (stage + "Deployment", case / "deployment.json"),
        ("tracking_source", scores),
        ("physical_archive", path),
    ]
    signature = {k: sha(p) for k, p in refs}
    r = dict(
        tag=tag,
        stage=stage,
        urdf_sha256=g.sha,
        endpoint_urdf_sha256=ep[2],
        source_sha256=signature,
        archive_sha256=sha(path),
        fixed_speed_margin_sha256=deploy.get("handoff_612_changes", {}).get(
            "tracking_speed_envelope.json"
        ),
        bag_sha256=baghash,
        frame_evidence=ds,
        raw_grid_receipt_hashes={
            p.name: sha(p) for p in (case / "receipts").glob("map.jsonl.*.jsonl.gz")
        },
        links=links,
        joint_names=g.joints,
        control_period_s=period,
        acceleration_rad_s2=acc.tolist(),
        events=events,
        physical_samples=len(high),
        native_stop_count=len(events),
        used_stops=sum("physical_samples" in e for e in events),
    )
    save_json(out / "windows" / (tag + ".json"), r)
    print(tag, r["used_stops"], r["physical_samples"], flush=True)
    return r


def job(spec):
    return source(*spec)


def freeze(root):
    out = root / STUDY / "612_round6/f3"
    raw = out / "braking_training"
    artfile = out / "braking_response.json"
    if artfile.exists():
        raise ValueError("A braking response is already frozen")
    with ProcessPoolExecutor(max_workers=3) as workers:
        windows = list(workers.map(job, [(root, "f2", raw, t) for t in TRAIN]))
    links = windows[0]["links"]
    joints = windows[0]["joint_names"]
    usable = [
        (w["tag"], e) for w in windows for e in w["events"] if "physical_samples" in e
    ]
    if not usable or any(
        w["links"] != links or w["joint_names"] != joints for w in windows
    ):
        raise ValueError("Missing or inconsistent stop seed data")
    if (
        len({w["urdf_sha256"] for w in windows}) != 1
        or len(
            {(w["control_period_s"], tuple(w["acceleration_rad_s2"])) for w in windows}
        )
        != 1
    ):
        raise ValueError("Changed braking contract")
    table = {}
    for name in links:
        tag, e = max(usable, key=lambda u: u[1]["max_by_link_m"][name])
        high = e["max_by_link_m"][name]
        table[name] = dict(
            max_m=high,
            reserve_m=high * 1.2 + 0.001,
            witness_tag=tag,
            witness_token_ns=e["tracker_token_ns"],
            witness_ros_ns=e["witness_by_link_ros_ns"][name],
            witness_lower_m=e["lower_at_global_max_m"][name],
        )
    dq = np.array([e["native_dq"] for _, e in usable])
    q = np.array([e["native_q"] for _, e in usable])
    ee = [e["seed_ee_mps"] for _, e in usable]
    rx = [e["reaction_s"] for _, e in usable]
    speed_tag, speed_event = max(usable, key=lambda r: r[1]["max_ee_speed_error_mps"])
    raw_speed_error = speed_event["max_ee_speed_error_mps"]
    art = dict(
        schema=SCHEMA,
        raw_max_ee_speed_error_mps=raw_speed_error,
        max_ee_speed_error_mps=raw_speed_error * 1.2,
        ee_speed_error_witness=dict(
            tag=speed_tag,
            token_ns=speed_event["tracker_token_ns"],
            ros_ns=speed_event["ee_speed_error_witness_ros_ns"],
            nominal_mps=speed_event["ee_speed_witness_nominal_mps"],
            actual_mps=speed_event["ee_speed_witness_physical_mps"],
        ),
        units="m",
        urdf_sha256=windows[0]["urdf_sha256"],
        endpoint_urdf_sha256=windows[0]["endpoint_urdf_sha256"],
        links=table,
        training_tags=list(TRAIN),
        training_windows=len(windows),
        total_stops=sum(w["native_stop_count"] for w in windows),
        used_stops=len(usable),
        measured_frames=sum(w["physical_samples"] for w in windows),
        source_stage="F2",
        outcomes=dict(Counter(e["scope"] for _, e in usable)),
        joint_order=joints,
        max_abs_joint_speed_rad_s=float(abs(dq).max()),
        max_abs_joint_speed_rad_s_by_joint=dict(
            zip(joints, abs(dq).max(axis=0).tolist())
        ),
        min_reaction_s=min(rx),
        max_reaction_s=max(rx),
        min_seed_q_rad=q.min(axis=0).tolist(),
        max_seed_q_rad=q.max(axis=0).tolist(),
        min_seed_ee_speed_mps=min(ee),
        max_seed_ee_speed_mps=max(ee),
        control_period_s=windows[0]["control_period_s"],
        model_acceleration_rad_s2=windows[0]["acceleration_rad_s2"],
        factor=1.2,
        additive_m=0.001,
        formula="per moving link 1.2 * maximum measured physical same-material-point residual upper bound + 0.001 m",
        support="Every valid recorded F2 decision from a fresh matched physical q/dq seed. Physical q on measured ROS headers from tracker stop decision through confirmed settled endpoint, successor acceptance excluded or benchmark cutoff. Observed speed/range does not certify unseen poses, transient frames between headers or a future actuator response; independent frozen validation is F3.",
        signatures={
            w["tag"]: sha(raw / "windows" / (w["tag"] + ".json")) for w in windows
        },
        source_code_sha256=sha(Path(__file__)),
    )
    save_json(artfile, art)
    save_json(
        out / "braking_frozen_receipt.json",
        dict(
            artifact_sha256=sha(artfile),
            training_tags=list(TRAIN),
            f3_inputs_seen=False,
        ),
    )
    return art


def validate(root, stage, tag):
    out = root / STUDY / "612_round6/f3"
    artfile = out / "braking_response.json"
    a = read(artfile)
    if (
        sha(artfile) != read(out / "braking_frozen_receipt.json")["artifact_sha256"]
        or tag in a["training_tags"]
    ):
        raise ValueError("Changed model or overlap with training")
    raw = out / "braking_held_out"
    w = source(root, stage, raw, tag)
    if w["urdf_sha256"] != a["urdf_sha256"] or w["links"] != list(a["links"]):
        raise ValueError("Mismatched braking geometry")
    if abs(w["control_period_s"] - a["control_period_s"]) > 1e-12 or not np.allclose(
        w["acceleration_rad_s2"], a["model_acceleration_rad_s2"], rtol=0, atol=1e-12
    ):
        raise ValueError("Changed braking assumptions")
    run_case = root / STUDY / "612_round6" / stage / "window_inputs" / tag
    actual = read(run_case / "baseline/runs" / (tag + ".json"))["actual_environment"]
    if actual.get("CARE_STOP_SWEEP_REFINEMENT") != "true":
        raise ValueError("F3 response reserve not active")
    stamp = sha(artfile)
    deployed = run_case / "baseline/fixed/runtime/braking_response.json"
    live = Path(actual["CARE_BRAKING_RESPONSE_FILE"])
    verified = (
        read(run_case / "deployment.json")
        .get("handoff_612_changes", {})
        .get("braking_response.json")
        == stamp
    )
    if not verified and not any(
        p.is_file() and sha(p) == stamp for p in (deployed, live)
    ):
        raise ValueError("Unverified executed F3 response model")
    speed_art = root / STUDY / "612_round6/f2/tracking_speed_envelope.json"
    fixed = read(speed_art)
    if (
        sha(speed_art)
        != read(root / STUDY / "612_round6/f2/frozen_receipt.json")["sha256"]
    ):
        raise ValueError("Changed F2 fallback model")
    lim = np.array([a["links"][link]["reserve_m"] for link in w["links"]])
    # The native reserve component outside its domain is the larger of each link's
    # fitted response reserve and its whole-speed fallback in the F2 artifact.
    backup = np.maximum(
        lim, np.array([fixed["links"][link]["fallback_m"] for link in w["links"]])
    )
    with np.load(raw / "frames" / (tag + ".npz")) as f:
        high = f["upper_m"]
        low = f["lower_m"]
        ts = f["ros_ns"]
        speed_error = np.abs(f["measured_ee_mps"] - f["nominal_ee_mps"])
    rr = []
    for e in w["events"]:
        if "physical_samples" not in e:
            continue
        supported = (
            e["max_abs_joint_speed_rad_s"] <= a["max_abs_joint_speed_rad_s"] + 1e-12
            and e["reaction_s"] <= a["max_reaction_s"] + 1e-12
        )
        applied = lim if supported else backup
        s = slice(e["array_offset"], e["array_offset"] + e["physical_samples"])
        over = high[s] - applied
        confirm = low[s] - applied
        k, link_index = np.unravel_index(np.argmax(over), over.shape)
        rr.append(
            dict(
                token_ns=e["tracker_token_ns"],
                scope=e["scope"],
                physical_frames=e["physical_samples"],
                in_training_speed_reaction_bounds=supported,
                confirmed_frames=int((confirm > 1e-12).any(axis=1).sum()),
                possible_frames=int((over > 1e-12).any(axis=1).sum()),
                fixed_reserve_only_possible_frames=int(
                    (high[s] > lim + 1e-12).any(axis=1).sum()
                ),
                ee_speed_error_exceedance_frames=int(
                    (speed_error[s] > a["max_ee_speed_error_mps"] + 1e-12).sum()
                ),
                max_ee_speed_error_mps=float(speed_error[s].max()),
                worst_signed_residual_m=float(over[k, link_index]),
                witness_ros_ns=int(ts[s][k]),
                witness_link=w["links"][link_index],
            )
        )
    result = dict(
        schema="care_braking_response_validation_v1",
        tag=tag,
        stage=stage,
        artifact_sha256=sha(artfile),
        window_source_sha256=sha(raw / "windows" / (tag + ".json")),
        events=rr,
        supported_stops=sum(s["in_training_speed_reaction_bounds"] for s in rr),
        all_stops=len(rr),
        unsupported_stops=sum(not v["in_training_speed_reaction_bounds"] for v in rr),
        source_f2_fallback_sha256=sha(speed_art),
        supported_ee_speed_error_exceedance_frames=sum(
            v["ee_speed_error_exceedance_frames"]
            for v in rr
            if v["in_training_speed_reaction_bounds"]
        ),
        ee_speed_error_exceedance_frames=sum(
            s["ee_speed_error_exceedance_frames"] for s in rr
        ),
        physical_frames=sum(s["physical_frames"] for s in rr),
        confirmed_frames=sum(s["confirmed_frames"] for s in rr),
        possible_frames=sum(s["possible_frames"] for s in rr),
        reserve_only_possible_frames=sum(
            s["fixed_reserve_only_possible_frames"] for s in rr
        ),
    )
    save_json(raw / "validation" / (tag + ".json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--stage", choices=["freeze", "validate"], required=True)
    p.add_argument("--tag")
    a = p.parse_args()
    root = a.workspace.resolve()
    if a.stage == "freeze":
        freeze(root)
    elif a.tag:
        validate(root, "f3", a.tag)
    else:
        p.error("validation requires --tag")
