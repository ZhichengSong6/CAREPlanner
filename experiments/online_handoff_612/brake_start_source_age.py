"""Bound physical braking from the timestamp of a delayed measured source as well as the trigger."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from brake_start_envelope import (
    N,
    geometry,
    monotone,
    physics_slice,
    save_csv,
    serialize,
    speed_bin,
)
from brake_start_trials import FLOOR, MODEL, STUDY, read
from calibrate_tracking_envelope import displacements, save_json, sha

MAX_AGE = 50_000_000
SCHEME = "g1-ode-source-age-50ms-v2"


def run_one(args):
    w, out, co, file = args
    dst = out / co / "source_age" / file.name
    if dst.is_file():
        saved = read(dst)
        if saved["source_trial_sha256"] == sha(file) and saved["scheme"] == SCHEME:
            return saved
    rec = read(file)
    meta = read(out / co / "measured" / file.name)
    d = read(out / co / "design.json")
    if rec["kind"] == "start":
        return None
    lo = rec["trigger_ros_ns"]
    end = rec["settled_native_ros_ns"]
    beg = rec["begin_ros_ns"]
    session = out / co / "sessions" / rec["session"]
    a = physics_slice(session / "physics.bin", lo - MAX_AGE, end)
    ts = a["ns"]
    it = ts.searchsorted(lo)
    ist = np.arange(it + 1)
    stop = np.arange(it, len(a))
    z = np.load(file.with_suffix(".npz"))
    joints = z["joint"]
    select = (joints[:, 0] <= lo) & (joints[:, 0] >= lo - MAX_AGE)
    available = joints[select]
    if not len(available):
        raise ValueError("No real source in 50ms prior to trigger")
    latest = int(available[-1, 0])
    il = int(ts.searchsorted(latest))
    if np.abs(a["q"][il] - available[-1, 1:8]).max() > 1e-6:
        raise ValueError("Gazebo and latest real JointState differ")
    # Every exact ODE state in the 50-ms interval is retained as a possible
    # earlier source. Only original /joint_states headers are called observed
    # source messages; the other 1 ms phases are additional latency challenges.
    g, points = geometry(w / MODEL)
    lever = np.array([d["lever_m"][l] for l in d["links"]])
    poses = g.poses(
        d["links"], np.vstack((a["q"][ist], a["q"][stop], a["post_q"][stop]))
    )
    kt = np.array([k["t_s"] for k in rec["reference_knots"]])
    kv = np.array([k["v"] for k in rec["reference_knots"]])
    signed = np.column_stack(
        [np.interp((ts[ist] - beg) * 1e-9, kt, kv[:, i]) for i in range(7)]
    )
    source_ages = (lo - ts[ist]) * 1e-9
    result = {}
    for li, link in enumerate(d["links"]):
        allp = poses[link]
        n = len(ist)
        ss = allp[n:]
        s0 = allp[n : n + 1]
        starts = allp[:n]
        trigger_s = next(
            c["value"] for c in meta["links"][link]["s"] if c["value"] is not None
        )
        measured_low, exact_latest = displacements(
            np.broadcast_to(starts[il], ss.shape), ss, points[link]
        )
        upper_latest = float(exact_latest.max())
        _, DS = displacements(starts, np.broadcast_to(s0, starts.shape), points[link])
        # Certified upper uses the material-point triangle inequality over
        # the full actual ODE trajectory. The end poses give true witnesses
        # for the size of any conservatism from this temporal decomposition.
        lower0, _ = displacements(
            starts, np.broadcast_to(ss[-1], starts.shape), points[link]
        )
        lower1, _ = displacements(
            starts, np.broadcast_to(s0, starts.shape), points[link]
        )
        lower = np.maximum(lower0, lower1)
        upper = trigger_s + DS
        upper[il] = upper_latest
        lower[il] = max(lower[il], float(measured_low.max()))
        if np.max(lower - upper) > 1e-8:
            raise ValueError("Proven material bound inconsistency")
        physical = np.abs(a["v"][ist]) @ lever[li]
        refspeed = np.abs(signed) @ lever[li]
        bounds = []
        for b in range(N):
            labels = {}
            allids = []
            for name, role in [
                ("source_measured", physical),
                ("source_signed", refspeed),
            ]:
                keys = np.flatnonzero(speed_bin(role) == b)
                if not len(keys):
                    continue
                allids.extend(keys)
                i = int(keys[np.argmax(upper[keys])])
                labels[name] = dict(
                    upper=float(upper[i]),
                    lower_witness=float(np.max(lower[keys])),
                    age_ms=float(source_ages[i] * 1000),
                    v_mps=float(role[i]),
                    samples=len(keys),
                )
            if allids:
                i = int(allids[np.argmax(upper[allids])])
                bounds.append(
                    dict(
                        upper=float(upper[i]),
                        lower_witness=float(np.max(lower[allids])),
                        witness_source_ns=int(ts[i]),
                        source_age_ms=float(source_ages[i] * 1000),
                        roles=labels,
                    )
                )
            else:
                bounds.append(None)
        result[link] = dict(
            s_trigger_m=float(trigger_s),
            s_latest_source_m=upper_latest,
            latest_source_speed_mps=float(physical[il]),
            s_latest_signed_source_mps=float(refspeed[il]),
            actual_latest_origin_shift_m=float(DS[il]),
            s_50ms_bin=bounds,
            measured_seed_speed_mps=physical.tolist(),
            signed_seed_speed_mps=refspeed.tolist(),
            s_50ms_upper_m=upper.tolist(),
            s_50ms_lower_m=lower.tolist(),
            terminal_witness_interval_max_gap_m=float(np.max(upper - lower)),
        )
    r = dict(
        scheme=SCHEME,
        cohort=co,
        index=rec["index"],
        kind=rec["kind"],
        split=rec["split"],
        actual_latest_source_age_ms=(lo - latest) * 1e-6,
        latest_source_header_ns=latest,
        trigger_ns=lo,
        target_scope_source_age_ms=50,
        available_observed_previous_headers=len(available),
        extra_phase_poses=len(ist),
        source_trial_sha256=sha(file),
        links=result,
    )
    save_json(dst, r)
    return r


def cohort_data(w, out, co):
    cases = [
        p
        for p in sorted((out / co / "trials").glob("*.json"))
        if read(p)["kind"] != "start" and (out / co / "measured" / p.name).exists()
    ]
    with ProcessPoolExecutor(5) as ex:
        return list(ex.map(run_one, [(w, out, co, p) for p in cases], chunksize=2))


def maxima(records, link):
    vec = np.full(N, np.nan)
    witness = [None] * N
    for r in records:
        for b, a in enumerate(r["links"][link]["s_50ms_bin"]):
            if a is not None and (not np.isfinite(vec[b]) or a["upper"] > vec[b]):
                vec[b] = a["upper"]
                witness[b] = dict(
                    cohort=r["cohort"],
                    index=r["index"],
                    source_ns=a["witness_source_ns"],
                    trigger_ns=r["trigger_ns"],
                    upper_m=a["upper"],
                    witnessed_lower_m=a["lower_witness"],
                    age_ms=a["source_age_ms"],
                )
    return vec, witness


def check(model, records):
    errs = []
    outside = set()
    ex = set()
    possible = set()
    count = 0
    for r in records:
        for l, m in model["links"].items():
            test = r["links"][l]
            upper = np.asarray(test["s_50ms_upper_m"])
            lower = np.asarray(test["s_50ms_lower_m"])
            for role, field in [
                ("source_measured", "measured_seed_speed_mps"),
                ("source_signed", "signed_seed_speed_mps"),
            ]:
                v = np.asarray(test[field])
                b = speed_bin(v)
                bound = np.asarray([np.nan if k is None else k for k in m["s_m"]])[b]
                count += len(v)
                supported = (v <= m["max_calibrated_speed_mps"] + 1e-10) & np.isfinite(
                    bound
                )
                if (~supported).any():
                    outside.add((r["cohort"], r["index"]))
                bad = supported & (upper > bound + 1e-10)
                if bad.any():
                    possible.add((r["cohort"], r["index"]))
                    if (supported & (lower > bound + 1e-10)).any():
                        ex.add((r["cohort"], r["index"]))
                    i = int(np.argmax(np.where(bad, upper - bound, -np.inf)))
                    errs.append(
                        dict(
                            cohort=r["cohort"],
                            index=r["index"],
                            link=l,
                            bin=int(b[i]),
                            role=role,
                            lower=float(lower[i]),
                            upper=float(upper[i]),
                            frozen_s_m=float(bound[i]),
                            source_age_ms=float(50 - i),
                        )
                    )
    return dict(
        brake_trials=len(records),
        source_pose_link_role_observations=count,
        trial_outside_domain=len(outside),
        definite_exceeding_trials=len(ex),
        upper_bound_exceeding_trials=len(possible),
        witnesses=errs,
    )


def prepare_model(w, out, origin="v3"):
    records = []
    for co in ("main", "external", "domain_train"):
        records += cohort_data(w, out, co)
    primary = [r for r in records if r["cohort"] == "main" and r["split"] == "train"]
    original_hold = [
        r for r in records if r["cohort"] == "main" and r["split"] == "validation"
    ]
    assert (
        len(primary) == 280
        and len(original_hold) == 120
        and len([r for r in records if r["cohort"] == "external"]) == 120
    )
    model = read(out / (origin + "_brake_start.json"))
    model["version"] = "v3_age50"
    model["trigger_only_source_sha256"] = sha(out / (origin + "_brake_start.json"))
    model["max_joint_state_age_s"] = 0.050
    model["stopping_origin_contract"] = (
        "s_trigger_m retains original true trigger. s_m covers the material displacement from a measured source up to 50ms before trigger through true physical settlement; checked at every 1ms phase on real ODE, latest actual JointState origin also evaluated directly."
    )
    allcases = []
    for link, m in model["links"].items():
        train, wt = maxima(primary, link)
        observed, ww = maxima(records, link)
        old = np.array([np.nan if v is None else v for v in m["s_m"]])
        additional = monotone(1.2 * observed)
        updated = monotone(np.fmax(old, additional))
        m.update(
            s_trigger_m=m["s_m"][:],
            s_source_age_50ms_m=serialize(additional),
            source_age_training_maxima=wt,
            source_age_all_calibration_maxima=ww,
            s_m=serialize(updated),
            r_m=serialize(
                FLOOR
                + np.asarray([np.nan if x is None else x for x in m["e_m"]])
                + updated
            ),
        )
        for r in records:
            q = r["links"][link]
            allcases.append(
                dict(
                    cohort=r["cohort"],
                    index=r["index"],
                    split=r["split"],
                    kind=r["kind"],
                    link=link,
                    actual_latest_source_age_ms=r["actual_latest_source_age_ms"],
                    source_ros_ns=r["latest_source_header_ns"],
                    trigger_ns=r["trigger_ns"],
                    trigger_s_m=q["s_trigger_m"],
                    s_from_actual_latest_source_m=q["s_latest_source_m"],
                    origin_shift_m=q["actual_latest_origin_shift_m"],
                    upper_50ms_all_bins=max(b["upper"] for b in q["s_50ms_bin"] if b),
                    age50_max_witnessed_lower_m=max(
                        b["lower_witness"] for b in q["s_50ms_bin"] if b
                    ),
                )
            )
    save_csv(out / "source_age_50ms_calibration.csv", allcases)
    save_json(out / "v3_age50_brake_start.json", model)
    save_json(
        out / "v3_age50_freeze.json",
        dict(
            sha256=sha(out / "v3_age50_brake_start.json"),
            trigger_only_sha256=model["trigger_only_source_sha256"],
            source=sha(Path(__file__)),
            calibration_brake_trials=len(records),
            earliest_actual_source_age_ms=min(
                r["actual_latest_source_age_ms"] for r in records
            ),
            maximum_actual_source_age_ms=max(
                r["actual_latest_source_age_ms"] for r in records
            ),
            max_supported_source_age_s=0.05,
        ),
    )
    save_json(
        out / "v3_age50_original_validation_recheck.json", check(model, original_hold)
    )
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["measure", "fit", "verify"])
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--cohort", default="main")
    a = p.parse_args()
    w = Path(__file__).resolve().parents[2]
    out = a.workspace.resolve() / STUDY / "612_round7/g1"
    if a.action == "measure":
        print(len(cohort_data(w, out, a.cohort)))
    elif a.action == "fit":
        prepare_model(w, out)
    else:
        v = read(out / "v3_age50_brake_start.json")
        if (
            sha(out / "v3_age50_brake_start.json")
            != read(out / "v3_age50_freeze.json")["sha256"]
        ):
            raise ValueError("Changed frozen delayed-source table")
        r = cohort_data(w, out, a.cohort)
        save_json(out / (a.cohort + "_age50_verification.json"), check(v, r))
