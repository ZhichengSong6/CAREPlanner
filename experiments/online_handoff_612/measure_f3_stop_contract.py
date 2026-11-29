"""Measure original speed-dependent clearance at every F3 stop seed and its observed physical stop."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from audit_f2_margin_entry import model_at
from audit_mount_envelope import replay
from calibrate_tracking_envelope import MODEL, save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, read
from f2_speed_calibration import ee_speed, group_speed, velocity_states
from report_e2_policies import save_csv
from f2_speed_margins import speed_offset_lengths
from score_f2_window import causal_states
from score_tracking_stops import native_knowledge, possible_inputs
from signed_path_clearance import SignedGeometry
from unknown_distance_tracking import endpoint_transform


def analytic_braking_tube(geometry, kin, art, q0, v0, acc, reaction, center, link):
    """Continuous ideal stop directly in physical seconds, including near-static seeds."""
    t = np.unique(np.r_[0.0, reaction, reaction + np.abs(v0) / acc])
    dt = np.diff(t)
    endpoint = endpoint_transform(kin)
    lengths = speed_offset_lengths(
        kin.path.with_name("Arm.urdf"), kin.frame, tuple(kin.joints)
    )[1:]
    chosen = np.array([p["link"] == link for p in geometry.primitives])
    lever = geometry.lever[chosen]
    m = np.asarray(art["links"][link]["margin_m"])
    pos, vel = model_at(q0, v0, acc, reaction, t)
    raw = geometry.link_distances(pos, center[None])[:, 0, geometry.links.index(link)]
    speed = ee_speed(kin, pos, vel, endpoint)
    margin = m[group_speed(speed)]
    k = int(np.argmin(raw - margin))
    upper = float(raw[k] - margin[k])
    raw_upper = float(raw.min())
    lower = raw_lower = -np.inf
    w = dict(
        t_after_measured_s=float(t[k]),
        raw_distance_m=float(raw[k]),
        ee_speed_mps=float(speed[k]),
        margin_m=float(margin[k]),
    )
    for divisions in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        i = np.repeat(np.arange(len(dt)), divisions)
        phase = np.tile(np.arange(divisions), len(dt)) / divisions
        width = dt[i] / divisions
        left = t[i] + dt[i] * phase
        right = left + width
        mid = left + 0.5 * width
        q, vm = model_at(q0, v0, acc, reaction, mid)
        _, vl = model_at(q0, v0, acc, reaction, left)
        _, vr = model_at(q0, v0, acc, reaction, right)
        vmax = np.maximum(abs(vl), abs(vr))
        decels = acc * (
            (right[:, None] > reaction) & (left[:, None] < reaction + abs(v0) / acc)
        )
        observed = geometry.solid_distances(q, center[None])[:, 0, chosen]
        span = (vmax * (0.5 * width)[:, None]) @ lever.T
        sure = (observed - span).min(axis=1)
        actual = observed.min(axis=1)
        sm = ee_speed(kin, q, vm, endpoint)
        # Bounding the EE linear acceleration uses individual upstream rotation and
        # angular acceleration maxima. No finite difference divides by a tiny knot.
        drift = (
            0.5
            * width
            * ((np.cumsum(vmax, axis=1) ** 2 + np.cumsum(decels, axis=1)) @ lengths)
        )
        lo, hi = group_speed(np.maximum(0.0, sm - drift)), group_speed(sm + drift)
        bound_m = np.max(
            np.stack(
                [np.where((lo <= j) & (hi >= j), r, -np.inf) for j, r in enumerate(m)]
            ),
            axis=0,
        )
        lower = max(lower, float(np.min(sure - bound_m)) - 1e-10)
        used = m[group_speed(sm)]
        k = int(np.argmin(actual - used))
        if actual[k] - used[k] < upper:
            upper = float(actual[k] - used[k])
            w = dict(
                t_after_measured_s=float(mid[k]),
                raw_distance_m=float(actual[k]),
                ee_speed_mps=float(sm[k]),
                margin_m=float(used[k]),
            )
        raw_lower = max(raw_lower, float(sure.min()) - 1e-10)
        raw_upper = min(raw_upper, float(actual.min()))
        if upper - lower < 5e-6:
            break
    return dict(
        continuous_effective_clearance_interval_m=[lower, upper],
        continuous_raw_distance_interval_m=[raw_lower, raw_upper],
        subdivisions_per_knot=divisions,
        closest_sample=w,
    )


def domain(v, reaction, art):
    fast = v > art["max_abs_joint_speed_rad_s"] + 1e-12
    late = reaction > art["max_reaction_s"] + 1e-12
    if fast and late:
        return "speed_and_reaction"
    if fast:
        return "speed_only"
    if late:
        return "reaction_only"
    return "inside"


def evaluate(root, tag):
    base = root / STUDY / "612_round6"
    d = base / "f3"
    held = d / "braking_held_out"
    case = d / "window_inputs" / tag
    runtime = case / "baseline/fixed/runtime"
    src = held / "windows" / (tag + ".json")
    w = read(src)
    val = read(held / "validation" / (tag + ".json"))
    so = {r["token_ns"]: r for r in val["events"]}
    fixed = read(root / STUDY / "612_round5/e1/tracking_envelope.json")
    art = read(base / "f2/tracking_speed_envelope.json")
    brake = read(d / "braking_response.json")
    if (
        sha(d / "braking_response.json") != val["artifact_sha256"]
        or sha(src) != val["window_source_sha256"]
    ):
        raise ValueError("Wrong frozen reserve or stopping frames")
    model = runtime / MODEL
    if not model.exists():
        model = root / STUDY / "612_round3/replay_runtime" / MODEL
    g = RobotGeometry(model)
    ep = endpoint_transform(g)
    sys.path.insert(
        0,
        str(
            root
            / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/egocentric_arm_planner/scripts"
        ),
    )
    geo = SignedGeometry(model.parents[3], root)
    if g.sha != brake["urdf_sha256"] or sha(geo.path) != g.sha:
        raise ValueError("Mismatched F3 geometry")
    file = held / "frames" / (tag + ".npz")
    if sha(file) != w["frame_evidence"][0]["sha256"]:
        raise ValueError("Changed physical stop frames")
    with np.load(file) as d0:
        ft, token, lo, hi, me, nh = (
            np.array(d0[k])
            for k in (
                "ros_ns",
                "token_ns",
                "lower_m",
                "upper_m",
                "measured_ee_mps",
                "nominal_ee_mps",
            )
        )
    (path,) = runtime.glob("*live_" + tag + ".zip")
    c0 = read(d / "c0" / (tag + ".json"))
    with ZipFile(path) as z:
        tm, rx, state, bag = velocity_states(z, g.joints)
        prior, possible, hit, until = possible_inputs(z, d, tag)
    native, through, occupied, source = native_knowledge(
        case, prior, c0["unknown_distance"]["source"]["initial_snapshot_ros_ns"]
    )
    if bag != w["bag_sha256"] or sha(path) != w["archive_sha256"]:
        raise ValueError("Different bag or run")
    lookup = dict(
        tag=tag,
        stage="f3",
        artifact_sha256=val["artifact_sha256"],
        source_sha256=sha(src),
        bag_sha256=bag,
        ideal_time_model="analytic joint braking positions and velocities evaluated in original physical seconds",
        raw_map_files=source,
        frame_evidence_sha256=sha(file),
        map_scope="Geometric distances to the original triggered link/center with its decision-time classification. Measured-time certainty of UNKNOWN/occupied at that actual center is counted separately. Whole-grid measured S2 is reported by score_f2_window.",
    )
    results = []
    fixed_res = np.array(
        [brake["links"][link_name]["reserve_m"] for link_name in w["links"]]
    )
    full = np.maximum(
        fixed_res, [art["links"][link_name]["fallback_m"] for link_name in w["links"]]
    )
    for r in w["events"]:
        tok = r["tracker_token_ns"]
        event = r["native_event"]
        rec = dict(
            token_ns=tok,
            decision_ns=r["stop_decision_ros_ns"],
            stop_reason=r["reason"],
            included="physical_samples" in r,
            exclusion=r.get("excluded"),
        )
        results.append(rec)
        if not rec["included"]:
            continue
        status = domain(r["max_abs_joint_speed_rad_s"], r["reaction_s"], brake)
        support = status == "inside"
        if support != so[tok]["in_training_speed_reaction_bounds"]:
            raise ValueError("Different native-envelope domain")
        sel = np.flatnonzero(token == tok)
        if len(sel) != r["physical_samples"]:
            raise ValueError("Duplicate physical segment")
        times = ft[sel]
        pos = np.searchsorted(tm, times)
        if not np.array_equal(tm[pos], times):
            raise ValueError("Missing physical state")
        act_lim = fixed_res if support else full
        residual_upper = hi[sel] - act_lim
        residual_lower = lo[sel] - act_lim
        velerr = abs(me[sel] - nh[sel])
        rec.update(
            domain=status,
            seed_max_abs_dq_rad_s=r["max_abs_joint_speed_rad_s"],
            reaction_s=r["reaction_s"],
            stop_scope=r["scope"],
            physical_frames=len(sel),
            physical_range_ros_ns=[int(times[0]), int(times[-1])],
            material_reserve_confirmed_frames=int(
                (residual_lower > 1e-12).any(axis=1).sum()
            ),
            material_reserve_upper_only_frames=int(
                (
                    (residual_upper > 1e-12).any(axis=1)
                    & ~(residual_lower > 1e-12).any(axis=1)
                ).sum()
            ),
            material_exceed_links=[
                link_name
                for i, link_name in enumerate(w["links"])
                if np.any(residual_upper[:, i] > 1e-12)
            ],
            material_upper_m_by_link=dict(
                zip(w["links"], np.max(hi[sel], axis=0).tolist())
            ),
            original_fit_reserve_exceed_links=[
                link_name
                for i, link_name in enumerate(w["links"])
                if np.any(hi[sel, i] > fixed_res[i] + 1e-12)
            ],
            maximum_material_residual_above_applied_reserve_m=float(
                residual_upper.max()
            ),
            ee_speed_error_mps=float(velerr.max()),
            ee_speed_error_ros_ns=int(times[np.argmax(velerr)]),
            speed_error_over_frozen_frames=int(
                (velerr > brake["max_ee_speed_error_mps"] + 1e-12).sum()
            ),
        )
        if (
            r["reason"] not in ("unknown", "occupied")
            or "center_m" not in event
            or "link" not in event
        ):
            rec["original_contract_scope"] = (
                "nongeometric decision or no native link and cell"
            )
            continue
        link = event["link"]
        center = np.array(event["center_m"], float)
        cid = int(replay.indices(center[None])[0])
        if not np.allclose(replay.COORDS[cid], center, rtol=0, atol=1e-6):
            raise ValueError("Target is not a native lattice center")
        center = replay.COORDS[cid]
        contract = (
            art
            if r["reason"] == "unknown"
            else dict(
                art,
                links={
                    link_name: dict(
                        v,
                        margin_m=np.maximum(
                            v["margin_m"],
                            fixed["links"][link_name]["tracking_inflation_m"],
                        ).tolist(),
                    )
                    for link_name, v in art["links"].items()
                },
            )
        )
        proof = analytic_braking_tube(
            geo,
            g,
            contract,
            np.array(r["native_q"]),
            np.array(r["native_dq"]),
            np.asarray(w["acceleration_rad_s2"]),
            r["reaction_s"],
            center,
            link,
        )
        qp = state[pos, :7]
        v = state[pos, 7:]
        speed = ee_speed(g, qp, v, ep)
        if not np.allclose(speed, me[sel], rtol=1e-12, atol=1e-12):
            raise ValueError("Inconsistent physical speed")
        raw = geo.link_distances(qp, center[None])[:, 0, geo.links.index(link)]
        bins = group_speed(speed)
        margins = np.asarray(contract["links"][link]["margin_m"])[bins]
        effective = raw - margins
        unm, may = causal_states(
            times,
            np.array([cid]),
            np.array([True]),
            np.asarray(prior, bool),
            native,
            through,
            possible,
            until,
        )
        if r["reason"] == "occupied":
            yes = occupied[cid] <= times
            maybe = (hit[cid] <= times) | (times >= until)
        else:
            yes = unm[:, 0]
            maybe = may[:, 0]
        i = int(np.argmin(effective))
        rec.update(
            trigger_link=link,
            trigger_cell_index=[int(i) for i in np.unravel_index(cid, replay.SHAPE)],
            trigger_center_m=center.tolist(),
            original_contract="frozen F2 UNKNOWN per-link speed margin"
            if r["reason"] == "unknown"
            else "max(frozen F2 speed margin, E1 occupied margin)",
            native_primitive_distance_lower_m=event.get("native_distance_lower_m"),
            native_reported_margin_m=event.get("native_margin_m"),
            native_additional_physical_floor_m=event.get("physical_proof_floor_m"),
            physical_original_net_range_m=[
                float(effective.min()),
                float(effective.max()),
            ],
            physical_raw_distance_range_m=[float(raw.min()), float(raw.max())],
            physical_original_margin_range_m=[
                float(margins.min()),
                float(margins.max()),
            ],
            physical_min_ros_ns=int(times[i]),
            physical_min_ee_mps=float(speed[i]),
            physical_as_original_state_crossings=int((effective <= 1e-8).sum()),
            physical_definite_current_state_crossings=int(
                ((effective <= 1e-8) & yes).sum()
            ),
            physical_possible_current_state_crossings=int(
                ((effective <= 1e-8) & maybe).sum()
            ),
            decision_state_still_proven_frames=int(yes.sum()),
            decision_state_still_possible_frames=int(maybe.sum()),
            ideal_original_net_minimum_interval_m=proof[
                "continuous_effective_clearance_interval_m"
            ],
            ideal_original_raw_minimum_interval_m=proof[
                "continuous_raw_distance_interval_m"
            ],
            ideal_subdivisions_per_knot=proof["subdivisions_per_knot"],
            ideal_witness=proof["closest_sample"],
        )
    lookup.update(
        events=results,
        distinct_executions=len({e["token_ns"] for e in results}),
        unique_physical_stopping_header_frames=len(np.unique(ft)),
        physical_stop_samples=len(ft),
    )
    save_json(held / "original_contract" / (tag + ".json"), lookup)
    return lookup


def collect(root):
    d = root / STUDY / "612_round6/f3"
    held = d / "braking_held_out"
    rs = []
    allrows = []
    nt = nf = 0
    window_tags = []
    brake = read(d / "braking_response.json")
    names = list(brake["links"])
    fit = np.array([brake["links"][k]["reserve_m"] for k in names])
    schedule = read(d.parent / "f2/tracking_speed_envelope.json")
    fallback = np.maximum(
        fit, np.array([schedule["links"][k]["fallback_m"] for k in names])
    )
    cross = {
        k: dict(
            trained_reserve_m=float(v),
            applied_confirmed_frames=0,
            applied_upper_frames=0,
            fit_only_confirmed_frames=0,
            fit_only_upper_frames=0,
            max_measured_material_upper_m=None,
            max_over_fitted_reserve_m=None,
        )
        for k, v in zip(names, fit)
    }
    fit_over = Counter()
    for f in sorted((held / "original_contract").glob("*.json")):
        j = read(f)
        window_tags.append(j["tag"])
        with np.load(held / "frames" / (j["tag"] + ".npz")) as ff:
            tokens = ff["token_ns"]
            low = np.array(ff["lower_m"])
            high = np.array(ff["upper_m"])
        for event in j["events"]:
            if not event["included"]:
                continue
            chosen = tokens == event["token_ns"]
            fixed_lower = low[chosen] - fit
            fixed_upper = high[chosen] - fit
            in_domain = event["domain"] == "inside"
            applied = fit if in_domain else fallback
            fit_over[("inside" if in_domain else "outside") + "_confirmed_frames"] += (
                int((fixed_lower > 1e-12).any(axis=1).sum())
            )
            fit_over[("inside" if in_domain else "outside") + "_possible_frames"] += (
                int((fixed_upper > 1e-12).any(axis=1).sum())
            )
            for idx, name in enumerate(names):
                z = cross[name]
                z["fit_only_confirmed_frames"] += int(
                    (fixed_lower[:, idx] > 1e-12).sum()
                )
                z["fit_only_upper_frames"] += int((fixed_upper[:, idx] > 1e-12).sum())
                z["applied_confirmed_frames"] += int(
                    (low[chosen, idx] > applied[idx] + 1e-12).sum()
                )
                z["applied_upper_frames"] += int(
                    (high[chosen, idx] > applied[idx] + 1e-12).sum()
                )
                mx = float(high[chosen, idx].max())
                if (
                    z["max_measured_material_upper_m"] is None
                    or mx > z["max_measured_material_upper_m"]
                ):
                    z["max_measured_material_upper_m"] = mx
                    z["max_over_fitted_reserve_m"] = mx - fit[idx]
                    z["peak_tag"] = j["tag"]
                    z["peak_token_ns"] = event["token_ns"]
                    z["peak_domain"] = event["domain"]

        nt += j["distinct_executions"]
        nf += j["unique_physical_stopping_header_frames"]
        for e in j["events"]:
            allrows.append((j["tag"], e))
    for tag, e in allrows:
        rs.append(
            dict(
                tag=tag,
                token_ns=e["token_ns"],
                decision_ns=e["decision_ns"],
                included=e["included"],
                reason=e["stop_reason"],
                exclusion=e.get("exclusion"),
                domain=e.get("domain"),
                joint_seed_rad_s=e.get("seed_max_abs_dq_rad_s"),
                reaction_s=e.get("reaction_s"),
                frames=e.get("physical_frames"),
                material_exceed_links=e.get("material_exceed_links"),
                max_material_reserve_excess_m=e.get(
                    "maximum_material_residual_above_applied_reserve_m"
                ),
                ee_speed_error_mps=e.get("ee_speed_error_mps"),
                speed_error_over_frozen_frames=e.get("speed_error_over_frozen_frames"),
                trigger_link=e.get("trigger_link"),
                trigger_center_m=e.get("trigger_center_m"),
                ideal_original_net_minimum_interval_m=e.get(
                    "ideal_original_net_minimum_interval_m"
                ),
                physical_original_net_range_m=e.get("physical_original_net_range_m"),
                physical_min_ros_ns=e.get("physical_min_ros_ns"),
                physical_confirmed_crossing_frames=e.get(
                    "physical_definite_current_state_crossings"
                ),
            )
        )
    save_csv(d / "braking_original_contract.csv", rs)
    good = [e for _, e in allrows if e["included"]]
    goodgeo = [e for e in good if "trigger_link" in e]
    brake = read(d / "braking_response.json")

    def span(key):
        xs = [e[key] for e in goodgeo]
        return [min(s[0] for s in xs), max(s[1] for s in xs)] if xs else None

    s = dict(
        windows=sorted(window_tags),
        all_decisions=nt,
        usable_stops=len(good),
        distinct_physical_frame_pairs_window_header=nf,
        over_domain=Counter(e["domain"] for e in good),
        domain_frame_counts=Counter(
            {
                k: sum(e["physical_frames"] for e in good if e["domain"] == k)
                for k in ("inside", "speed_only", "reaction_only", "speed_and_reaction")
            }
        ),
        geometric_original_target_decisions=len(goodgeo),
        material_exceed_links=sorted(
            set(link_name for e in good for link_name in e["material_exceed_links"])
        ),
        material_confirmed_frames=sum(
            e["material_reserve_confirmed_frames"] for e in good
        ),
        bound_only_frames=sum(e["material_reserve_upper_only_frames"] for e in good),
        by_link_material_residual=cross,
        training_reserve_without_fallback=fit_over,
        marginal_exceeding_links_without_fallback=[
            link_name for link_name, q in cross.items() if q["fit_only_upper_frames"]
        ],
        frozen_ee_speed_error_mps=brake["max_ee_speed_error_mps"],
        max_measured_ee_error_mps=max(
            (e["ee_speed_error_mps"] for e in good), default=None
        ),
        in_domain_speed_exceed_frames=sum(
            e["speed_error_over_frozen_frames"] for e in good if e["domain"] == "inside"
        ),
        out_of_domain_speed_exceed_frames=sum(
            e["speed_error_over_frozen_frames"] for e in good if e["domain"] != "inside"
        ),
        range_over_stop_ideal_original_minimum_m=span(
            "ideal_original_net_minimum_interval_m"
        ),
        range_over_stop_physical_minima_m=[
            min(e["physical_original_net_range_m"][0] for e in goodgeo),
            max(e["physical_original_net_range_m"][0] for e in goodgeo),
        ]
        if goodgeo
        else None,
        range_all_physical_original_m=span("physical_original_net_range_m"),
        physical_current_target_definite_crossings=sum(
            e["physical_definite_current_state_crossings"] for e in goodgeo
        ),
        limits="Only triggered STOP decisions are in the domain fractions. Each minimum is to the offending original F2 cell and motion link, not a whole-grid minimum. Full-grid, raw and speed-inflated S2 are scored independently.",
    )
    save_json(d / "braking_original_contract_summary.json", s)
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--tag")
    a = p.parse_args()
    root = a.workspace.resolve()
    if a.tag:
        evaluate(root, a.tag)
    collect(root)
