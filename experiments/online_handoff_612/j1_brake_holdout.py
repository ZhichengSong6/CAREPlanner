"""Prospectively register independent physical stops and check the frozen I1 customer model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from audit_g2_material import audit
from brake_start_envelope import physics_slice
from brake_start_trials import (
    ACCEL,
    EDGES,
    MODEL,
    STUDY,
    RobotGeometry,
    joint_limits,
    pose_floor,
    profile,
)
from calibrate_tracking_envelope import save_json, sha
from diagnose_i1_braking import physically_settled, limits_from_session
from refit_g2_measured_braking import adjust
from round9_physical_sources import Trial, W, geometry
from run_round8_regression import immutable, load

MODES = ("start_stop", "cruise_stop")
SEEDS = {"independent_v1": 6204101, "independent_after_repair": 6204127}
REPEATS = 15
FLOOR = 0.005


def artifact(root):
    return root / STUDY / "612_round10/j1"


def motion_key(row):
    k = [
        "q_initial",
        "direction",
        "acceleration",
        "peak_rad_s",
        "plateau_s",
        "planned_trigger_phase_s",
    ]
    return hashlib.sha256(
        json.dumps(
            [row.get(v) for v in k], separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def protected_cells(changes):
    cells = sorted({(c["link"], int(c["bin"])) for c in changes})
    if not cells:
        raise ValueError("No registered speed strata")
    return cells


def enrolled_source(root, name):
    study = root / STUDY
    j = artifact(root)
    r9 = study / "612_round9/i1"
    original = load(r9 / "gate.json")
    if (
        original["qualified"] is not True
        or sha(r9 / "g2_measured_brake_envelope.json") != original["sha256"]
    ):
        raise ValueError(
            "The original I1 acceptance receipt and control table must agree"
        )
    changes = load(r9 / "bin_changes.json")["changes"]
    model = r9 / "g2_measured_brake_envelope.json"
    if len(protected_cells(changes)) != 7:
        raise ValueError(
            "The I1 selection must identify its seven raised link-speed bins"
        )
    if name == "independent_after_repair":
        failed = load(j / "independent_v1/assessment.json")
        repair = load(j / "repair/receipt.json")
        if not failed["confirmed_trials"] or repair["source_assessment_sha256"] != sha(
            j / "independent_v1/assessment.json"
        ):
            raise ValueError(
                "A recorded physical counterexample is required before validating a repaired model"
            )
        model = j / "repair/g2_measured_brake_envelope.json"
        if sha(model) != repair["model_sha256"]:
            raise ValueError("The repaired table changed")
        changes = changes + repair["changes"]
    return model, protected_cells(changes)


def make_row(rng, template, table, geom, limits, cell, mode, index, rep, cohort):
    link, b = cell
    links = template["links"]
    levers = np.asarray([table["links"][l]["lever_m"] for l in links])
    caps = np.asarray([table["links"][l]["max_calibrated_speed_mps"] for l in links])
    lower = EDGES[b - 1]
    upper = min(EDGES[b], table["links"][link]["max_calibrated_speed_mps"])
    # Each third of the actual physical speed interval has five independently drawn experiments.
    bands = ((0.20, 0.39), (0.43, 0.62), (0.68, 0.84))
    left, right = bands[rep % len(bands)]
    brake_speed = lower + rng.uniform(left, right) * (upper - lower)
    for _ in range(1000):
        pose = int(rng.integers(0, len(template["poses"])))
        source = np.asarray(template["poses"][pose]["q"])
        q = source + rng.uniform(-0.012, 0.012, 7)
        direction = rng.normal(0, 1, 7)
        direction /= np.max(abs(direction))
        coeff = levers @ abs(direction)
        factor = coeff[links.index(link)]
        if factor <= 1e-9:
            continue
        frac = rng.uniform(0.60, 0.82) if mode == "start_stop" else 1.0
        peak = brake_speed / (factor * frac)
        ramp = peak / ACCEL
        plateau = float(rng.uniform(0.32, 0.47))
        phase = (
            frac * ramp
            if mode == "start_stop"
            else ramp + rng.uniform(0.16, plateau - 0.05)
        )
        if phase < 0.085 or peak > 1.8 or np.any(coeff * peak > 0.96 * caps):
            continue
        row = dict(
            index=index,
            kind=mode,
            split=cohort,
            replicate=rep + 1,
            pose=pose,
            q_initial=q.tolist(),
            source_pose_rad=source.tolist(),
            direction=direction.tolist(),
            peak_rad_s=float(peak),
            acceleration=ACCEL,
            plateau_s=plateau,
            requested_peak_rad_s=float(peak),
            requested_tier=b,
            target_link=link,
            target_link_bin=b,
            target_at_intervention_mps=float(brake_speed),
            signed_intervention_fraction_of_peak=float(frac),
            planned_trigger_phase_s=float(phase),
            planned_stop_phase_s=float(2 * ramp + plateau),
            endpoint_hold_s=0.8,
            post_stop_hold_s=0.22,
        )
        end = profile(row, q)[-1][1]
        if np.any(np.minimum(q, end) < limits[:, 0] + 0.06) or np.any(
            np.maximum(q, end) > limits[:, 1] - 0.06
        ):
            continue
        if pose_floor(geom, row) > 0.004:
            row["motion_sha256"] = motion_key(row)
            return row
    raise ValueError(f"No feasible fresh physical stimulus for {link}, bin {b}, {mode}")


def history(root):
    study = root / STUDY
    designs = [
        *sorted((study / "612_round7/g1").glob("*/design.json")),
        *sorted((study / "612_round8/h2").glob("*/design.json")),
        *sorted((study / "612_round9/i5").glob("*/design.json")),
    ]
    keys = set()
    sources = {}
    for p in designs:
        value = load(p)
        keys.update(motion_key(r) for r in value["rows"])
        sources[str(p)] = sha(p)
    modeled = load(study / "612_round9/i5/split.json")
    archived = {
        r["sha"] for side in ("training", "independent_h2") for r in modeled[side]
    }
    review = load(study / "612_round9/i1/gate.json")
    for rec in review["per_trial"]:
        archived.add(
            load(study / "612_round9/i1" / rec["source"])["raw_control_sha256"]
        )
    return keys, sources, archived


def register(root, name):
    base = artifact(root)
    out = base / name
    path = out / "design.json"
    original = root / STUDY / "612_round7/g1/main/design.json"
    template = load(original)
    model, cells = enrolled_source(root, name)
    table = load(model)
    if (
        table["hard_floor_m"] != FLOOR
        or list(table["speed_upper_mps"]) != EDGES.tolist()
    ):
        raise ValueError("Changed I1 speed bins or hard floor")
    old_motions, old_designs, prior_raw = history(root)
    if name == "independent_after_repair":
        first = base / "independent_v1"
        old_motions.update(
            r["motion_sha256"] for r in load(first / "design.json")["rows"]
        )
        prior_raw.update(
            r["raw_control_sha256"] for r in load(first / "assessment.json")["trials"]
        )
    cohort_plan = dict(
        seed_schedule=SEEDS,
        base_repeats_per_stratum=REPEATS,
        minimum_fresh_trials=200,
        selected_I1_cells=protected_cells(
            load(root / STUDY / "612_round9/i1/bin_changes.json")["changes"]
        ),
        arms=list(MODES),
        repair_rule="Only confirmed excesses may raise the model. The next seed uses a new design and physical source identities; any newly changed bin is added to its balanced strata.",
    )
    # Serialize tuples as JSON lists so resuming cannot change the registered plan.
    immutable(base / "validation_protocol.json", json.loads(json.dumps(cohort_plan)))
    if path.exists():
        d = load(path)
        if (
            d["seed"] != SEEDS[name]
            or d["model_sha256"] != sha(model)
            or sha(path) != (out / "design.sha256").read_text().strip()
            or len(d["rows"]) != len(cells) * len(MODES) * REPEATS
        ):
            raise ValueError("Previously frozen design or table changed")
        return d
    if any((out / "trials").glob("*.json")):
        raise ValueError("Cannot enrol after recording has begun")
    geom = RobotGeometry(W / MODEL)
    limits = joint_limits(geom)
    rng = np.random.default_rng(SEEDS[name])
    rows = []
    for rep in range(REPEATS):
        block = []
        for cell in cells:
            for mode in MODES:
                block.append(
                    make_row(
                        rng,
                        template,
                        table,
                        geom,
                        limits,
                        cell,
                        mode,
                        len(rows) + len(block),
                        rep,
                        name,
                    )
                )
        rng.shuffle(block)
        rows.extend(block)
    fingerprint = {r["motion_sha256"] for r in rows}
    if len(fingerprint) != len(rows) or fingerprint & old_motions:
        raise ValueError("Reused earlier physical stimulus")
    data = dict(
        template,
        schema="care_j1_prospective_braking_v1",
        cohort=name,
        seed=SEEDS[name],
        model_file=str(model),
        model_sha256=sha(model),
        first_round_protocol_sha256=sha(base / "validation_protocol.json"),
        tested_cells=cells,
        per_cell_per_mode=REPEATS,
        minimum_valid=200,
        original_pose_design_sha256=sha(original),
        prior_design_sha256=old_designs,
        excluded_previous_control_sha256=sorted(prior_raw),
        rows=rows,
    )
    save_json(path, data)
    (out / "design.sha256").write_text(sha(path) + "\n")
    return data


def check_collect(out, cohort):
    physical = out / cohort
    design = physical / "design.json"
    d = load(design)
    model = Path(d["model_file"])
    if (
        d["schema"] != "care_j1_prospective_braking_v1"
        or d["cohort"] != cohort
        or SEEDS[cohort] != d["seed"]
        or d["model_sha256"] != sha(model)
        or sha(design) != (physical / "design.sha256").read_text().strip()
        or d["first_round_protocol_sha256"] != sha(out / "validation_protocol.json")
    ):
        raise ValueError(
            "Independent enrolment or source model changed before physical collection"
        )
    receipt = physical / "pre_exposure.json"
    ids = dict(
        cohort=cohort,
        design_sha256=sha(design),
        table_sha256=sha(model),
        seed=d["seed"],
        planned=len(d["rows"]),
    )
    if receipt.exists():
        if load(receipt)["inputs"] != ids:
            raise ValueError("Changed inputs on resume")
    else:
        if any((physical / "trials").glob("*.json")) or any(
            (physical / "sessions").glob("*/provenance.json")
        ):
            raise ValueError(
                "No pre-exposure receipt exists for an already started cohort"
            )
        save_json(
            receipt, dict(inputs=ids, utc_ns=time.time_ns(), prior_physical_sources=0)
        )


def local_witness(t, item, tail=None):
    gr, solids = geometry(W / MODEL)
    link = item["link"]
    phys = t.phy if tail is None else np.concatenate((t.phy, tail))
    i = int(t.ns.searchsorted(item["source_ns"]))
    j = int(phys["ns"].searchsorted(item["target_ns"]))
    source = {
        "signed": t.sq,
        "issued": t.prior[:, 1:8],
        "issued_brake": t.issued[:, 1:8],
        "measured_header": t.phy["q"],
    }
    a, b = gr.poses(
        [link],
        np.vstack(
            (
                source[item["anchor"]][i],
                phys["post_q" if item["target_side"] == "post" else "q"][j],
            )
        ),
    )[link]
    best = None
    for n, (p, _) in enumerate(solids[link]):
        origin = p @ a[:3, :3].T + a[:3, 3]
        dest = p @ b[:3, :3].T + b[:3, 3]
        dist = np.linalg.norm(dest - origin, axis=1)
        ix = int(np.argmax(dist))
        if best is None or float(dist[ix]) > best["distance_m"]:
            best = dict(
                primitive_index=n,
                material_point_local_m=p[ix].tolist(),
                source_world_m=origin[ix].tolist(),
                target_world_m=dest[ix].tolist(),
                distance_m=float(dist[ix]),
            )
    if not np.isclose(best["distance_m"], item["surface_lower_m"], rtol=0, atol=1e-10):
        raise ValueError("Unreproducible material witness")
    return best


def stop_evidence(tr):
    applied = tr.times["first_confirmed_actuator_braking_command_by_ns"]
    end = int(tr.controls["joint"][-1, 0])
    physics = physics_slice(tr.session / "physics.bin", applied, end)
    speed = np.maximum(abs(physics["v"]), abs(physics["post_v"]))
    ix, dwell = physically_settled(physics["ns"], speed.max(axis=1))
    rest_ns = int(physics["ns"][ix]) if ix is not None and dwell else None
    through = max(tr.native["settled_ns"], rest_ns or end)
    tail = physics[
        (physics["ns"] > tr.native["settled_ns"]) & (physics["ns"] <= through)
    ]
    limiter, watchdog, lim_sha, controller_sha = limits_from_session(tr.session)
    rates = []
    for j in range(7):
        k, stable = physically_settled(physics["ns"], speed[:, j])
        dt = (int(physics["ns"][k]) - applied) * 1.0e-9 if stable else None
        avg = (
            max(0.0, float((abs(physics["v"][0, j]) - abs(physics["v"][k, j])) / dt))
            if dt and dt > 0
            else None
        )
        rates.append(
            dict(
                joint_index=j,
                real_applied_abs_rad_s=float(abs(physics["v"][0, j])),
                sustained_rest=stable,
                stable_s=dt,
                mean_decel_rad_s2=avg,
                limiter_rad_s2=float(limiter[j]),
                watchdog_rad_s2=float(watchdog[j]),
            )
        )
    info = dict(
        actual_actuator_first_braking_by_ns=applied,
        measured_rest_ns=rest_ns,
        rest_observation_end_ns=end,
        rest_dwell_s=0.05,
        material_examined_through_ns=int(through),
        source_ode_sha256=hashlib.sha256(
            tr.phy.tobytes() + physics.tobytes()
        ).hexdigest(),
        physical_rest_confirmed=dwell,
        any_post_stop_contact=bool(np.any(physics["contacts"])),
        limiter_log_sha256=lim_sha,
        controller_config_sha256=controller_sha,
        joint_deceleration=rates,
    )
    return tail, info


def unique_sources(reports, forbidden):
    hashes = {r["raw_control_sha256"] for r in reports}
    owners = {(r["session"], r["actual_owner_ns"]) for r in reports}
    if (
        len(hashes) != len(reports)
        or hashes & set(forbidden)
        or len(owners) != len(reports)
    ):
        raise ValueError("Physical identity reused in a purported holdout")


def audit_trial(job):
    folder, row, model = job
    src = folder / "trials" / f"{row['index']:04d}.json"
    tr = Trial(folder, src)
    metadata = load(tr.session / "provenance.json")
    for k, v in model["calibration_control_identity"].items():
        if metadata.get(k) != v:
            raise ValueError("Physical controller or geometry changed: " + k)
    tail, physical = stop_evidence(tr)
    d = audit((folder, src, model), trial=tr, physical_tail=tail)
    link = row["target_link"]
    cell = row["target_link_bin"]
    actual = profile(row, np.asarray(tr.record["reference_knots"][0]["q"]))
    knots = tr.record["reference_knots"]
    if "endpoint_hold_s" in row:
        tm, qs, vs = actual[-1]
        actual.append((tm + row["endpoint_hold_s"], qs, vs))
    if len(actual) != len(knots):
        raise ValueError("Physical reference knot count changed")
    if any(
        not np.allclose(a, v, rtol=0, atol=1.01e-9)
        for (tm, qs, vs), b in zip(actual, knots)
        for a, v in ((tm, b["t_s"]), (qs, b["q"]), (vs, b["v"]))
    ):
        raise ValueError("The physical trial did not use its registered stimulus")
    begin = d["begin_ns"]
    trigger = d["actual_stop_ns"]
    cur = int(np.searchsorted(tr.ns, trigger))
    prior = physics_slice(tr.session / "physics.bin", begin - 50_000_000, begin)
    if not len(prior) or cur >= len(tr.ns):
        raise ValueError("Missing real pre-motion or stop physics")
    initial_rest = bool(np.max(abs(prior["v"])) <= 0.001)
    l = model["links"][link]["lever_m"]
    speed = np.abs(tr.phy["v"]) @ l
    trigger_v = float(speed[cur])
    vbin = int(np.searchsorted(EDGES, trigger_v))
    ramp = row["peak_rad_s"] / row["acceleration"]
    dt = (trigger - begin) * 1e-9
    mode_ok = (
        initial_rest
        and not tr.native["preempted_before_injection"]
        and (
            0 < dt < ramp
            if row["kind"] == "start_stop"
            else ramp <= dt <= ramp + row["plateau_s"]
        )
        and trigger_v > 0.001
    )
    # Native STOPPING can still emit a nonzero command. Count that actual role separately.
    samples = sum(
        x["sources"]
        for x in d["cells"]
        if x["link"] == link
        and x["bin"] == cell
        and x["source"] == "issued_brake/measured"
    )
    if d["overruns"]:
        worst = max(d["overruns"], key=lambda x: x["lower_excess_m"])
        d["worst_material_witness"] = dict(**worst, **local_witness(tr, worst, tail))
    d.update(
        registered_motion_sha256=row["motion_sha256"],
        target_link=link,
        target_bin=cell,
        physical_initial_rest=initial_rest,
        realized_mode=mode_ok,
        trigger_target_speed_mps=trigger_v,
        physical_trigger_bin=vbin,
        actual_phase_s=dt,
        scheduled_phase_s=row["planned_trigger_phase_s"],
        measured_initial_pose_error_rad=float(
            np.max(abs(np.array(knots[0]["q"]) - row["q_initial"]))
        ),
        post_brake_same_bin_material_queries=samples,
        stop_command_chain=tr.times,
        native_preempted=bool(tr.native["preempted_before_injection"]),
        **physical,
    )
    return d


def assessment(root, name, workers=4):
    folder = artifact(root) / name
    d = register(root, name)
    model = load(Path(d["model_file"]))
    files = list((folder / "trials").glob("*.json"))
    ids = {r["index"]: r for r in d["rows"]}
    realized = {int(f.stem) for f in files}
    if realized - set(ids):
        raise ValueError("Unregistered physical experiments entered this assessment")
    if not files:
        return dict(
            qualified=None,
            completed=0,
            planned=len(ids),
            status="awaiting_physical_source",
        )
    pre = load(folder / "pre_exposure.json")
    if pre["inputs"]["table_sha256"] != d["model_sha256"] or pre["inputs"][
        "design_sha256"
    ] != sha(folder / "design.json"):
        raise ValueError("Trial measurements lack a matching prior enrollment")
    reports = []
    jobs = []
    method = sha(Path(__file__)) + sha(
        W / "experiments/online_handoff_612/audit_g2_material.py"
    )
    for idx in sorted(realized):
        dest = folder / "material_trials" / f"{idx:04d}.json"
        source = folder / "trials" / f"{idx:04d}.json"
        if dest.is_file():
            old = load(dest)
            if (
                old.get("table_sha256") == d["model_sha256"]
                and old.get("method_sha") == method
                and old["conditional_source_trial_sha256"] == sha(source)
            ):
                reports.append(old)
                continue
        jobs.append((folder, ids[idx], model))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for row in executor.map(audit_trial, jobs):
            row.update(table_sha256=d["model_sha256"], method_sha=method)
            reports.append(row)
            save_json(folder / "material_trials" / f"{row['index']:04d}.json", row)
    unique_sources(reports, d["excluded_previous_control_sha256"])
    coverage = {}
    brief = []
    for link, b in d["tested_cells"]:
        for mode in MODES:
            sel = [
                r
                for r in reports
                if (r["target_link"], r["target_bin"], r["kind"]) == (link, b, mode)
            ]
            key = f"{link}:{b}:{mode}"
            coverage[key] = dict(
                complete=len(sel),
                realized=sum(r["realized_mode"] for r in sel),
                in_target_bin_at_trigger=sum(
                    r["realized_mode"] and r["physical_trigger_bin"] == b for r in sel
                ),
                saw_target_bin_during_braking=sum(
                    r["realized_mode"] and r["post_brake_same_bin_material_queries"] > 0
                    for r in sel
                ),
            )
    for r in sorted(reports, key=lambda x: x["index"]):
        brief.append(
            dict(
                index=r["index"],
                kind=r["kind"],
                target_link=r["target_link"],
                target_bin=r["target_bin"],
                real_trigger_bin=r["physical_trigger_bin"],
                real_trigger_mps=r["trigger_target_speed_mps"],
                realized_mode=r["realized_mode"],
                session=r["session"],
                execution_owner=r["actual_owner_ns"],
                raw_control_sha256=r["raw_control_sha256"],
                confirmed=len(r["overruns"]),
                uncertain=len(r["uncertain"]),
                outside_domain_roles=len(r["domain"]),
                physical_rest_confirmed=r["physical_rest_confirmed"],
                any_post_stop_contact=r["any_post_stop_contact"],
                max_upper_excess_m=max(c["upper_excess_m"] for c in r["cells"]),
            )
        )
    all_done = len(reports) == len(ids)
    bad = sum(bool(r["confirmed"]) for r in brief)
    amb = sum(bool(r["uncertain"]) for r in brief)
    domain = sum(bool(r["outside_domain_roles"]) for r in brief)
    observed = all(
        c["in_target_bin_at_trigger"] > 0 and c["saw_target_bin_during_braking"] > 0
        for c in coverage.values()
    )
    calibrated = sum(r["realized_mode"] and not r["domain"] for r in reports)
    all_rest = all(r["physical_rest_confirmed"] for r in brief)
    contact = any(r["any_post_stop_contact"] for r in brief)
    ok = (
        calibrated >= 200
        and observed
        and all_rest
        and not contact
        and bad == amb == domain == 0
    )
    result = dict(
        status="complete" if all_done else "partial",
        qualified=bool(ok) if all_done else None,
        table_sha256=d["model_sha256"],
        approved_model_path=d["model_file"] if all_done and ok else None,
        holdout_used_for_fit=False,
        completed=len(reports),
        planned=len(ids),
        verified_physical_stimuli=calibrated,
        confirmed_trials=bad,
        uncertain_trials=amb,
        outside_domain_trials=domain,
        all_cells_observed=observed,
        all_physical_stops_observed=all_rest,
        any_post_stop_contact=contact,
        material_queries=sum(c["sources"] for r in reports for c in r["cells"]),
        coverage=coverage,
        trials=brief,
    )
    with (folder / "by_trial.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(brief[0]))
        writer.writeheader()
        writer.writerows(brief)
    save_json(folder / "assessment.json", result)
    if all_done and ok:
        immutable(
            artifact(root) / "v1_gate.json",
            dict(
                qualified=True,
                cohort=name,
                approved_model_path=d["model_file"],
                sha256=d["model_sha256"],
                assessment_sha256=sha(folder / "assessment.json"),
                verified_independent=calibrated,
            ),
        )
    return result


def repair(root):
    folder = artifact(root)
    first = folder / "independent_v1"
    result = load(first / "assessment.json")
    if (
        result["status"] != "complete"
        or result["confirmed_trials"] == 0
        or result["qualified"] is not False
    ):
        raise ValueError(
            "Only completed independent physical counterexamples can trigger a table change"
        )
    d = load(first / "design.json")
    original = load(Path(d["model_file"]))
    model = deepcopy(original)
    reports = [load(f) for f in sorted((first / "material_trials").glob("*.json"))]
    changes = adjust(model, reports)
    if not changes:
        raise ValueError("No supported physical cell requires a correction")
    if any(
        x["max_calibrated_speed_mps"] != model["links"][k]["max_calibrated_speed_mps"]
        for k, x in original["links"].items()
    ):
        raise ValueError("Calibration domains may not be expanded in the repair")
    model["j1_physical_refit"] = dict(
        source_table_sha256=d["model_sha256"],
        source_assessment_sha256=sha(first / "assessment.json"),
        training_cohort="independent_v1",
        confirmed_trials=result["confirmed_trials"],
        selection_scope="physical cells and monotonic closure",
    )
    dest = folder / "repair/g2_measured_brake_envelope.json"
    immutable(dest, model)
    immutable(
        folder / "repair/receipt.json",
        dict(
            source_assessment_sha256=sha(first / "assessment.json"),
            model_sha256=sha(dest),
            changes=changes,
            eligible_validation_cohort="independent_after_repair",
        ),
    )
    register(root, "independent_after_repair")
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "score", "repair"))
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--cohort", choices=tuple(SEEDS), default="independent_v1")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    root = a.workspace.resolve()
    if a.action == "register":
        d = register(root, a.cohort)
        print(len(d["rows"]), d["model_sha256"])
    elif a.action == "score":
        print(
            {
                k: v
                for k, v in assessment(root, a.cohort, a.workers).items()
                if k not in ("trials", "coverage")
            }
        )
    else:
        print(repair(root))
