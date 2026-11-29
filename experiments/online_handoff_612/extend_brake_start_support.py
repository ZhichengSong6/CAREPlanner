"""Freeze targeted motion challenges and independently validate a measured common speed domain."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brake_start_envelope import (
    N,
    measure,
    monotone,
    save_csv,
    serialize,
    validate_domain,
)
from brake_start_trials import (
    ACCEL,
    EDGES,
    MODEL,
    PLATEAU,
    STUDY,
    RobotGeometry,
    joint_limits,
    pose_floor,
    read,
)
from calibrate_tracking_envelope import save_json, sha

TRAIN = "domain_train"
VERIFY = "domain_validation"


def prepare(root, w, out):
    if (out / "domain_protocol.json").is_file():
        return
    original = read(out / "main/design.json")
    model = read(out / "v2_brake_start.json")
    old = read(out / "v2_calibration_recheck.json")["outside_speed_support"]
    targets = {
        l: max(row["speed"] for row in old if row["link"] == l)
        for l in sorted({row["link"] for row in old})
    }
    source = list(original["rows"])
    rng = np.random.default_rng(617 - 3)
    g = RobotGeometry(w / MODEL)
    lim = joint_limits(g)
    original["joints"]

    def projected(row, link):
        return row["peak_rad_s"] * (
            np.abs(row["direction"]) @ model["links"][link]["lever_m"]
        )

    def new_row(base, kind, boost, noise):
        r = copy.deepcopy(base)
        direction = np.asarray(r["direction"]) + rng.normal(0.0, noise, 7)
        direction /= abs(direction).max()
        q = np.asarray(r["q_initial"])
        length = np.min(
            np.where(direction > 0, lim[:, 1] - 0.10 - q, q - (lim[:, 0] + 0.10))
            / np.maximum(abs(direction), 1e-12)
        )
        cap = 0.5 * ACCEL * (-PLATEAU + np.sqrt(PLATEAU**2 + 4 * length / ACCEL))
        peak = min(r["peak_rad_s"] * boost, cap * 0.997)
        r.update(
            original_design_index=base["index"],
            kind=kind,
            direction=direction.tolist(),
            peak_rad_s=float(peak),
            feasible_direction_limit_rad_s=float(cap),
            acceleration=ACCEL,
            plateau_s=PLATEAU,
            planned_trigger_phase_s=float(peak / ACCEL + 0.105)
            if kind != "early_stop"
            else float(rng.uniform(0.003, 0.27)),
        )
        r["adjusted_to_physical_range"] = bool(
            r["requested_peak_rad_s"] > r["peak_rad_s"] + 1e-7
        )
        return r

    train = []
    used = set()
    for link, target in targets.items():
        n = 0
        for r in sorted(source, key=lambda x: -projected(x, link)):
            key = (r["index"], link)
            if key in used or r["requested_tier"] < 4:
                continue
            challenge = new_row(r, "cruise_stop", 1.033, 0.0)
            if (
                projected(challenge, link) < target * 1.005
                or pose_floor(g, challenge) < 0.005
            ):
                continue
            used.add(key)
            n += 1
            challenge["target_link"] = link
            train.append(challenge)
            if n == 3:
                break
        if not n:
            raise ValueError(
                "No true range- and ground-feasible training challenge " + link
            )
    # These are genuinely separate, timestamped physical starts even when two
    # links have the same high-speed direction as their most informative case.
    for i, r in enumerate(list(train)[::3]):
        copied = dict(r, kind="start")
        train.append(copied)
    verify = []
    used_original = {r["original_design_index"] for r in train}
    candidate_set = [r for r in source if r["index"] not in used_original]
    for link, target in targets.items():
        ranked = sorted(
            candidate_set, key=lambda x: abs(projected(x, link) - target * 0.988)
        )
        for i, r in enumerate(ranked[:2]):
            trial = new_row(r, "cruise_stop" if i == 0 else "start", 1.005, 0.007)
            if pose_floor(g, trial) < 0.004:
                trial = new_row(r, "cruise_stop" if i == 0 else "start", 1.0, 0.001)
            if pose_floor(g, trial) < 0.004:
                continue
            trial["target_link"] = link
            verify.append(trial)
    # Include normal fresh directions and early brakes to validate lower
    # ranges as well as the deliberately challenged numerical tail.
    for kind in ("start", "early_stop", "cruise_stop"):
        for b in range(5):
            available = [r for r in candidate_set if r["requested_tier"] == b]
            done = 0
            for r in rng.permutation(available):
                trial = new_row(r, kind, 0.92, 0.045)
                speeds = [projected(trial, link) for link in targets]
                if (
                    any(v > targets[l] * 0.993 for l, v in zip(targets, speeds))
                    or pose_floor(g, trial) < 0.004
                ):
                    continue
                trial["target_link"] = "broad"
                verify.append(trial)
                done += 1
                if done == 2:
                    break
            if done != 2:
                raise RuntimeError("Unavailable independent broad stratum")
    for phase, rows in [(TRAIN, train), (VERIFY, verify)]:
        for i, r in enumerate(rows):
            r.update(index=i, split="external")
        out_design = dict(
            original,
            cohort=phase,
            seed=614,
            rows=rows,
            design_method="Disjoint source directions, fixed before targeted data or old independent outcome. Same controller, source poses, acceleration, physical range and floor.",
        )
        save_json(out / phase / "design.json", out_design)
    compare = []
    for link, peak in targets.items():
        t = model["links"][link]["max_calibrated_speed_mps"]
        compare.append(
            dict(
                link=link,
                original_limit_mps=t,
                original_held_out_maximum_mps=peak,
                relative_percent=100 * (peak / t - 1),
                original_support_bin=int(np.searchsorted(EDGES, t)),
                original_outside_maximum_bin=int(np.searchsorted(EDGES, peak)),
                projected_max_training_mps=max(projected(v, link) for v in train),
            )
        )
    save_csv(out / "domain_design.csv", compare)
    save_json(
        out / "domain_protocol.json",
        dict(
            schema="care_brake_start_domain_v1",
            frozen_before_targeted_training=True,
            targeted_design_sha256=sha(out / TRAIN / "design.json"),
            independent_design_sha256=sha(out / VERIFY / "design.json"),
            targets=compare,
            training_trials=len(train),
            independent_trials=len(verify),
            original_heldout_affected_trials=sorted({r["index"] for r in old}),
            previous_frozen_sha256=sha(out / "v2_brake_start.json"),
        ),
    )


def replace_preempted(out, w, co, index):
    base = out / co
    old = read(base / "design.json")
    if any(r.get("replaces_preempted_index") == index for r in old["rows"]):
        return
    row = next(r for r in old["rows"] if r["index"] == index)
    failures = []
    for receipt in sorted(
        (base / "ineligible").glob(("%04d_" % index) + "*/exclusion.json")
    ):
        attempt = read(receipt.parent / ("%04d.json" % index))
        tok = attempt["execution_stamp_ns"]
        stop = next(r for r in attempt["tracker"] if r[1] == tok and r[2] == "STOPPING")
        if (
            stop[0] >= attempt["trigger_ros_ns"]
            or stop[4] != "primitive_tracking_envelope_hold"
        ):
            raise ValueError("Expected a documented preemptive native primitive hold")
        failures.append(
            dict(
                session=attempt["session"],
                guard_stamp_ns=stop[0],
                trigger_ns=attempt["trigger_ros_ns"],
                source_sha256=sha(receipt),
            )
        )
    if len(failures) < 2:
        raise ValueError("Same-input preemption not established")
    original = base / ("design_before_replacing_%04d.json" % index)
    save_json(original, old)
    import hashlib

    seed = int(
        hashlib.sha256(
            (
                "care-g1-independent-replacement/" + sha(original) + "/" + str(index)
            ).encode()
        ).hexdigest()[:8],
        16,
    )
    rng = np.random.default_rng(seed)
    g = RobotGeometry(w / MODEL)
    lim = joint_limits(g)
    q = np.array(row["q_initial"])
    for i in range(500):
        v = rng.normal(size=7)
        v /= abs(v).max()
        length = np.min(
            np.where(v > 0, lim[:, 1] - 0.10 - q, q - (lim[:, 0] + 0.10))
            / np.maximum(abs(v), 1e-12)
        )
        cap = 0.5 * ACCEL * (-PLATEAU + np.sqrt(PLATEAU**2 + 4 * length / ACCEL))
        if cap * 0.997 < row["peak_rad_s"]:
            continue
        r = dict(
            row,
            index=max(x["index"] for x in old["rows"]) + 1,
            direction=v.tolist(),
            feasible_direction_limit_rad_s=float(cap),
            replaces_preempted_index=index,
            matched_original_peak_rad_s=row["peak_rad_s"],
        )
        if pose_floor(g, r) > 0.004:
            break
    else:
        raise ValueError("No matched-range independent replacement")
    revised = dict(
        old,
        rows=[r if x["index"] == index else x for x in old["rows"]],
        amended_design_reason="Preserve original failed preemptions; independently redraw direction at same historical pose, request tier and exact feasible peak",
    )
    save_json(
        base / "replacement_protocol.json",
        dict(
            original_design_file=original.name,
            original_design_sha256=sha(original),
            seed=seed,
            source_preemptions=failures,
            excluded_original_index=index,
            replacement=r,
            admission_depends_on="preexisting native intervention and physical feasibility only",
        ),
    )
    save_json(base / "design.json", revised)


def records(root, w, out, co):
    files = sorted((out / co / "trials").glob("*.json"))
    if len(files) != len(read(out / co / "design.json")["rows"]):
        raise ValueError("Incomplete physical data " + co)
    with ProcessPoolExecutor(4) as ex:
        return list(
            ex.map(measure, [(root, w, out, co, f) for f in files], chunksize=3)
        )


def all_reference_records(out, co):
    return [read(p) for p in sorted((out / co / "measured").glob("*.json"))]


def fit_extension(root, w, out):
    protocol = read(out / "domain_protocol.json")
    external = read(out / "external_independent_validation.json")
    if (
        sha(out / TRAIN / "design.json") != protocol["targeted_design_sha256"]
        or sha(out / VERIFY / "design.json") != protocol["independent_design_sha256"]
    ):
        raise ValueError("Frozen directional design changed")
    prior = read(out / "v2_brake_start.json")
    if sha(out / "v2_brake_start.json") != protocol["previous_frozen_sha256"]:
        raise ValueError("Original v2 artifact changed")
    train = records(root, w, out, TRAIN)
    main = all_reference_records(out, "main")
    ext = all_reference_records(out, "external")
    if len(main) != 600 or len(ext) != 180:
        raise ValueError("Missing original trials")
    model = copy.deepcopy(prior)
    model["joint_names"]
    model.update(
        version="v3",
        source_v2_sha256=protocol["previous_frozen_sha256"],
        extra_calibration_trials=len(train),
        prior_external_results_refit=bool(external["in_domain_exceeding_trials"]),
        prior_external_trials=180,
        independent_trial_count_planned=protocol["independent_trials"],
    )
    documented = []
    for link, table in model["links"].items():
        roles = table["max_supported_mps_by_role"]
        bound_support = {}
        for metric in ("e", "s", "tau"):
            key = metric + ("_s" if metric == "tau" else "_m")
            previous = np.array([np.nan if x is None else x for x in table[key]])
            learned = np.zeros(N)
            present = np.zeros(N, bool)
            witness = [None] * N
            # Physical challenges are new calibration; an original external
            # bound violation is preserved and may explicitly enter this refit.
            eligible = [(TRAIN, r) for r in train]
            if external["in_domain_exceeding_trials"]:
                eligible.extend(("external", r) for r in ext)
            for co, r in eligible:
                for i, v in enumerate(r["links"][link][metric]):
                    if v["value"] is None:
                        continue
                    present[i] = True
                    if witness[i] is None or v["value"] > learned[i]:
                        learned[i] = v["value"]
                        witness[i] = dict(
                            cohort=co,
                            index=r["index"],
                            ros_ns=v["witness_ros_ns"],
                            maximum=v["value"],
                            role=v["role"],
                            speed_mps=v["witness_speed_mps"],
                        )
            revised = previous.copy()
            for i in range(N):
                if present[i] and (
                    not np.isfinite(previous[i]) or 1.2 * learned[i] > previous[i]
                ):
                    revised[i] = 1.2 * learned[i]
            revised = monotone(revised)
            table[key] = serialize(revised)
            table.setdefault("additional_calibration_witnesses", {})[metric] = witness
            if metric in ("s", "e"):
                for role in roles[metric]:
                    observed = [
                        v["roles"][role]["max_speed_mps"]
                        for rr in train
                        for v in rr["links"][link][metric]
                        if role in v.get("roles", {})
                    ]
                    if observed:
                        roles[metric][role] = max(roles[metric][role], max(observed))
                bound_support[metric] = min(roles[metric].values())
            for i in range(N):
                if present[i]:
                    documented.append(
                        dict(
                            link=link,
                            metric=metric,
                            bin=i,
                            old=previous[i] if np.isfinite(previous[i]) else None,
                            new=revised[i],
                            additional_maximum=learned[i],
                            new_witness=witness[i]["index"],
                            witness_cohort=witness[i]["cohort"],
                        )
                    )
        table["r_m"] = serialize(
            np.array([np.nan if x is None else x for x in table["e_m"]])
            + np.array([np.nan if x is None else x for x in table["s_m"]])
            + 0.005
        )
        table["max_calibrated_speed_mps"] = min(bound_support.values())
        table["tracking_max_supported_mps"] = bound_support["e"]
        table["stopping_max_supported_mps"] = bound_support["s"]
    save_json(out / "v3_brake_start.json", model)
    save_csv(out / "v3_domain_calibration.csv", documented)
    save_json(
        out / "v3_targeted_freeze.json",
        dict(
            artifact_sha256=sha(out / "v3_brake_start.json"),
            source_v2_sha256=protocol["previous_frozen_sha256"],
            previous_external=external["in_domain_exceeding_trials"],
            targeted_trials=len(train),
            reserved_independent=protocol["independent_trials"],
        ),
    )
    validate_domain(
        out / "v3_original_holdout_recheck.json",
        model,
        [r for r in main if r["split"] == "validation"],
    )
    validate_domain(out / "v3_prior_external_recheck.json", model, ext)
    return model


def verify_frozen(root, w, out):
    model = read(out / "v3_brake_start.json")
    receipt = read(out / "v3_targeted_freeze.json")
    if sha(out / "v3_brake_start.json") != receipt["artifact_sha256"]:
        raise ValueError("Changed v3 envelope")
    rec = records(root, w, out, VERIFY)
    return validate_domain(
        out / "domain_validation_independent_validation.json", model, rec
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("design", "fit", "validate", "replace"))
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--cohort", default="external")
    p.add_argument("--index", type=int)
    a = p.parse_args()
    root = a.workspace.resolve()
    w = Path(__file__).resolve().parents[2]
    out = root / STUDY / "612_round7/g1"
    if a.action == "replace":
        if a.index is None:
            p.error("replace requires --index")
        replace_preempted(out, w, a.cohort, a.index)
        raise SystemExit(0)
    {"design": prepare, "fit": fit_extension, "validate": verify_frozen}[a.action](
        root, w, out
    )
