"""Retrospective role-specific support recheck for an unchanged G1 margin table."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brake_start_envelope import geometry, physics_slice, save_csv, speed_bin
from brake_start_source_prefix import prefix_bounds
from brake_start_source_age import MAX_AGE
from brake_start_trials import MODEL, STUDY, read
from calibrate_tracking_envelope import save_json, sha


ROLES = {
    "measured": ("synchronous_physics", "latest_joint_header"),
    "reference": ("issued_reference", "signed_reference"),
}
COHORTS = ("main", "external", "domain_train", "domain_validation")


def caps(spec, group):
    caps_by_metric = {
        k: min(spec["max_supported_mps_by_role"][k][r] for r in ROLES[group])
        for k in ("e", "s")
    }
    return dict(caps_by_metric, r=min(caps_by_metric.values()))


def physical_verdict(spec, metric, group, speed, observed):
    speed = np.asarray(speed)
    observed = np.asarray(observed)
    table = np.array(
        [
            np.nan if x is None else x
            for x in spec[{"e": "e_m", "s": "s_m", "tau": "tau_s"}[metric]]
        ]
    )
    limit = table[speed_bin(speed)]
    domain = caps(spec, group)
    tol = 1e-10
    common = (speed <= spec["max_calibrated_speed_mps"] + tol) & np.isfinite(limit)
    role = (speed <= domain["r"] + tol) & np.isfinite(limit)
    metric_role = (
        speed <= domain["s" if metric == "tau" else metric] + tol
    ) & np.isfinite(limit)
    outside = ~role
    ex = observed > limit + tol
    return Counter(
        observations=len(speed),
        common_outside=int((~common).sum()),
        role_r_outside=int(outside.sum()),
        role_metric_outside=int((~metric_role).sum()),
        role_r_numeric_excess=int(np.sum(ex & role)),
        common_numeric_excess=int(np.sum(ex & common)),
        any_numeric_excess=int(np.sum(ex)),
        newly_supported=int(np.sum((~common) & role)),
    )


def one(args):
    out, co, filename = args
    record = read(filename)
    model = read(out / "v3_age50_brake_start.json")
    filename_npz = out / co / "cycles" / filename.with_suffix(".npz").name
    if sha(filename_npz) != record["cycle_evidence_sha256"]:
        raise ValueError("Changed native cycle evidence")
    delayed = out / co / "source_age" / filename.name
    source = read(delayed) if delayed.exists() else None
    if record["kind"] != "start" and source is None:
        raise ValueError("Missing 0–50 ms source evidence")
    if source:
        trigger = source["trigger_ns"]
        session = out / co / "sessions" / record["session"]
        motion = physics_slice(session / "physics.bin", trigger - MAX_AGE, trigger)
        g, points = geometry(Path(__file__).resolve().parents[2] / MODEL)
        prefix_pose = g.poses(
            list(model["links"]),
            np.stack((motion["q"], motion["post_q"]), axis=1).reshape(-1, 7),
        )
    rows = []
    with np.load(filename_npz) as cycle:
        names = cycle["links"].tolist()
        e = cycle["e_upper_m"]
        speeds = {r: cycle["speed_" + r] for g in ROLES.values() for r in g}
        for li, link in enumerate(names):
            spec = model["links"][link]
            if source:
                arc, _ = prefix_bounds(prefix_pose[link], points[link], [])
            for group, roles in ROLES.items():
                for role in roles:

                    def add(metric, v, observations, test):
                        rows.append(
                            dict(
                                index=record["index"],
                                cohort=co,
                                kind=record["kind"],
                                split=record["split"],
                                link=link,
                                group=group,
                                role=role,
                                test=test,
                                metric=metric,
                                **physical_verdict(
                                    spec, metric, group, v, observations
                                ),
                            )
                        )

                    add("e", speeds[role][:, li], e[:, li], "actual_100hz_control")
                    if source is None:
                        continue
                    for metric in ("s", "tau"):
                        found = [
                            b["roles"][role]
                            for b in record["links"][link][metric]
                            if role in b.get("roles", {})
                        ]
                        if len(found) != 1:
                            raise ValueError(
                                "Missing or duplicated original stop observation"
                            )
                        x = found[0]
                        add(
                            metric,
                            [x["witness_speed_mps"]],
                            [x["value"]],
                            "original_brake",
                        )
                    # One source sweep per physical/reference class. Its physical
                    # ODE phases are shared by the two timing roles, not doubled.
                    if role == roles[0]:
                        d = source["links"][link]
                        field = (
                            "measured_seed_speed_mps"
                            if group == "measured"
                            else "signed_seed_speed_mps"
                        )
                        add(
                            "s",
                            d[field],
                            d["s_50ms_upper_m"],
                            "source_to_settle_0_50ms",
                        )
                        add("s", d[field], arc, "pretrigger_material_arc_0_50ms")
    return rows


def run(out):
    model = read(out / "v3_age50_brake_start.json")
    freeze = read(out / "v3_age50_freeze.json")
    if sha(out / "v3_age50_brake_start.json") != freeze["sha256"]:
        raise ValueError("Model fingerprint changed")
    bins = [
        dict(
            link=l,
            group=g,
            original_common_speed_mps=s["max_calibrated_speed_mps"],
            **{"role_" + k + "_maximum_mps": v for k, v in caps(s, g).items()},
        )
        for l, s in model["links"].items()
        for g in ROLES
    ]
    save_csv(out / "role_support_caps.csv", bins)
    jobs = [
        (out, co, f)
        for co in COHORTS
        for f in sorted((out / co / "measured").glob("*.json"))
    ]
    subgroup = defaultdict(Counter)
    trials = defaultdict(lambda: defaultdict(set))
    events = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for batch in ex.map(one, jobs, chunksize=3):
            for r in batch:
                numbers = {
                    k: v
                    for k, v in r.items()
                    if k
                    not in (
                        "cohort",
                        "index",
                        "kind",
                        "split",
                        "link",
                        "group",
                        "role",
                        "test",
                        "metric",
                    )
                }
                key = tuple(
                    r[k]
                    for k in (
                        "cohort",
                        "split",
                        "group",
                        "role",
                        "test",
                        "metric",
                        "link",
                    )
                )
                subgroup[key].update(numbers)
                for k, v in numbers.items():
                    if v:
                        trials[r["cohort"]][k].add(r["index"])
                if r["cohort"] == "domain_validation" and (
                    r["common_outside"] or r["role_r_numeric_excess"]
                ):
                    events.append(r)
    if events:
        save_csv(out / "role_support_validation_case_rows.csv", events)
    field = ("cohort", "split", "group", "role", "test", "metric", "link")
    save_csv(
        out / "role_support_all_cohorts.csv",
        [dict(zip(field, k), **c) for k, c in sorted(subgroup.items())],
    )
    result = dict(
        schema="care_brake_start_role_diagnostic_v1",
        model_sha256=freeze["sha256"],
        after_unblinding=True,
        new_independent_trial_count=0,
        numeric_r_modified=False,
        role_criterion="Support for each physical/reference class uses the lower of its two existing timing-role maxima for e and s; the diagnostic r uses the lower of its own e and s limits. The retained common-domain K1 is unchanged.",
        source_sweep="Elapsed source to stop uses every 1ms physical source and exact latest header, with material upper. The sum of 1ms pre/post material displacement bounds also checks each preceding-source -> trigger excursion for these role domains.",
        cohorts={
            co: {
                k: dict(count=len(counts[k]), trial_ids=sorted(counts[k]))
                for k in (
                    "observations",
                    "common_outside",
                    "role_r_outside",
                    "role_metric_outside",
                    "role_r_numeric_excess",
                    "common_numeric_excess",
                    "any_numeric_excess",
                    "newly_supported",
                )
            }
            for co, counts in trials.items()
        },
        tables=[
            "role_support_caps.csv",
            "role_support_all_cohorts.csv",
            "role_support_validation_case_rows.csv",
        ],
    )
    save_json(out / "role_support_diagnostic.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    run(a.workspace.resolve() / STUDY / "612_round7/g1")
