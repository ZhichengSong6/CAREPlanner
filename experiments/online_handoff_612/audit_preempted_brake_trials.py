"""Measure physical tracking in every initial-plan trial preempted before the requested brake."""

import argparse
from pathlib import Path

import numpy as np

from brake_start_envelope import geometry, physics_slice, save_csv, speed_bin
from brake_start_trials import MODEL, STUDY, read
from calibrate_tracking_envelope import displacements, save_json, sha


def audit(w, out):
    model = read(out / "v2_brake_start.json")
    rows = []
    attempts = []
    for cohort in ("main", "external", "domain_train", "domain_validation"):
        co = out / cohort
        for evidence in sorted((co / "ineligible").glob("*/exclusion.json")):
            ex = read(evidence)
            trial = evidence.parent / ("%04d.json" % ex["index"])
            r = read(trial)
            stamp = r["execution_stamp_ns"]
            matches = [u for u in r["tracker"] if u[1] == stamp and u[2] == "STOPPING"]
            if not matches:
                continue
            gs = matches[0]
            begin = r["begin_ros_ns"]
            stop = gs[0]
            token = r["execution_stamp_ns"]
            record = read(evidence.parent / "exclusion.json")
            if sha(trial) != record["source_trial_sha256"]:
                raise ValueError("Changed retained preempted trial")
            pg = physics_slice(
                co / "sessions" / r["session"] / "physics.bin", begin, stop
            )
            with np.load(trial.with_suffix(".npz")) as raw:
                ref = raw["ref"]
                joint = raw["joint"]
            frames = ref[(ref[:, 0] >= begin) & (ref[:, 0] <= stop)]
            t = frames[:, 0].astype(np.int64)
            ids = pg["ns"].searchsorted(t)
            ji = np.searchsorted(joint[:, 0], t, "right") - 1
            g, points = geometry(w / MODEL)
            links = list(model["links"])
            poses = g.poses(links, np.vstack((frames[:, 1:8], pg["q"][ids])))
            knots = r["reference_knots"]
            vt = np.asarray([v["v"] for v in knots])
            times = [v["t_s"] for v in knots]
            vs = np.column_stack(
                [np.interp((t - begin) * 1e-9, times, vt[:, j]) for j in range(7)]
            )
            for link in links:
                lever = np.asarray(model["links"][link]["lever_m"])
                p = poses[link]
                _, e = displacements(p[: len(t)], p[len(t) :], points[link])
                for role, dq in (
                    ("synchronous_physics", pg["v"][ids]),
                    ("latest_joint_header", joint[ji, 8:15]),
                    ("issued_reference", frames[:, 8:15]),
                    ("signed_reference", vs),
                ):
                    v = np.abs(dq) @ lever
                    bins = speed_bin(v)
                    m = model["links"][link]
                    b = np.asarray(
                        [float("nan") if x is None else x for x in m["e_m"]]
                    )[bins]
                    ok = np.isfinite(b) & (v <= m["max_calibrated_speed_mps"] + 1e-10)
                    rows.append(
                        dict(
                            cohort=cohort,
                            index=r["index"],
                            session=r["session"],
                            role=role,
                            link=link,
                            controls=len(t),
                            max_actual_e_m=float(e.max()),
                            covered_speed_controls=int(ok.sum()),
                            exceeding_e=int(np.sum(ok & (e > b + 1e-10))),
                            max_e_excess_m=float(np.max((e - b)[ok]))
                            if ok.any()
                            else None,
                        )
                    )
            attempts.append(
                dict(
                    cohort=cohort,
                    index=r["index"],
                    session=r["session"],
                    execution_token_ns=token,
                    scheduled_trigger_ns=r["trigger_ros_ns"],
                    guard_ros_ns=stop,
                    guard_phase_s=gs[3],
                    native_outcome=gs[4],
                    model=ex["reason"],
                    raw_contacts=int(pg["contacts"].max()),
                    genuine_issued_references=len(t),
                    maximum_joint_tracking_error_rad=float(
                        np.max(np.abs(frames[:, 1:8] - pg["q"][ids]))
                    ),
                    native_tracking_failure_log=[
                        l for _, l in r["native_log"] if "tracking_error_inf=" in l
                    ],
                )
            )
    save_csv(out / "preempted_tracking.csv", rows)
    save_json(
        out / "preempted_tracking.json",
        dict(
            physical_attempts=attempts,
            v2_frozen_sha256=sha(out / "v2_brake_start.json"),
            source="All registered control frames before each original native interruption; these attempts keep their own preempted outcome.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    audit(
        Path(__file__).resolve().parents[2],
        a.workspace.resolve() / STUDY / "612_round7/g1",
    )
