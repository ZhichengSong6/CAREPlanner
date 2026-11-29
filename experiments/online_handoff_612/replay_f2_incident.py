"""Counterfactual F2 clearance on the signed and executed trajectory from the native D2 incident."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import replay
from audit_volumetric_unknown import URDF
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, read
from f2_speed_margins import interval_margins, margin_at_state
from observation_gain import INF
from replay_tracking_envelope_incident import TAG, support_point, stop_path
from signed_path_clearance import SignedGeometry, center_curve
from slow_motion_attribution import messages
from slow_motion_solves import trajectories
from unknown_distance_tracking import endpoint_transform


def curve_witnesses(kin, geom, artifact, trajectory, point, link):
    q, v, h = trajectory[:, :7], trajectory[:, 7:14], trajectory[:, -1] * 1e-9
    c = center_curve(q, v, h)
    dt = np.diff(h)
    # Every knot uses the derivative of the actual interpolation. The historical
    # selector can substitute a linear interpolant for inconsistent velocity knots.
    x = np.r_[np.zeros(len(dt)), 1.0]
    ids = np.r_[np.arange(len(dt)), len(dt) - 1]
    v_at = (q[ids + 1] - q[ids] + (4 - 8 * x[:, None]) * c[ids]) / dt[ids, None]
    endpoint = endpoint_transform(kin)
    lo, hi, margins = interval_margins(
        kin, artifact, q[:-1], q[1:], c, dt, endpoint=endpoint
    )
    out = []
    for i, (qi, dqi) in enumerate(zip(q, v_at)):
        speed, bin_num, margin = margin_at_state(
            kin, artifact, qi, dqi, endpoint=endpoint
        )
        proof = support_point(geom, qi, point, link)
        j = ids[i]
        proof.update(
            phase_ns=int(trajectory[i, -1]),
            speed_mps=speed,
            speed_bin=bin_num,
            actual_knot_margin_m=margin[link],
            knot_veto=proof["signed_distance_m"] <= margin[link],
            containing_interval_speed_range_mps=[float(lo[j]), float(hi[j])],
            full_interval_margin_m=float(margins[link][j]),
            signed_clearance_to_dynamic_margin_m=proof["signed_distance_m"]
            - margin[link],
        )
        out.append(proof)
    return out


def run(root, out):
    study = root / STUDY
    r4 = study / "612_round4/d2"
    r5 = study / "612_round5"
    prior = r5 / "e1/incident_replay.json"
    original = read(prior)
    raw = read(r4 / (TAG + "_safety_incident.json"))
    artfile = out / "tracking_speed_envelope.json"
    frozen = read(artfile)
    record = next(
        r for r in read(r5 / "e2/source_manifest.json")["windows"] if r["tag"] == TAG
    )
    source = root / record["archive"]
    model = study / "612_round3/replay_runtime" / URDF
    if not (
        sha(source)
        == original["archive_sha256"]
        == raw["archive_sha256"]
        == record["archive_sha256"]
        and sha(model) == original["urdf_sha256"] == frozen["urdf_sha256"]
    ):
        raise ValueError("Geometry or native incident recording changed")
    if (
        TAG not in read(out / "holdout_report.json")["holdout_tags"]
        or TAG in frozen["train_windows"] + frozen["calibration_windows"]
    ):
        raise ValueError("Incident window participated in calibration")
    cell = np.array(original["unknown_center_m"])
    cid = int(replay.indices(cell[None])[0])
    ledger = r5 / "e2/inputs" / (TAG + ".npz")
    with np.load(ledger) as f:
        if (
            cid != original["target_cell_id"]
            or f["prior"][cid]
            or f["first_free"][cid] < INF
            or f["first_hit"][cid] < INF
        ):
            raise ValueError(
                "Independent original initial/prior/ray reconstruction does not establish UNKNOWN for the entire recording"
            )
    kin = RobotGeometry(model)
    geom = SignedGeometry(model.parents[3], root)
    a = original["audited_candidate_stamp_ns"]
    ex = original["executed_stamp_ns"]
    raw_stamp = original["raw_candidate_stamp_ns"]
    with ZipFile(source) as z:
        sign = trajectories(z, "committed_trajectory")[ex]
        audited = trajectories(z, "audited_candidate_trajectory")[a]
        if not np.array_equal(sign, audited):
            raise ValueError("Audited and executed knots differ")
        outcome = next(
            t
            for t, d in messages(z, "verification_outcome")
            if d.get("execution_stamp_ns") == str(ex)
            and d.get("raw_candidate_stamp_ns") == str(raw_stamp)
            and d.get("audited_trajectory_stamp_ns") == str(a)
            and d.get("committed") == "1"
        )
    entries = curve_witnesses(kin, geom, frozen, sign, cell, "link4")
    yes = next((r for r in entries if r["knot_veto"]), None)
    if not yes:
        raise ValueError(
            "No genuine dynamic-margin counterexample along the audited curve"
        )
    brake = original["brake_counterfactual"]
    stop = stop_path(
        np.array(brake["measured_q"]),
        np.array(brake["measured_dq"]),
        np.array(original["acceleration_rad_s2"]),
        brake["age_s"],
        original["controller_period_s"],
    )
    stops = curve_witnesses(kin, geom, frozen, stop, cell, "link4")
    result = dict(
        schema="care_speed_tracking_incident_replay_v1",
        tag=TAG,
        calibration_sha256=sha(artfile),
        bag_sha256=record["bag_sha256"],
        archive_sha256=sha(source),
        original_e1_incident_receipt_sha256=sha(prior),
        extended_sensor_ledger_sha256=sha(ledger),
        holdout=True,
        raw_stamp_ns=raw_stamp,
        audited_stamp_ns=a,
        execution_stamp_ns=ex,
        signed_outcome_recorded_ns=outcome,
        target_cell_index=[int(x) for x in np.unravel_index(cid, replay.SHAPE)],
        target_center_m=cell.tolist(),
        physical_first_body_entry_ns=original["observed_first_measured_entry_ns"],
        physical_original_stop=original["actual_stop"],
        source_evidence=dict(
            initial_free=False,
            certified_free_or_hit_ever=False,
            raw_input=original["raw_evidence"],
            original_audited_target_query=original["original_candidate_map_reply"],
            later_native_target_query=original["original_execution_map_reply"],
        ),
        s1_veto_in_replay=True,
        first_vetoed_signed_knot=yes,
        all_original_signed_knots=entries,
        decision_lead_before_original_entry_ms=(
            original["observed_first_measured_entry_ns"] - outcome
        )
        * 1e-6,
        auxiliary_measured_brake_replay=dict(
            tracker_sample_ns=brake["tracker_sample_ns"],
            measured_header_ns=brake["measured_header_ns"],
            real_state_brake_knots=stops,
            original_measured_q=brake["measured_q"],
            original_measured_dq=brake["measured_dq"],
            original_final_speed_rad_s=brake["final_speed_inf_rad_s"],
            any_predicted_knot_inside=any(r["knot_veto"] for r in stops),
            raw_continuous_stop_clearance=brake[
                "continuous_stop_sweep_to_target_unknown"
            ],
        ),
        scope="The original candidate did not query this center in its selective receipt. The completed physical input ledger excludes a certified free or hit at all times; the later native receipt explicitly reports UNKNOWN. Applying F2 would veto at an actual audited knot before physical entry. This replay supplies no new live issuance or proof of actual physical stopping under F2.",
    )
    save_json(out / "s1_replay.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    root = a.workspace.resolve()
    run(root, root / STUDY / "612_round6/f2")
