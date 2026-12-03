"""Score all B/C5 scientific outcomes against their declared runtime and full 60 s physics interval."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from run_round8_regression import STUDY, digest, load, save


HERE = Path(__file__).resolve().parent


def raw_score(root, out, tag):
    target = out / "window_scores" / (tag + ".json")
    if not target.is_file():
        target.parent.mkdir(exist_ok=True)
        args = [
            sys.executable,
            "-B",
            str(HERE / "score_window.py"),
            "--workspace",
            str(root),
            "--output",
            str(target.parent),
            tag,
        ]
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            CARE_FIXED_MOUNT_AUDIT="false",
            CARE_TASK_REGION_OBSERVATION_AUDIT="false",
            CARE_OFFLINE_RELATIVE_GUARDS="false",
        )
        if 'f_verified' in out.parts or '612_round17' in out.parts or '612_round18' in out.parts or '612_round19' in out.parts or '612_round20' in out.parts:
            env.update(CARE_DIAGNOSTIC_UNHANDLED_REPLACEMENT_INPUTS='true',
                CARE_DIAGNOSTIC_CLOCK_PAIRS_FILE=str(out.parents[1]/'timing'/tag/'clock_pairs.csv'))
        if '612_round18' in out.parts or '612_round19' in out.parts or '612_round20' in out.parts:
            env.update(CARE_ROUND18_CENSOR_OUTSIDE_TASK_DIAGNOSTICS='true',
                CARE_ROUND18_OUTSIDE_TASK_DIAGNOSTICS_FILE=str(out/'outside_window_replacement_inputs.json'))
        with (out / "handoff_score.log").open("w") as log:
            subprocess.run(
                args,
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    return load(target)


def score(root, directory, entry, *, allow_diagnostic=False):
    from audit_final_failure_recovery import score as liveness, save as save_with_numpy_scalars
    from audit_round7_r1 import samples
    from collect_replan_receipts import collect
    from replay_floor_stops import score as floor_stops
    from round18_motion_metrics import motion
    from round11_unknown_blockers import score as blockers
    from score_hard_floor import score as floor, GRID, POINT_GRID
    from score_round8_gates import scored as h1_gates
    from score_start_motion import score as start_motion
    from score_execution_recovery import score as recovery

    row = entry["registered"]
    tag = entry["tag"]
    trial = root / ".runtime_tmp" / tag
    runtime = trial / "baseline/fixed/runtime"
    rec = load(trial / "baseline/runs" / (tag + ".json"))
    res = rec["result"]
    z = next(runtime.glob("*live_" + tag + ".zip"))
    diagnostic_complete=(allow_diagnostic and entry.get('armed') is True
        and entry.get('reason')=='low_rtf' and entry.get('physics_ticks')==entry.get('expected_physics_ticks')
        and bool(entry.get('physics_ticks')))
    if digest(z) != entry["archive_sha256"] or (not entry["valid"] and not diagnostic_complete):
        raise ValueError("Scoring requires the retained valid registered archive")
    out = directory / "metrics" / tag
    out.mkdir(parents=True, exist_ok=True)
    timing = directory / "timing" / tag
    native_clock = load(timing / "task_clock.json")
    lo = native_clock["arm_clock_ns"]
    duration_ns=round(native_clock["target_sim_duration_s"]*1e9)
    interval = (lo, lo + duration_ns)
    original = raw_score(root, out, tag)
    actual_motion = motion(root, z, timing, original)
    save(out / "dual_motion.json", actual_motion)
    g1 = Path(
        load(root / STUDY / "612_round10/j1/i3a/deployment.json")[
            "approved_unified_file"
        ]
    )
    legacy = row["pipeline"] in ("611", "phase_e")
    use_g2 = (row["pipeline"].startswith("G2") or row["pipeline"]=="F17") and 'S' not in row.get('restore_groups',[])
    hard = out / (tag + "_summary.json")
    geom = (
        load(hard)
        if hard.exists()
        else floor(
            root,
            tag,
            out,
            g1 if use_g2 else None,
            grid_topic=('/care_planner/diagnostics/tracking_evidence' if row.get('diagnostic_grid') and 'S' in row.get('restore_groups',[]) else POINT_GRID if legacy or row.get('record_map_points') else GRID),
            mask_path=directory.parent / "b/phase_e_fixed_mount_voxels.json"
            if row["pipeline"] == "phase_e"
            else None,
            interval_ns=interval,
        )
    )
    if geom["archive_sha256"] != entry["archive_sha256"] or geom.get("interval_ros_ns") != list(interval):
        raise ValueError("Hard floor source or armed interval changed")
    original_r1 = dict(scheduled=original['guards']['r1_directions_published'],
        computations=original['guards']['r1_calls'],scope='Frozen publication counts; modern sensor/token attribution fields are not provided') if legacy else samples(
        out,
        tag,
        source=trial,
        registered_repeat=row["repeat"],
        registered_scene=row["scene"],
    )
    save(out / "actual_r1.json", original_r1)
    unknown = blockers(root, tag, out, interval_ns=interval)
    l1 = liveness(root, out, tag, out / "liveness")
    from round11_review_metrics import receipt_delays_and_conditions

    native_delays, subconditions = receipt_delays_and_conditions(z, l1, native_clock, runtime, tag)
    save(out / "review_latency_and_reasons.json", dict(delays=native_delays, conditions=subconditions))
    physical = load(directory.parent / "contacts" / tag / "window.json")
    if not physical["whole_window_source_verified"]:
        raise ValueError("Missing full physics data")
    z3 = z5 = s7 = None
    guard_note = None
    legacy_controller = legacy or (row.get('round')==15 and 'S' in row.get('restore_groups',[]))
    if not legacy_controller:
        start = start_motion(root, tag, out, interval_ns=interval)
        stop = floor_stops(root, out, tag)
        col = collect(trial, tag, out / "h1")
        hard_gates = h1_gates(
            root, out, row["group"], tag, col, out / (tag + "_physical.npz"), g1
        )
        z3 = hard_gates["Z3"]
        s7 = subconditions
        z5 = recovery(root, out, tag, out / "z5", out / "gates" / (tag + ".json"))
    else:
        start = None
        stop = None
        s7 = subconditions
        guard_note = (
            "The original controller has command delivery and physical joint samples, but lacks "
            "the stamped receiver-side applied command/owner sequence and the later unified stop interface. "
            "No owned applied-command/Z5 or unified false-stop result is inferred from that transport."
        )
    limits = original["guards"]["raw_joint_limits"]
    first = res["benchmark_window"].get("first_qualified_pose_ros_ns")
    t0 = native_clock["arm_clock_ns"]
    in_time = first is not None and t0 <= first <= t0 + duration_ns
    strict = bool(res.get("strict_success") and in_time)
    s3 = dict(
        moving_contact_frames=physical["moving_robot_contact_frames"],
        full_contact_bounds=physical["moving_robot_contact_frames_bounds"],
        expected_ticks=physical["expected_ticks"],
        actual_ticks=physical["observed_ticks"],
        execution_audit_report=res.get("execution_vbc",original['guards']['execution_audits']),
        raw_joint_limits=limits,
    )
    original_metrics = original["metrics"]
    score = dict(
        tag=tag,
        timing_release_eligible=bool(entry['valid']),
        diagnostic_only=bool(not entry['valid'] or row.get('diagnostic',False)),
        archive_sha256=digest(z),
        registered=row,
        clock=native_clock,
        M0_native_strict_inside_60sim=strict,
        native_strict_success=res.get("strict_success"),
        M0_first_qualified_sim_s=(first - t0) * 1e-9 if first is not None else None,
        first_confirmed_terminal_rest_sim_ns=entry[
            "first_confirmed_terminal_rest_ros_ns"
        ],
        M0_M11_original_definitions=original_metrics,
        simulation_time_metrics=actual_motion,
        X2_unknown=unknown,
        M11_position_m=res["final_position_error_m"],
        M11_orientation_rad=res["final_orientation_error_rad"],
        R1_actual_published=original_r1["scheduled"],
        R1_computations=original_r1["computations"],
        L1_L2=l1,
        L2_simulation=native_delays,
        Z3=z3,
        Z5=z5,
        S2_measured=geom,
        S3_native=s3,
        S5_native_stop_replay=stop,
        S6_source=entry["archive_sha256"],
        S6_per_window="flange.json",
        S7=s7,
        source_for_named_S6="Independent per-window geometry audit from the measured joint stream",
        controller_scope=guard_note,
        controller_start=start,
    )
    save_with_numpy_scalars(out / "metrics.json", score)
    return score


def accepted(folder):
    for p in sorted((folder / "attempts").glob("*.json")):
        rows = [r for r in load(p) if r["valid"]]
        if len(rows) > 1:
            raise ValueError("Two selected archives for " + p.stem)
        yield from rows


def refresh_recovery_clock(root, folder, entry, saved, data):
    """Rejoin existing scientific windows whose old parser omitted robot-clock resolutions."""
    from audit_final_failure_recovery import score as liveness
    from round11_review_metrics import receipt_delays_and_conditions

    tag = entry["tag"]
    out = saved.parent
    runtime = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    archive, = runtime.glob("*live_" + tag + ".zip")
    l1 = liveness(root, out, tag, out / "liveness")
    if l1["archive_sha256"] != data["archive_sha256"]:
        raise ValueError("Recovery receipts came from another trial")
    delays, decisions = receipt_delays_and_conditions(archive, l1, data["clock"], runtime, tag)
    save(out / "review_latency_and_reasons.json", dict(delays=delays, conditions=decisions))
    data.update(L1_L2=load(out / "liveness/windows" / (tag + ".json")),
                L2_simulation=delays, S7=decisions)
    save(saved, data)


def score_accepted(root, folder, tags, pending, until):
    requested = set(tags)
    while True:
        entries = [row for row in accepted(folder) if not requested or row["tag"] in requested]
        for row in entries:
            saved = folder / "metrics" / row["tag"] / "metrics.json"
            if pending and saved.is_file():
                existing = load(saved)
                if existing["archive_sha256"] != row["archive_sha256"]:
                    raise ValueError("Completed score references a different archive: " + row["tag"])
                if existing["L2_simulation"].get("source_clock_schema") != 2:
                    refresh_recovery_clock(root, folder, row, saved, existing)
                continue
            print(row["tag"], score(root, folder, row)["M0_native_strict_inside_60sim"], flush=True)
        if not until or len(entries) >= until:
            return
        time.sleep(8)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", choices=("b", "c5", "c5r"), default="b")
    p.add_argument("--pending", action="store_true", help="Retain completed per-window scores")
    p.add_argument("--wait-for", type=int, default=0, help="Follow new valid archives until this count")
    p.add_argument("tags", nargs="*")
    a = p.parse_args()
    r = a.workspace.resolve()
    d = r / STUDY / "612_round11" / a.stage
    score_accepted(r, d, a.tags, a.pending or a.wait_for > 0, a.wait_for)
