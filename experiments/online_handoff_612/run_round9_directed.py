"""Freeze the six I3-b/c predictions and run one 20-second directed case with native actuation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_baseline import (
    checked_snapshot,
    round3_switches,
    verify_calibration_controller,
)
from run_round8_regression import PLANNER, STUDY, digest, immutable, load, save
from run_round9_regression import ACTIVE, approved_table, observed_model_receipts
from score_world_contacts import contacts_reader, score as score_contacts


TARGETS = {"b": 20623, "c": 16937}
SEED = 2026112620
GEOMETRY_TOL_RAD = 1e-6
TRUE_FLAGS = (
    *ACTIVE,
    "CARE_ORACLE_READY_START",
    "CARE_ORACLE_STEP",
    "CARE_VIEWPOINT_GOAL",
    "CARE_REPLAN_LADDER",
    "CARE_LIVENESS_WATCHDOG",
    "CARE_SPEED_CAP_FROM_ENVELOPE",
    "CARE_CERTIFIED_PATH_EXEC",
    "CARE_CERTIFIED_SPEED_PROFILE",
    "CARE_FULL_WORLD_CONTACTS",
    "CARE_CALIBRATION_CONTROLLER",
    "CARE_UNIFIED_MARGIN",
)
OFF_FLAGS = (
    "CARE_PHASE_ENVELOPE",
    "CARE_STOP_SWEEP_REFINEMENT",
    "CARE_SPEED_SCHEDULED_MARGIN",
    "CARE_LOCAL_OBSERVATION_CHAIN",
)
HERE = Path(__file__).resolve().parent


def paths(root, arm):
    study = root / STUDY
    stage = study / "612_round9"
    spec = (
        study
        / (
            "612_round8/h5/target20623"
            if arm == "b"
            else "612_round7/g4/exploration/height_clutter_6171403"
        )
        / "q1_star.json"
    )
    if os.getenv("CARE_ROUND11_DIRECTED_RESULTS") == "true":
        if arm != "c":
            raise ValueError("Round eleven registers only the 16937 directed case")
        return study / "612_round11", study / "612_round11/d", spec
    if os.environ.get("CARE_J1_RESULTS") == "true":
        j1 = study / "612_round10"
        if arm == "b" and os.getenv("CARE_J1_RECOVERY_RESULTS") == "true":
            return j1, j1 / "j1/i3b_recovery", spec
        return j1, j1 / "j1" / ("i3" + arm), spec
    return stage, stage / ("i3" + arm), spec


def prediction_receipt(stage, arm, repeat, spec, table_sha, library_sha):
    cell = TARGETS[arm]
    historical = "c617g5finalclutter" + str(repeat)
    stem = historical + "_" + str(cell)
    pred_file = stage / "i4/directed_predictions" / (stem + ".json")
    profile_file = stage / "i2/final/profiles" / (stem + ".json")
    prediction, profile, spec_data = map(load, (pred_file, profile_file, spec))
    curve = prediction["source_curve"]
    if (
        prediction["tag"] != historical
        or prediction["target_flat"] != cell
        or spec_data["suggested_cell"]["flat"] != cell
        or curve["file"] != profile_file.name
        or curve["sha256"] != digest(profile_file)
        or curve["path_id"] != profile["path_id"]
        or not curve["qualification"]["service_certified"]
        or curve["qualification"]["library_sha256"] != library_sha
        or profile["map_sha256"] != curve["map_sha256"]
        or curve["map_sha256"] != prediction["initial_map_sha256"]
        or int(profile["map_ns"]) != int(curve["map_ns"])
        or profile["envelope_sha256"] != table_sha
        or curve["envelope_sha256"] != table_sha
        or np.max(np.abs(np.asarray(profile["vertices"][-1]) - spec_data["q1_star"]))
        > GEOMETRY_TOL_RAD
    ):
        raise ValueError(
            "Prediction does not use the frozen I2 curve, I1 model and registered joint goal"
        )
    map_file = pred_file.with_name(prediction["maps"])
    ledger = pred_file.with_name(prediction["packet_ledger"])
    if (
        digest(map_file) != prediction["maps_sha256"]
        or digest(ledger) != prediction["packet_ledger_sha256"]
    ):
        raise ValueError("Prediction map or raw source clock ledger differs")
    with np.load(map_file, allow_pickle=False) as grids:
        if (
            hashlib.sha256(grids["initial"].tobytes()).hexdigest()
            != prediction["initial_map_sha256"]
        ):
            raise ValueError("Forecast maps do not start from the frozen native map")
        start_state = int(grids["initial"][cell])
        idx = prediction["rule_order"].index("native25")
        final_state = int(grids["at_end_of_window"][idx, cell])
        first_at = float(grids["first_known_by_cell_s"][idx, cell])
    first = prediction["first_target_writes"]["native25"]
    time_s = first["first_predicted_fused_s"] if first is not None else None
    if (
        start_state != 0
        or final_state != prediction["final_target_by_rule"][idx]
        or prediction["horizon_s"] != 20
        or prediction["physical_heads"] != 8
        or prediction["complete_endpoint_view"] is not True
        or prediction["fused_packets"] <= 0
        or prediction["source_head_frames"] < 8
        or (first is None and (final_state != 0 or np.isfinite(first_at)))
        or (
            first is not None
            and (
                not 0 <= time_s <= 20
                or final_state not in (1, 2)
                or not np.isclose(time_s, first_at, rtol=0, atol=1e-9)
            )
        )
    ):
        raise ValueError(
            "Original eight-head replay does not support this predicted outcome"
        )
    return dict(
        arm=arm,
        seed=SEED,
        repeat=repeat,
        target_flat=cell,
        scene="height_clutter",
        source_tag=historical,
        spec=str(spec),
        spec_sha256=digest(spec),
        profile=str(profile_file),
        profile_sha256=digest(profile_file),
        source_path_id=curve["path_id"],
        native_source_map_sha256=curve["map_sha256"],
        source_map_ns=curve["map_ns"],
        predicted_write=first is not None,
        first_predicted_fused_s=time_s,
        first_predicted_source_s=first["first_source_s"] if first else None,
        motion_prefix_duration_s=prediction["motion_prefix_duration_s"],
        complete_endpoint_view_fused_s=prediction["complete_endpoint_view_fused_s"],
        source_clock_sha256=prediction["source_clock_sha256"],
        prediction=str(pred_file),
        prediction_sha256=digest(pred_file),
        packet_ledger_sha256=digest(ledger),
        maps_sha256=digest(map_file),
    )


def freeze(root):
    stage = root / STUDY / "612_round9"
    tmp = root / ".runtime_tmp"
    table = approved_table(root, stage / "i1/gate.json")
    i2 = load(stage / "i2/gate.json")
    library = tmp / "c619_i2_final/libcare_certified_reference.so"
    profiles = Path(i2["profiles_dir"])
    final = stage / "i2/final/profiles"
    if (
        not all(i2.get(k) is True for k in ("C1", "C2"))
        or not i2.get("source_revision")
        or i2["envelope_sha256"] != digest(table)
        or (
            profiles.resolve() != final.resolve()
            and not any(
                (p / profiles).resolve() == final.resolve()
                for p in (stage, stage / "i2", root, root / STUDY)
            )
        )
        or i2["reference_library_sha256"] != digest(library)
    ):
        raise ValueError(
            "Final I2 consistency, two-path qualification or preview library missing"
        )
    src = tmp / "c619_i3_snapshot"
    planner = tmp / "c618_h3_final_planner" / PLANNER
    safety = tmp / "c619_i2_safety_native"
    source_manifest = checked_snapshot(src, planner, digest)
    build = load(safety / "build.json")
    for key, required in build["binaries"].items():
        if digest(safety / key) != required:
            raise ValueError("Safety binary changed: " + key)
    contact_plugin = tmp / "libc618_contact_journal.so"
    release = dict(
        model=str(table),
        model_sha256=digest(table),
        i1_gate_sha256=digest(stage / "i1/gate.json"),
        i2_gate_sha256=digest(stage / "i2/gate.json"),
        i2_revision=i2["source_revision"],
        hard_floor_m=0.005,
        planner=str(planner),
        planner_sha256=digest(planner),
        snapshot=str(src),
        source_manifest_sha256=digest(src / "round3_sources.json"),
        snapshot_revision=source_manifest["revision"],
        safety_native=str(safety),
        binaries=build["binaries"],
        library=str(library),
        library_sha256=digest(library),
        world_plugin=str(contact_plugin),
        world_plugin_sha256=digest(contact_plugin),
        tracking_table=str(root / STUDY / "612_round5/e1/tracking_envelope.json"),
        seed=SEED,
        horizon_s=20,
        native_switches=round3_switches("oracle_step"),
        true_flags=list(TRUE_FLAGS),
        false_flags=list(OFF_FLAGS),
    )
    for arm in TARGETS:
        _, out, spec = paths(root, arm)
        forecasts = [
            prediction_receipt(
                stage, arm, r, spec, release["model_sha256"], release["library_sha256"]
            )
            for r in (1, 2, 3)
        ]
        immutable(out / "preregistration.json", dict(**release, forecasts=forecasts))
    revised = stage / "i2/refined/gate.json"
    gate = load(revised)
    actual = tmp / "c619_i3_refined_snapshot"
    manifest = checked_snapshot(actual, planner, digest)
    if (
        not all(gate.get(k) is True for k in ("C1", "C2"))
        or manifest["revision"] != gate["source_revision"]
        or gate["envelope_sha256"] != release["model_sha256"]
        or gate["reference_library_sha256"] != release["library_sha256"]
        or gate["byte_identical_registered_profiles"] != 6
    ):
        raise ValueError(
            "Revised runtime does not implement the certified two-target contract"
        )
    revision = dict(
        release,
        snapshot=str(actual),
        snapshot_revision=manifest["revision"],
        source_manifest_sha256=digest(actual / "round3_sources.json"),
        i2_gate_sha256=digest(revised),
        i2_revision=gate["source_revision"],
        qualification_file=str(revised),
    )
    for arm in TARGETS:
        _, out, _ = paths(root, arm)
        original = out / "preregistration.json"
        forecasts = load(original)["forecasts"]
        identity = {
            f["source_tag"]: digest(
                revised.parent / "profiles" / Path(f["profile"]).name
            )
            for f in forecasts
        }
        if any(identity[f["source_tag"]] != f["profile_sha256"] for f in forecasts):
            raise ValueError("Revised service changed a preregistered input")
        immutable(
            out / "deployment_revision.json",
            dict(
                **revision,
                registered_profiles=identity,
                original_preregistration_sha256=digest(original),
                original_i2_gate_sha256=digest(stage / "i2/gate.json"),
            ),
        )
    return revision


def freeze_protocol(root):
    from blind_directed_prediction import algorithm_sources

    release = freeze(root)
    code = HERE.parents[1]
    launchers = [
        "scripts/phase_e_actuator_readiness.py",
        *[
            "experiments/online_handoff_612/" + f
            for f in (
                "run_baseline.py",
                "private_runtime.py",
                "install_certified_path.py",
                "directed_episode_watch.py",
                "tracking_deployment.py",
                "install_contact_journal.py",
                "check_live_ros_node.py",
            )
        ],
    ]
    registered = {}
    for file in launchers:
        source = subprocess.check_output(
            ["git", "show", release["snapshot_revision"] + ":" + file], cwd=code
        )
        registered[file] = hashlib.sha256(source).hexdigest()
        if digest(code / file) != registered[file]:
            raise ValueError("Directed launch dependency changed: " + file)
    for arm in TARGETS:
        _, out, _ = paths(root, arm)
        immutable(
            out / "blind_protocol.json",
            dict(
                original_registration_sha256=digest(out / "preregistration.json"),
                deployed_revision_sha256=digest(out / "deployment_revision.json"),
                algorithm_files=algorithm_sources(),
                launch_files=registered,
                thresholds=dict(
                    start_ms=100,
                    p1_rad=GEOMETRY_TOL_RAD,
                    unknown_floor_m=0.005,
                    first_write_tolerance_s=0.5,
                    task_horizon_wall_s=20,
                ),
                primary="Forecast using the authenticated live path, its initial native map, original physical source/TF and fusion clocks, and same-owner physical first command",
                independent_historical_comparison="Frozen absolute I4 predictions are reported for every accepted token; across-window map hashes and curve differences are diagnostic",
                held_back="Future live grid states, any measured ray range or endpoint, target update events, and their timestamps",
            ),
        )
    return release


def assess_window(root, stage, tag, release, forecast):
    trial = root / ".runtime_tmp" / tag
    receipt_path = trial / "baseline/runs" / (tag + ".json")
    receipt = load(receipt_path) if receipt_path.is_file() else {}
    win = receipt.get("result", {}).get("benchmark_window", {})
    armed = bool(win.get("arm_token"))
    if not armed or not win.get("valid") or receipt.get("status") != "COMPLETE":
        native = list(
            (trial / "baseline/fixed/runtime/outputs").glob(
                "c5_5_vbc_gcdf_regime/*/run/goal_stop_status.json"
            )
        )
        armed = armed or any(
            load(x).get("benchmark_window", {}).get("arm_token") for x in native
        )
        return dict(
            valid=False,
            armed=bool(armed),
            reason="armed_incomplete" if armed else "not_armed",
            native_status=receipt.get("status"),
        )
    verify_calibration_controller(receipt)
    comp = load(trial / "comparison.json")
    env = receipt["actual_environment"]
    finish_path = release.get("finish_registered_path")
    if finish_path is not None and env.get("CARE_J1_FINISH_CERTIFIED_PATH") != str(finish_path).lower():
        raise ValueError("The recorded child environment differs from the registered J1 path ownership mode")
    if release.get("recover_registered") and (
        env.get("CARE_J1_RECOVER_CERTIFIED_PATH") != "true" or
        env.get("CARE_J1_REGISTERED_PROFILE_SHA256") != forecast["profile_sha256"] or
        digest(Path(env["CARE_J1_REGISTERED_PROFILE_FILE"])) != forecast["profile_sha256"]
    ):
        raise ValueError("Missing the qualified original path or its bounded recovery option")
    if (
        int(comp["seed"]) != SEED
        or int(comp["case"]) != 14
        or any(env.get(k) != "true" for k in TRUE_FLAGS)
        or any(env.get(k, "false") != "false" for k in OFF_FLAGS)
        or env.get("CARE_VBC_UNKNOWN_POLICY") != "enforce"
        or float(env["CARE_UNKNOWN_HARD_FLOOR_M"]) != 0.005
    ):
        raise ValueError(
            "Different seed, case, certified-path preset or safety contract"
        )
    for var, expected in (
        ("CARE_BRAKE_START_ENVELOPE_FILE", release["model_sha256"]),
        ("CARE_CERTIFIED_REFERENCE_LIBRARY", release["library_sha256"]),
        ("CARE_ORACLE_STEP_FILE", forecast["spec_sha256"]),
    ):
        if digest(Path(env[var])) != expected:
            raise ValueError("Runtime identity differs: " + var)
    deployment = load(trial / "deployment.json")["handoff_612_changes"]
    for name, expected in {
        PLANNER: release["planner_sha256"],
        **release["binaries"],
    }.items():
        if not any(
            p.startswith("devel/lib/") and p.endswith("/" + name) and v == expected
            for p, v in deployment.items()
        ):
            raise ValueError("Installed directed native differs: " + name)
    core = trial / "baseline/fixed/runtime"
    live = observed_model_receipts(core, tag, release["model_sha256"])
    contacts = stage / "contacts"
    contacts.mkdir(parents=True, exist_ok=True)
    message, schema = contacts_reader(contacts)
    sim_clock = None
    if os.getenv("CARE_ROUND11_DIRECTED_RESULTS") == "true":
        sim_clock = load(stage / "d/timing" / tag / "task_clock.json")
        since = int(sim_clock["arm_clock_ns"])
        if sim_clock["clock_domain"] != "sim" or sim_clock["target_sim_duration_s"] != 60:
            raise ValueError("The directed capture has a different clock or horizon")
        contact = score_contacts(root, contacts, tag, message, schema, interval_ns=(since, since + 60_000_000_000))
    else:
        contact = score_contacts(root, contacts, tag, message, schema)
    save(contacts / tag / "window.json", contact)
    complete = contact["whole_window_source_verified"] and contact["missing_ticks"] == 0
    reason = "complete" if complete else "incomplete_physics_contact_capture"
    if sim_clock and (not sim_clock["renderer_matches"] or sim_clock["rtf"] < .9 or
                      sim_clock["completion_clock_ns"] < sim_clock["arm_clock_ns"] + 60_000_000_000):
        reason = "incomplete_or_low_rtf_simulation"
    return dict(
        valid=reason == "complete",
        armed=True,
        reason=reason,
        task_clock=sim_clock,
        archive_sha256=receipt["result"]["archive_sha256"],
        finish_registered_path=finish_path,
        recover_registered=release.get("recover_registered", False),
        whole_world_contact=contact,
        actual_model_receipts=live,
        benchmark_window=win,
    )


def run_one(root, arm, repeat, *, release=None, tag_prefix="c619", full_path=False, contact_stage=None):
    release = freeze_protocol(root) if release is None else release
    stage, out, _ = paths(root, arm)
    contact_stage = stage if contact_stage is None else contact_stage
    forecast = load(out / "preregistration.json")["forecasts"][repeat - 1]
    attempts_file = out / "attempts" / (str(repeat) + ".json")
    attempts = load(attempts_file) if attempts_file.is_file() else []
    if attempts and attempts[-1]["valid"]:
        return attempts[-1]
    suffix = "" if not attempts else "retry" + str(len(attempts))
    tag = tag_prefix + arm + "clutter" + str(repeat) + suffix
    env = os.environ.copy()
    env.update({key: "true" for key in TRUE_FLAGS})
    env.update({key: "false" for key in OFF_FLAGS})
    env.update(
        CARE_CALIBRATION_CONTROLLER_RECORD=release["model"],
        CARE_ORACLE_STEP_FILE=forecast["spec"],
        CARE_ORACLE_STEP_SHA256=forecast["spec_sha256"],
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        CARE_CERTIFIED_REFERENCE_LIBRARY=release["library"],
        CARE_WORLD_CONTACT_ROOT=str(contact_stage / "contacts"),
        CARE_WORLD_CONTACT_PLUGIN=release["world_plugin"],
    )
    if "finish_registered_path" in release:
        if full_path != release["finish_registered_path"]:
            raise ValueError("J1 path ownership request differs from its deployment registration")
        env["CARE_J1_FINISH_CERTIFIED_PATH"] = str(full_path).lower()
    if release.get("recover_registered"):
        env.update(CARE_J1_RECOVER_CERTIFIED_PATH="true",
                   CARE_J1_REGISTERED_PROFILE_FILE=forecast["profile"],
                   CARE_J1_REGISTERED_PROFILE_SHA256=forecast["profile_sha256"])
    args = [
        sys.executable,
        "-B",
        str(HERE / "run_baseline.py"),
        "--workspace",
        str(root),
        "--tag",
        tag,
        "--scene",
        "clutter",
        "--stage",
        "oracle_step",
        "--native",
        release["planner"],
        "--source-tree",
        release["snapshot"],
        "--safety-native",
        release["safety_native"],
        "--tracking-envelope",
        release["tracking_table"],
        "--unified-envelope",
        release["model"],
    ]
    with (out / (tag + ".run.log")).open("a") as log:
        code = subprocess.run(
            args, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    row = assess_window(root, contact_stage, tag, release, forecast)
    row.update(
        tag=tag,
        arm=arm,
        repeat=repeat,
        target_flat=TARGETS[arm],
        runner_exit_code=code,
        preregistration_sha256=digest(out / "preregistration.json"),
        deployment_revision_sha256=digest(out / "deployment_revision.json"),
        blind_protocol_sha256=digest(out / "blind_protocol.json"),
    )
    attempts.append(row)
    save(attempts_file, attempts)
    return row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--arm", choices=tuple(TARGETS))
    cli.add_argument("--repeat", type=int, choices=(1, 2, 3))
    args = cli.parse_args()
    if args.freeze:
        freeze_protocol(args.workspace.resolve())
    else:
        if args.arm is None or args.repeat is None:
            cli.error("--arm and --repeat are required")
        print(
            json.dumps(run_one(args.workspace.resolve(), args.arm, args.repeat)),
            flush=True,
        )
