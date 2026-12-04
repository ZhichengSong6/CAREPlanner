"""Run a registered B/C5 window and preserve its real controller, source, clock and contact evidence."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

from round11_protocol import GROUND_FILE, GROUND_FLAGS, GROUND_PATHS
from round11_live_identity import review_processes
from round11_runtime import c5_flags
from run_baseline import verify_calibration_controller
from run_round8_regression import STUDY, digest, immutable, load, save
from score_world_contacts import contacts_reader, score as score_contacts


def registration(root, stage, group, case, scene, repeat, *, study_number=11):
    directory = root / STUDY / ("viscdf_round22" if study_number==22 else f"612_round{study_number}") / stage
    path = directory / "preregistration.json"
    cases = [
        r
        for r in load(path)["rows"]
        if (r["group"], r["case"], r["scene"], r["repeat"])
        == (group, case, scene, repeat)
    ]
    if len(cases) != 1:
        raise ValueError("Selection does not identify one registered trial")
    return directory, path, cases[0]


def tag_for(row, attempt):
    scene = {"baseline": "e", "height_clutter": "h", "detour_box": "d", "nonblocking_box": "n"}[row["scene"]]
    group=row["group"].lower()
    if row.get('round')==21 and row.get('old_table'):group='old'+group
    if row.get('round')==20 and row.get('round20_revision')=='safe':group='s'+('old' if row.get('old_table') and not row.get('smoke_sim_s') else '')+group
    if row.get('round')==18 and row.get('pipeline') in ('F18B','F18C','F18D','F18E','F18F','F18H'):group={'F18B':'a','F18C':'c','F18D':'d','F18E':'e','F18F':'f','F18H':'h'}[row['pipeline']]+('v' if row.get('attestation_revision')=='wire_v2' else '')+group
    if row.get('round')==17 and group=='wfprimesmoke':group='wfsmoke'
    if row.get('round')==19 and row.get('round19_inventory_revision')=='external_v2':group=('e' if row.get('geometry_revision') else 'v')+group
    stem = ("c6"+str(10+row["round"]) if row.get("round",11)>=12 else "c621") + group + row["case"] + scene + str(row["repeat"])
    return stem + ("retry" + str(attempt - 1) if attempt > 1 else "")


def native_manifest(directory, row):
    if row.get("round",11) >= 12:
        return directory / 'c' / row.get('native_record', 'native.json')
    if row.get("series") == "c5r":
        return directory / "c5r/native.json"
    return directory / "b/build" / row["pipeline"] / "native.json"


def gates(root, row):
    d = root / STUDY / "612_round11"
    a = load(d / "a/gate.json")
    if (
        a.get("qualified") is not True
        or a.get("launch_env", {}).get("CARE_RENDERER") != "hardware"
        or not a.get("renderer")
    ):
        raise ValueError("Full-stack timing or equivalence has not qualified")
    for key in (
        "depth_equivalence_passed",
        "map_equivalence_passed",
        "rgb_zero_subscribers",
    ):
        if a.get(key) is not True:
            raise ValueError("A evidence missing " + key)
    if row["pipeline"] == "phase_e":
        decision = d / "b/phase_e_scope_decision.json"
        if not decision.exists():
            raise ValueError(
                "Original 1227-cell and common 291-cell protocols conflict; waiting on scope"
            )
        q = load(decision)
        if q.get("approved_mode") not in ("common_291", "released_1227"):
            raise ValueError(
                "Released-phase setup must follow the recorded user decision"
            )
    if row["stage"] == "c5":
        gate = load(d / "c/c5_release.json")
        if gate.get("authorized") is not True:
            raise ValueError("C5 interventions are not yet frozen")
    if row.get("series") == "c5r":
        from run_round11_c5r import validate_release
        validate_release(root)
    if row.get("round",11) >= 12:
        from round12_runtime import verify_a

        verify_a(root)
    return a


def arguments(root, directory, pr, row, tag, *, renderer_settings=None):
    out = directory.parent
    folder = root / ".runtime_tmp" / tag
    pipeline = row["pipeline"]
    native_file = native_manifest(out, row)
    runtime = root / (".runtime_tmp/c6"+str(10+row["round"])+"_build" if row.get("round",11)>=12 else ".runtime_tmp/c621_build") / pipeline
    if row.get('runtime_build_dir'):runtime=Path(row['runtime_build_dir'])
    model = load(root / STUDY / "612_round10/j1/i3a/deployment.json")
    selected = directory / "inputs" / (tag + ".json")
    immutable(selected, dict(tag=tag, row=row, registration_sha256=digest(pr)))
    env = {
        "CARE_ROUND11_TRIAL_FILE": str(selected),
        "CARE_ROUND11_NATIVE_BUILD": str(native_file),
        "CARE_SIM_CLOCK_DEADLINES": "true",
        "CARE_HOLD_TIMELINE": "true",
        "CARE_WINDOW_CLOCK": "sim",
        "CARE_ENABLE_RGB": "false",
        "CARE_RENDERER": "hardware",
        "CARE_WINDOW_CLOCK_DIRECTORY": str(directory / "timing" / tag),
        "CARE_FULL_WORLD_CONTACTS": "true",
        "CARE_WORLD_CONTACT_ROOT": str(out / "contacts"),
        "CARE_WORLD_CONTACT_PLUGIN": str(
            root / ".runtime_tmp/libc618_contact_journal.so"
        ),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    if renderer_settings:
        for name, value in renderer_settings.items():
            if name in env and env[name] != value:
                raise ValueError(
                    "The approved renderer settings alter the registered trial " + name
                )
            env[name] = str(value)
    if os.getenv("CARE_GAZEBO_PHYSICAL_CORES"):
        env["CARE_GAZEBO_PHYSICAL_CORES"] = os.environ["CARE_GAZEBO_PHYSICAL_CORES"]
    for name in (
        "CARE_CERTIFIED_PATH_EXEC",
        "CARE_PHASE_ENVELOPE",
        "CARE_ORACLE_STEP",
        "CARE_SIM_HARD_BRAKE",
        "CARE_MONITOR_DUPLICATE_REPLAN",
        "CARE_STOP_SWEEP_REFINEMENT",
    ):
        env[name] = "false"
    legacy = pipeline in ("phase_e", "611")
    diagnostic_legacy=(row.get('round')==15 and row.get('diagnostic') and 'S' in row.get('restore_groups',[]))
    env["CARE_CALIBRATION_CONTROLLER"] = str(not legacy and not diagnostic_legacy).lower()
    stage = (
        "p0" if legacy or diagnostic_legacy else "speed_margin" if pipeline == "F1_F2" else "unified_margin"
    )
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve().with_name("run_baseline.py")),
        "--workspace",
        str(root),
        "--tag",
        tag,
        "--scene",
        "empty" if row["scene"] == "baseline" else "clutter",
        "--source-tree",
        str(runtime / "tree"),
        "--native",
        str(runtime / "native/local_sparse_scp_planner_node"),
        "--stage",
        stage,
    ]
    if not legacy:
        grp = "baseline" if pipeline == "F1_F2" else "g2"
        env.update(
            {
                k: str(v).lower()
                for k, v in model["groups"][grp]["stage_switches"].items()
            }
        )
        calibration = (
            root / STUDY / "612_round7/g1/brake_start_envelope.json"
            if grp == "baseline"
            else Path(model["approved_unified_file"])
        )
        if (
            digest(calibration)
            != model[
                "G1_table_sha256" if grp == "baseline" else "approved_unified_sha256"
            ]
        ):
            raise ValueError("Original calibration changed")
        if row.get('round')==15 and row.get('diagnostic') and row.get('diagnostic_envelope'):
            alternative=Path(row['diagnostic_envelope']);old=load(calibration);new=load(alternative)
            if any(old[k]!=new[k] for k in old if k!='calibration_control_identity'):
                raise ValueError('Diagnostic envelope may change deployment fingerprint only, never empirical margins')
            calibration=alternative
        if row.get('round') in (20,21):
            env.update(CARE_DIAGNOSTIC_RUN='true',CARE_DIAG_OLD_BRAKE_TABLE=str(bool(row.get('old_table'))).lower())
            if row.get('r2_table'):
                qualification=load(root/STUDY/'612_round20/r2/qualification.json')
                if not qualification['passed']:raise ValueError('Unqualified R2 diagnostic table')
                calibration=root/STUDY/'612_round20/r2/brake_start_envelope.json'
                if digest(calibration)!=qualification['table_sha256']:raise ValueError('R2 hash differs from qualification')
                env['CARE_DIAG_VALIDATED_R2']='true'
            elif not row.get('old_table'):
                calibration=Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612')/'src/care_confidence_map/config/brake_start_envelope_r1.json'
        env["CARE_CALIBRATION_CONTROLLER_RECORD"] = str(calibration)
        cmd.extend(
            [
                "--safety-native",
                str(runtime / "safety"),
                "--tracking-envelope",
                str(root / STUDY / "612_round5/e1/tracking_envelope.json"),
            ]
        )
        cmd.extend(
            [
                "--speed-envelope",
                str(root / STUDY / "612_round6/f2/tracking_speed_envelope.json"),
            ]
            if grp == "baseline"
            else ["--unified-envelope", str(calibration)]
        )
    if row["stage"] == "c5":
        env.update(c5_flags(root))
    if row.get('round') in (17,18,19,20,21,22):
        observer=root/('.runtime_tmp/c6'+str(10+row['round'])+'_build/observer')
        env.update(CARE_LOADED_CODE_TRACE='true',
            CARE_LOADED_MODULE_DIRECTORY=str(out/'fingerprints'/tag/'python'),
            PYTHONPATH=str(observer)+':'+str(Path(__file__).resolve().parent)+':'+os.environ.get('PYTHONPATH',''))
    if row.get('round') in (20,21):
        checkout=Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612')
        env['PYTHONPATH']=':'.join([str(checkout/'src/egocentric_arm_planner/scripts'),str(checkout/'src/care_visibility_cdf/scripts'),env.get('PYTHONPATH',os.environ.get('PYTHONPATH',''))])
    return folder, cmd, env


def trial_score(root, directory, row, tag):
    folder = root / ".runtime_tmp" / tag
    p = folder / "baseline/runs" / (tag + ".json")
    if not p.exists():
        return dict(
            tag=tag, valid=False, armed=False, reason="startup_without_task_receipt"
        )
    full = load(p)
    data = full.get("result", {})
    window = data.get("benchmark_window", {})
    if not window.get("valid") or full.get("status") != "COMPLETE":
        native = next(
            (folder / "baseline/fixed/runtime/outputs").glob(
                "c5_5_vbc_gcdf_regime/*/run/goal_stop_status.json"
            ),
            None,
        )
        armed = bool(
            window.get("arm_token")
            or (native and load(native).get("benchmark_window", {}).get("arm_token"))
        )
        return dict(
            tag=tag,
            valid=False,
            armed=armed,
            reason="armed_incomplete" if armed else "not_armed",
            run_receipt=str(p),
            original_error=full.get("error"),
        )
    timing = directory / "timing" / tag
    clock = load(timing / "task_clock.json")
    target_duration=float(row.get('window_sim_s',row.get('smoke_sim_s',60.)))
    round17_duration=(row.get('round') in (17,18,19,20,21,22) and row.get('diagnostic') and
                      (target_duration in (60.,120.) or (target_duration==20. and row.get('smoke_sim_s')==20.)))
    if target_duration!=60. and not round17_duration and not (row.get('round')==16 and row.get('diagnostic') and target_duration==20.):
        raise ValueError('Only a preregistered Round16 diagnostic smoke may change task duration')
    if clock["clock_domain"] != "sim" or round(clock["target_sim_duration_s"] * 1e9) != round(target_duration*1e9):
        raise ValueError("This is not the registered 60 s simulation clock")
    lo = clock["arm_clock_ns"]
    end = lo + round(target_duration*1e9)
    from round11_dual_clock import ClockPairs, registered_cutoff

    if row.get('round') in (18,19,20,21,22):
        from round18_cutoff import registered_cutoff
    cutoff = registered_cutoff(clock,target_duration)
    try:
        centered_clock = ClockPairs.load(timing / "clock_pairs.csv").interval(lo, end)
    except ValueError as error:
        centered_clock = dict(paired_rtf=None, evidence=str(error))
    contact = directory.parent / "contacts"
    msg, schema = contacts_reader(contact)
    physical = score_contacts(root, contact, tag, msg, schema, interval_ns=(lo, end))
    save(contact / tag / "window.json", physical)
    ids = (
        load(timing / "active_nodes.json")
        if (timing / "active_nodes.json").is_file()
        else {}
    )
    reason = []
    if not clock["renderer_matches"]:
        reason.append("renderer_not_nvidia")
    if clock["elapsed_sim_s"] < target_duration or clock["completion_clock_ns"] < end:
        reason.append("truncated_sim_time")
    if cutoff is None:
        reason.append("missing_exact_cutoff_bounds")
    if clock["rtf"] < 0.9 or cutoff and cutoff["rtf_interval"][0] < .9:
        reason.append("low_rtf")
    if not physical["whole_window_source_verified"] or physical["missing_ticks"]:
        reason.append("incomplete_physics_contact_capture")
    comp = load(folder / "comparison.json")
    if (str(comp["case"]), comp["seed"], full["configuration"]) != (
        row["case"],
        row["seed"],
        row["scene"],
    ):
        raise ValueError("Wrong actual case, seed or world")
    audited = (
        "confidence_map_node",
        "trajectory_vbc_selector_node",
        "local_sparse_scp_planner_node",
    )
    wanted = str(row["known_ground"]).lower()
    for node in audited:
        obs = ids.get("nodes", {}).get("/" + node, {})
        if not obs:
            reason.append("absent_process_environment_" + node)
            continue
        env = obs["environment"]
        if any(env.get(k) != wanted for k in GROUND_FLAGS) or any(
            env.get(k) != "true"
            for k in ("CARE_HOLD_TIMELINE", "CARE_SIM_CLOCK_DEADLINES")
        ):
            reason.append("stage_controls_mismatch_" + node)
        if any((k in env) != row["known_ground"] for k in GROUND_PATHS):
            reason.append("ground_surface_presence_" + node)
        if row["known_ground"] and any(
            obs["file_sha256"].get(k)
            != digest(folder / "baseline/fixed/runtime" / GROUND_FILE)
            for k in GROUND_PATHS
        ):
            reason.append("different_registered_ground_" + node)
    c5_applied = None
    if row["stage"] == "c5":
        c5_applied = c5_receipt(root, folder, ids, row)
        reason.extend(c5_applied["errors"])
    calibrated = row["pipeline"] not in ("phase_e", "611") and not (
        row.get('round')==15 and row.get('diagnostic') and 'S' in row.get('restore_groups',[]))
    if calibrated:
        verify_calibration_controller(full)
    commands = ids.get("controller_transport", {}).get("subscribers", {})
    channel = "/care_arm/arm_group_velocity_controller/" + (
        "command_stamped" if calibrated else "command"
    )
    if "/gazebo" not in commands.get(channel, []):
        reason.append("missing_actual_controller_receiver")
    if not window.get("arm_token"):
        reason.append("missing_physical_arm")
    recorded_mode = load(folder / "registered_effective_controls.json")["environment"][
        "CARE_ROUND11_PHASE_SCOPE"
    ]
    (archive,) = (folder / "baseline/fixed/runtime").glob("*live_" + tag + ".zip")
    with ZipFile(archive) as z:
        active_counts = sorted(
            {
                int(n)
                for n in re.findall(
                    rb"INITIAL TRUSTED-FREE REGION LOCKED:[^\n]*?updated_cells=(\d+)",
                    z.read("logs/controlled.log"),
                )
            }
        )
    n_wanted = len(load(Path(row["matched_prior_file"]))["cells"]) if row.get("round") in (20,21) and row.get("matched_prior_file") else 291 if recorded_mode == "common_291" else 1227
    if active_counts != [n_wanted]:
        reason.append("different_native_locked_prior")
    ray_topic = ids.get("parameters", {}).get(
        "/confidence_map_node/confidence_map/ray_observation_topic"
    )
    expected_topic = "/care_planner/perception/" + (
        "valid_interval_tof_rays"
        if recorded_mode in ("common_291","round12_1227_postarm")
        else "tof_ray_observations"
    )
    if ray_topic != expected_topic:
        reason.append("different_native_mapper_ray_source")
    cold = []
    if recorded_mode in ("common_291","round12_1227_postarm"):
        trace = (
            folder
            / "baseline/fixed/runtime/outputs/cdf_model_ab"
            / (tag + "_sensor_gate.jsonl")
        )
        gate = (
            [json.loads(x) for x in trace.read_text().splitlines()]
            if trace.is_file()
            else []
        )
        cold = [x["state"] for x in gate if x["event"] == "armed_bounded_initial_prior"]
        if (
            len(cold) != 1
            or cold[0]["prearm_free_cells"] != n_wanted
            or cold[0]["prearm_out_of_envelope_cells"]
            or cold[0]["prearm_occupied_cells"]
        ):
            reason.append("wrong_initial_observation_prior")
    return dict(
        tag=tag,
        valid=not reason,
        armed=True,
        reason="complete" if not reason else ",".join(reason),
        case=row["case"],
        scene=row["scene"],
        seed=row["seed"],
        group=row["group"],
        repeat=row["repeat"],
        strict_success=data.get("strict_success"),
        task_success=data.get("task_success"),
        final_position_error_m=data.get("final_position_error_m"),
        final_orientation_error_rad=data.get("final_orientation_error_rad"),
        first_qualified_pose_ros_ns=window.get("first_qualified_pose_ros_ns"),
        first_confirmed_terminal_rest_ros_ns=window.get(
            "first_confirmed_terminal_rest_ros_ns"
        ),
        elapsed_sim_s=clock["elapsed_sim_s"],
        elapsed_wall_s=clock["elapsed_wall_s"],
        rtf=clock["rtf"],
        clock_samples=clock["clock_pairs"],
        registered_duration_clock_pairs=centered_clock,
        physical_clock_cutoff=cutoff,
        archive_sha256=data["archive_sha256"],
        controller_channel=channel,
        physics_ticks=physical["observed_ticks"],
        expected_physics_ticks=physical["expected_ticks"],
        moving_contact_frames=physical["moving_robot_contact_frames"],
        physics_sha256=digest(contact / tag / "window.json"),
        effective_input_sha256=digest(folder / "registered_effective_controls.json"),
        actual_process_evidence_sha256=digest(timing / "active_nodes.json")
        if ids
        else None,
        initial_prior_records=cold,
        recorded_source_mode=recorded_mode,
        native_locked_prior_cells=active_counts,
        actual_mapper_ray_topic=ray_topic,
        c5_actual_controls=c5_applied,
    )


def c5_receipt(root, folder, ids, row):
    desired = c5_flags(root)
    build = load(native_manifest(root / STUDY / ("612_round"+str(row.get("round",11))), row))
    runtime = folder / "baseline/fixed/runtime"
    return review_processes(ids, runtime, desired, build)


def run(root, row_args, prepare=False, *, study_number=11):
    directory, pr, row = registration(root, *row_args, study_number=study_number)
    stem = tag_for(row, 1)
    history = directory / "attempts" / (stem + ".json")
    attempts = load(history) if history.is_file() else []
    if attempts and attempts[-1]["valid"]:
        return attempts[-1]
    tag = tag_for(row, len(attempts) + 1)
    settings = {} if prepare else gates(root, row)
    folder, cmd, env = arguments(
        root, directory, pr, row, tag, renderer_settings=settings.get("launch_env")
    )
    if prepare:
        return dict(tag=tag, row=row, argv=cmd, environment=env, host_started=False)
    native = load(Path(env["CARE_ROUND11_NATIVE_BUILD"]))
    if (
        not native["changed_sources"]
        or not Path(cmd[cmd.index("--native") + 1]).is_file()
    ):
        raise ValueError(
            "Missing compiled historical native with verified A6/C1 instrumentation"
        )
    if folder.exists():
        cleanup = folder / "supervisor.cleanup.json"
        if not cleanup.is_file() or load(cleanup)["remaining"]:
            raise ValueError(
                "A prior attempt is still active or unarchived; inspect its supervisor before using this ID"
            )
        scored = trial_score(root, directory, row, tag)
        scored.update(registered=row, restored_after_supervisor_cleanup=True)
        attempts.append(scored)
        save(history, attempts)
        return scored
    save(
        directory / "inputs" / (tag + "_actual_launch.json"),
        dict(
            argv=cmd,
            environment=env,
            source_artifacts=digest(Path(env["CARE_ROUND11_NATIVE_BUILD"])),
            A_gate_sha256=digest(root / STUDY / "612_round11/a/gate.json"),
        ),
    )
    log = directory / "logs" / (tag + ".log")
    log.parent.mkdir(exist_ok=True)
    with log.open("x") as f:
        rc = subprocess.run(
            cmd, cwd=root, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env}
        ).returncode
    scored = trial_score(root, directory, row, tag)
    scored.update(runner_status=rc, registered=row, log=str(log))
    attempts.append(scored)
    save(history, attempts)
    return scored


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", choices=("b", "c5"), default="b")
    p.add_argument("--group", required=True)
    p.add_argument("--case", default="014")
    p.add_argument("--scene", default="baseline")
    p.add_argument("--repeat", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            run(
                a.workspace.resolve(),
                (a.stage, a.group, a.case, a.scene, a.repeat),
                a.prepare_only,
            ),
            indent=2,
        )
    )
