"""Repeat the two original 611 case014 windows in private, same-seed deployments."""

import argparse
import fcntl
import os
import shutil
import shlex
import sys
from pathlib import Path


UNIFIED_STAGES = ("unified_margin","oracle_step")
ROUND6_STAGES = ("final_recovery","speed_margin","stop_recovery","speed_viewpoint_target","final_owner_return", *UNIFIED_STAGES)
SPEED_STAGES = ("speed_margin","stop_recovery","speed_viewpoint_target","final_owner_return")
VIEW_STAGES = ("viewpoint_target","viewpoint","speed_viewpoint_target","oracle_step")
TRACKING_STAGES = ("tracking_margin","viewpoint_target","viewpoint",*ROUND6_STAGES)
ROUND3_STAGES = ("measure", "measure_first", "contract", "budget", "snapshot", "slow_measure",
                 "chain_target", "chain",*TRACKING_STAGES)


def round3_switches(stage):
    if stage not in ROUND3_STAGES:
        raise ValueError("Unknown round-three stage: " + stage)
    unified = stage in UNIFIED_STAGES
    oracle = stage == "oracle_step"
    chain = stage in ("chain_target", "chain")
    directed = stage == "chain_target"
    round6, speed, fix = stage in ROUND6_STAGES, stage in SPEED_STAGES, stage=="stop_recovery"
    returned_owner = stage=="final_owner_return"
    tracking = stage in TRACKING_STAGES
    viewpoint = stage in VIEW_STAGES
    slow_measure = stage == "slow_measure" or chain or tracking
    if slow_measure:
        stage = "snapshot"
    switches = {
        "CARE_LIVENESS_DIAGNOSTICS": True,
        "CARE_GRANT_PHASE_TIMING": True,
        "CARE_STATE_EVIDENCE_DIAGNOSTICS": True,
        "CARE_REPLACEMENT_DEDICATED_TICK": True,
        "CARE_REPLACEMENT_GRANT_DISPATCH": stage != "measure_first",
        "CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT": stage
        in ("contract", "budget", "snapshot"),
        "CARE_REPLACEMENT_BUDGET_V3": stage in ("budget", "snapshot"),
        "CARE_REPLACEMENT_SNAPSHOT_COMPUTE": stage == "snapshot",
        "CARE_REPLACEMENT_BUDGET_EVIDENCE_BONUS": False,
    }
    if slow_measure:
        switches["CARE_SLOW_MOTION_DIAGNOSTICS"] = True
    if tracking:
        switches["CARE_TRACKING_SAFETY_MARGIN"] = True
    if round6:
        switches["CARE_FINAL_FAILURE_RECOVERY"] = True
    if speed:
        switches["CARE_SPEED_SCHEDULED_MARGIN"] = True
        switches["CARE_TRACKING_INPUT_TRACE"] = True
    if unified:
        switches.update(CARE_UNIFIED_MARGIN=True, CARE_FINAL_FAILURE_OBSERVATION_OVERLAP=True,
                        CARE_TRACKING_INPUT_TRACE=True, CARE_STOP_SWEEP_REFINEMENT=False,
                        CARE_SPEED_SCHEDULED_MARGIN=False)
    if fix:
        switches["CARE_STOP_SWEEP_REFINEMENT"] = True
    if returned_owner:
        switches["CARE_FINAL_FAILURE_OWNER_RETURN"] = True
    if viewpoint:
        switches["CARE_VIEWPOINT_GOAL"] = True
    if oracle:
        switches["CARE_ORACLE_STEP"] = True
    if chain:
        switches["CARE_LOCAL_OBSERVATION_CHAIN"] = True
    environment = {name: str(enabled).lower() for name, enabled in switches.items()}
    if directed:
        environment["CARE_LOCAL_OBSERVATION_CHAIN_CELL"] = "17,20,11"
    return environment


def record_chain_packets(script, viewpoint=False, tracking_input=False):
    """Include the gate's original payload alongside its source/TF provenance in the same bag."""
    anchor = " /care_planner/perception/tof_ray_observations/source_provenance "
    topic = " /care_planner/perception/task_tof_ray_observations "
    lines = script.splitlines(keepends=True)
    indices = [i for i, line in enumerate(lines) if "exec rosbag record " in line
               and "geometry_observations.bag" in line and anchor in line]
    if len(indices) != 1:
        raise ValueError("Cannot identify the original geometry recorder")
    i = indices[0]
    if topic not in lines[i]:
        lines[i] = lines[i].replace(anchor, topic + anchor.lstrip(), 1)
    if viewpoint:
        events=" /care_planner/viewpoint/frontiers /care_planner/viewpoint/request /care_planner/viewpoint/event /care_planner/viewpoint/map_update"
        lines[i]=lines[i].replace(topic,topic.rstrip()+events+" ",1)
    if tracking_input:
        lines[i]=lines[i].replace(topic,topic.rstrip()+" /care_planner/confidence_map/tracking_evidence ",1)
    return "".join(lines)


def checked_snapshot(source_tree, native, digest):
    import json

    if source_tree is None or native is None:
        raise ValueError(
            "Provide the frozen round-three source tree and compiled planner"
        )
    manifest = json.loads((source_tree / "round3_sources.json").read_bytes())
    if digest(native) != manifest["native_sha256"]:
        raise ValueError("Planner executable differs from the frozen cohort")
    for rel, expected in manifest["files"].items():
        if digest(source_tree / rel) != expected:
            raise ValueError("Frozen source differs from the cohort: " + rel)
    return manifest


def verify_calibration_controller(receipt):
    """Verify pre-goal application as well as receiver-side transport identity."""
    ready = receipt["result"]["benchmark_window"]["actuator_readiness"]
    topic = "/care_arm/arm_group_velocity_controller/command_stamped"
    if not ready["ready"] or not any(
        item["topic"] == topic and item["sender"] == "/joint_velocity_rate_limiter"
        and item["receiver"] == "/gazebo" and item["received_messages"] > 0
        for item in ready["receiver_counts"]
    ):
        raise ValueError("Task and calibration used different actuator receivers")
    app = ready.get("controller_application", {})
    clock = app.get("check_ros_ns", 0)
    stamp = app.get("stamp_ns", 0)
    cmd = app.get("command_stamp_ns", 0)
    if (app.get("ready") is not True or app.get("mode") != 1 or app.get("clock_fault") is not False
            or app.get("topic") != topic.rsplit("/", 1)[0] + "/state" or app.get("caller") != "/gazebo"
            or app.get("wire_type") != "care_velocity_controller/CommandStatus"
            or not (0 < cmd <= stamp <= clock and clock - cmd <= 100000000)
            or not (0 <= app.get("applied_max_rad_s", float("inf")) <= 1e-12)
            or not (0 <= app.get("measured_max_rad_s", float("inf")) <= 1e-6)):
        raise ValueError("Missing fresh pre-goal native TRACKING zero application")


def install_calibration_controller(workspace, runtime, envelope, digest):
    from tracking_deployment import private_directory
    import json
    identity = json.loads(envelope.read_bytes())["calibration_control_identity"]
    for rel, key in (
        ("src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py", "limiter_sha256"),
        ("src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml", "tracking_config_sha256"),
        ("src/arm_description/config/controllers_watchdog.yaml", "controller_config_sha256"),
    ):
        if digest(runtime / rel) != identity[key]:
            raise ValueError("G1 deployment input differs: " + rel)
    so = "libcare_velocity_controller.so"
    library = workspace / "devel/lib" / so
    expected = identity["controller_so_sha256"]
    if digest(library) != expected:
        raise ValueError("Calibrated Gazebo controller binary differs")
    paths = []
    for directory in ("devel/lib", "devel/.private/care_velocity_controller/lib"):
        dest = runtime / directory / so
        private_directory(dest.parent, runtime / "devel")
        tmp = dest.with_suffix(".installing")
        shutil.copy2(library, tmp)
        os.replace(tmp, dest)
        paths.append(dest.relative_to(runtime))
    return paths, expected


def record_controller_identity(script, expected):
    anchor = "print('[READY] stamped command watchdog is the running actuator controller')"
    if script.count(anchor) != 1 or len(expected) != 64:
        raise ValueError("Missing original controller-manager readiness check")
    proof = """import hashlib, pathlib, rosgraph, xmlrpc.client
uri = rosgraph.Master(rospy.get_name()).lookupNode('/gazebo')
code, _, pid = xmlrpc.client.ServerProxy(uri).getPid('/careplanner_watchdog_controller_ready')
assert code == 1
files = {line.split()[-1] for line in pathlib.Path('/proc/{}/maps'.format(pid)).read_text().splitlines()
         if line.endswith('/libcare_velocity_controller.so')}
assert len(files) == 1, files
loaded = hashlib.sha256(pathlib.Path(files.pop()).read_bytes()).hexdigest()
assert loaded == EXPECTED_SO, loaded
print('[G1_CONTROLLER] loaded_sha256=' + loaded)
"""
    selection = 'ACTUATOR_COMMAND_WATCHDOG="${ACTUATOR_COMMAND_WATCHDOG:-false}"'
    if script.count(selection) != 1:
        raise ValueError("Missing archived actuator selection")
    # The archived batch passes CARE_* to its child and drops the historical
    # actuator variable. This private smoke script belongs to this matched run.
    script = script.replace(selection, "ACTUATOR_COMMAND_WATCHDOG=true")
    return script.replace(anchor, proof.replace("EXPECTED_SO", repr(expected)) + anchor)


def refresh_registered_paths(deployment,workspace,runtime,changed,digest):
    """Pin both original-template and already-private manifest rows to the newly installed bytes."""
    base=Path("outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime")
    current=runtime.relative_to(workspace)
    changed=set(map(Path,changed))
    for group in ("files","entry_files","binaries"):
        for item in deployment.get(group,[]):
            if not isinstance(item,dict) or "path" not in item:
                continue
            path=Path(item["path"])
            if path.is_absolute():
                try: path=path.relative_to(workspace)
                except ValueError: continue
            parent=next((b for b in (current,base) if b in path.parents),None)
            marker='/baseline/fixed/runtime/'
            if parent is None:
                # The original frozen manifest also names the older full-run
                # template. Only explicitly installed changed files are rebound.
                if not str(path).startswith('outputs/r1_unknown_full_') or marker not in str(path):continue
                rel=Path(str(path).split(marker,1)[1])
            else:rel=path.relative_to(parent)
            if rel in changed:
                item.update(path=str(current / rel),sha256=digest(runtime / rel))


def run(workspace, tag, scene, stage, native, source_tree=None, safety_native=None, tracking_envelope=None,
        speed_envelope=None, braking_response=None, unified_envelope=None):
    lock_dir = workspace / ".runtime_tmp"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / (tag + ".run.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_window(workspace, tag, scene, stage, native, source_tree, safety_native,
                          tracking_envelope, speed_envelope, braking_response, unified_envelope)


def run_window(workspace, tag, scene, stage, native, source_tree=None, safety_native=None, tracking_envelope=None,
               speed_envelope=None, braking_response=None, unified_envelope=None):
    study = workspace / "experiments/unknown_task_lookahead_20261117"
    sys.path[:0] = [str(study / "revisions/terminal_brake_followup"), str(study)]
    from run_empty_scene_control import prepare_control
    from run_realtime_timing_diagnostic import digest, launch_diagnostic, read, save

    folder = workspace / ".runtime_tmp" / tag
    registered = None
    if os.getenv("CARE_ROUND11_TRIAL_FILE"):
        from round11_runtime import trial
        registered = trial(workspace, tag)
    changes = {
        "CARE_HANDOFF_TIMING": "false" if stage == "baseline" else "true",
        "CARE_REPLACEMENT_DEDICATED_TICK": "true"
        if stage in ("p1a", "dispatch")
        else "false",
        "CARE_REPLACEMENT_GRANT_DISPATCH": "true" if stage == "dispatch" else "false",
    }
    calibrated_controller = os.getenv("CARE_CALIBRATION_CONTROLLER") == "true"
    record_world = os.getenv("CARE_FULL_WORLD_CONTACTS") == "true"
    contact_metadata = None
    if record_world:
        contact_dir = Path(os.environ["CARE_WORLD_CONTACT_ROOT"]).resolve() / tag / "attempt_1"
        changes.update(CARE_FULL_WORLD_CONTACTS="true", CARE_WORLD_CONTACT_DIRECTORY=str(contact_dir))
    if calibrated_controller:
        changes["CARE_CALIBRATION_CONTROLLER"] = "true"
        changes["ACTUATOR_COMMAND_WATCHDOG"] = "true"
    round3 = stage in ROUND3_STAGES
    snapshot = None
    if round3:
        snapshot = checked_snapshot(source_tree, native, digest)
        changes.update(round3_switches(stage))
    tracking=stage in TRACKING_STAGES
    speed=stage in SPEED_STAGES
    unified=stage in UNIFIED_STAGES
    if unified:
        from unified_margin import runtime_table
        unified_envelope=runtime_table(unified_envelope)
        print("[BRAKE_TABLE] sha256="+digest(unified_envelope)+" old_table_diagnostic="+os.environ.get("CARE_DIAG_OLD_BRAKE_TABLE","false"),flush=True)
        if not calibrated_controller or not unified_envelope or not unified_envelope.is_file():
            raise ValueError("G2 requires the G1 controller and its frozen envelope")
        if digest(unified_envelope)!=digest(Path(os.environ["CARE_CALIBRATION_CONTROLLER_RECORD"])):
            raise ValueError("G1 control and geometry records must refer to the same calibration")
        changes.update(CARE_UNKNOWN_HARD_FLOOR_M="0.005",
            CARE_BRAKE_START_ENVELOPE_FILE=str(folder/"baseline/fixed/runtime/brake_start_envelope.json"),
            CARE_UNIFIED_COLLISION_URDF=str(folder/"baseline/fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf"))
        if os.getenv("CARE_MONITOR_DUPLICATE_REPLAN") == "true":
            changes["CARE_MONITOR_DUPLICATE_REPLAN"] = "true"
        for switch in ("CARE_REPLAN_LADDER", "CARE_LIVENESS_WATCHDOG", "CARE_SPEED_CAP_FROM_ENVELOPE"):
            if os.getenv(switch) == "true":
                changes[switch] = "true"
    certified = unified and os.getenv("CARE_CERTIFIED_PATH_EXEC") == "true"
    phased = certified and os.getenv("CARE_PHASE_ENVELOPE") == "true"
    if certified:
        changes.update(CARE_CERTIFIED_PATH_EXEC="true",
             CARE_CERTIFIED_SRV_ROOT=str(folder/"baseline/fixed/runtime/certified_python"),
             CARE_CERTIFIED_GEOMETRY_ROOT=str(folder/"baseline/fixed/runtime/experiments/online_handoff_612"))
    if certified and os.getenv("CARE_CERTIFIED_SPEED_PROFILE") == "true":
        if phased:
            raise ValueError("Round-nine profiling requires the approved G2 table")
        changes.update(CARE_CERTIFIED_SPEED_PROFILE="true",
            CARE_CERTIFIED_REFERENCE_LIBRARY=str(folder/"baseline/fixed/runtime/libcare_certified_reference.so"))
    if phased:
        phase_table = Path(os.environ["CARE_PHASE_ENVELOPE_FILE"])
        if digest(phase_table) != os.environ["CARE_PHASE_ENVELOPE_SHA256"]:
            raise ValueError("Directed phase calibration differs from the validated table")
        changes.update(CARE_PHASE_ENVELOPE="true",
             CARE_PHASE_ENVELOPE_FILE=str(folder/"baseline/fixed/runtime/phase_envelope.json"))
    if stage == "oracle_step":
        spec = Path(os.environ["CARE_ORACLE_STEP_FILE"])
        spec_sha = os.environ["CARE_ORACLE_STEP_SHA256"]
        if digest(spec) != spec_sha:
            raise ValueError("Directed test input differs from the selected G4 step")
        changes.update(CARE_ORACLE_STEP_FILE=str(folder/"baseline/fixed/runtime/oracle_step.json"),
                       CARE_ORACLE_STEP_SHA256=spec_sha)
        if os.getenv("CARE_ORACLE_READY_START") == "true":
            changes["CARE_ORACLE_READY_START"] = "true"
    if tracking:
        if not safety_native or not tracking_envelope:
            raise ValueError("E1 requires compiled safety nodes and a calibration record")
        changes["CARE_TRACKING_ENVELOPE_FILE"]=str(folder/"baseline/fixed/runtime/tracking_envelope.json")
        if speed:
            if not speed_envelope or not speed_envelope.is_file(): raise ValueError("F2 requires a frozen speed schedule")
            changes["CARE_SPEED_ENVELOPE_FILE"]=str(folder/"baseline/fixed/runtime/tracking_speed_envelope.json")
            changes["CARE_SPEED_KINEMATIC_URDF"]=str(folder/"baseline/fixed/runtime/src/arm_description/urdf/Arm.urdf")
        if stage == "stop_recovery":
            if not braking_response or not braking_response.is_file():
                raise ValueError("F3 requires a frozen measured braking response")
            changes["CARE_BRAKING_RESPONSE_FILE"]=str(folder/"baseline/fixed/runtime/braking_response.json")
        if stage in ("viewpoint_target","speed_viewpoint_target"):
            if speed: changes["CARE_VIEWPOINT_REPLAY_INPUTS"]="true"
            if not os.environ.get("CARE_VIEWPOINT_TARGET_CELL"):
                raise ValueError("Directed E4 requires a measured frontier cell")
            changes["CARE_VIEWPOINT_TARGET_CELL"]=os.environ["CARE_VIEWPOINT_TARGET_CELL"]
    receipt = folder / "baseline/runs" / (tag + ".json")
    if receipt.is_file():
        prior = read(receipt)
        if (
            prior.get("status") == "COMPLETE"
            and prior.get("configuration")
            == ("baseline" if scene == "empty" else "height_clutter")
            and all(
                prior.get("actual_environment", {}).get(key, "false") == value
                for key, value in changes.items() if key != "ACTUATOR_COMMAND_WATCHDOG"
            )
        ):
            if round3:
                installed = read(folder / "deployment.json")["handoff_612_changes"]
                for relative, expected in snapshot["files"].items():
                    if installed.get(relative) != expected:
                        raise ValueError(
                            "Existing window used different source: " + relative
                        )
                from private_runtime import NATIVE

                if (
                    installed.get("devel/lib/egocentric_arm_planner/" + NATIVE)
                    != snapshot["native_sha256"]
                ):
                    raise ValueError(
                        "Existing window used a different planner executable"
                    )
            if tracking:
                if braking_response and digest(Path(changes["CARE_BRAKING_RESPONSE_FILE"]))!=digest(braking_response):
                    raise ValueError("Different physical braking response in existing window")
                if speed and digest(Path(changes["CARE_SPEED_ENVELOPE_FILE"]))!=digest(speed_envelope):
                    raise ValueError("Different F2 calibration in existing window")
                if digest(Path(changes["CARE_TRACKING_ENVELOPE_FILE"]))!=digest(tracking_envelope):
                    raise ValueError("Different E1 calibration in existing window")
                expected=read(safety_native/"build.json")["binaries"]
                for name,value in expected.items():
                    pkg="egocentric_arm_planner" if name=="trajectory_execution_manager_node" else "care_confidence_map"
                    if installed.get("devel/lib/"+pkg+"/"+name)!=value:
                        raise ValueError("Existing E1 executable differs: "+name)
            if unified and digest(unified_envelope)!=digest(Path(changes["CARE_BRAKE_START_ENVELOPE_FILE"])):
                raise ValueError("Existing window used a different unified margin")
            if phased and digest(phase_table)!=digest(Path(changes["CARE_PHASE_ENVELOPE_FILE"])):
                raise ValueError("Existing window used a different validated phase table")
            if calibrated_controller:
                verify_calibration_controller(prior)
            return receipt
        raise ValueError(
            "This tag already belongs to a different or unfinished window: " + tag
        )
    manifest_path = folder / "control_manifest.json"
    if not manifest_path.exists():
        folder, _ = prepare_control(611, tag)
    manifest = read(manifest_path)
    window = dict(
        manifest["original"],
        tag=tag,
        configuration="baseline" if scene == "empty" else "height_clutter",
    )
    runtime = folder / "baseline/fixed/runtime"
    for path, expected in manifest["native_and_online_sources"].items():
        if digest(runtime / path) != expected:
            raise ValueError("611 source mismatch: " + path)
    if registered:
        from round11_runtime import install_registration
        changes.update(install_registration(workspace, folder, window, registered))
    protocol = read(folder / "protocol.json")
    protocol["windows"] = [window]
    save(folder / "protocol.json", protocol)
    deployment = read(folder / "deployment.json")
    deployment["benchmark_protocol_sha256"] = digest(folder / "protocol.json")
    save(folder / "deployment.json", deployment)
    actual_world = Path(
        read(runtime.parent / "scenes.json")["configurations"][window["configuration"]][
            "world"
        ]
    )
    save(
        folder / "comparison.json",
        dict(
            reference_tag=manifest["original"]["tag"],
            case=window["case"],
            scene=scene,
            seed=window["seed"],
            world_sha256=digest(actual_world),
            reference_sources=manifest["native_and_online_sources"],
        ),
    )
    if stage in ("p0", "p1a", "dispatch") or round3:
        from private_runtime import install, SOURCES, NATIVE

        if native is None or not native.is_file():
            raise ValueError("Provide the compiled 612 planner binary for P0")
        checkout = (
            source_tree.resolve()
            if source_tree
            else Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612')
        )
        release_sources = [r for r in SOURCES if (checkout / r).is_file()] if registered else SOURCES
        if registered and registered.get('round')==15 and 'epsilon' in registered.get('restore_groups',[]):
            release_sources=[*release_sources,Path('src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml')]
        install(runtime, checkout, native.resolve(), release_sources)
        binaries = [
            Path(subdir) / entry
            for subdir in [
                "devel/.private/egocentric_arm_planner/lib/egocentric_arm_planner",
                "devel/lib/egocentric_arm_planner",
            ]
            for entry in [NATIVE, "optimized_trajectory_continuity_node.py"]
        ]
        changed = [*release_sources, *binaries, Path("devel/setup.bash")]
        if tracking:
            from tracking_deployment import install_tracking
            tracking_checkout = checkout
            if registered and registered.get("round",11) >= 12:
                record = read(Path(os.environ["CARE_ROUND11_NATIVE_BUILD"]))
                tracking_checkout = Path(record["tracking_base_tree"])
            changed.extend(install_tracking(runtime,tracking_checkout,safety_native,tracking_envelope,digest))
            if unified:
                rel=Path("brake_start_envelope.json")
                shutil.copy2(unified_envelope,runtime/rel)
                changed.append(rel)
            if phased:
                rel=Path("phase_envelope.json")
                shutil.copy2(phase_table,runtime/rel)
                changed.append(rel)
            if speed:
                rel=Path("tracking_speed_envelope.json")
                shutil.copy2(speed_envelope,runtime/rel)
                changed.append(rel)
            if stage == "stop_recovery":
                rel=Path("braking_response.json")
                shutil.copy2(braking_response,runtime/rel)
                changed.append(rel)
            # The fixed launcher already requires this exact node before arming.
            # Query the master and the node directly inside its original 3 s limit.
            entry=Path("scripts/wait_required_ros_node.py")
            check=Path(__file__).with_name("check_live_ros_node.py")
            dest=runtime/entry;temporary=dest.with_suffix(".live")
            shutil.copyfile(check,temporary);shutil.copymode(dest,temporary);os.replace(temporary,dest)
            changed.append(entry)
            deployment["startup_node_check"]=dict(file=str(entry),sha256=digest(check))
        if stage == "oracle_step":
            rel=Path("oracle_step.json")
            shutil.copy2(spec,runtime/rel)
            changed.append(rel)
        if calibrated_controller:
            envelope = Path(os.environ["CARE_CALIBRATION_CONTROLLER_RECORD"])
            controller_paths, controller_sha = install_calibration_controller(workspace, runtime, envelope, digest)
            changed.extend(controller_paths)
            rel=Path("scripts/phase_e_actuator_readiness.py")
            src=Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612')/rel
            tmp=(runtime/rel).with_suffix(".matched")
            shutil.copy2(src,tmp)
            os.replace(tmp,runtime/rel)
            changed.append(rel)
            deployment["calibrated_controller_sha256"] = controller_sha
        if stage in ("chain_target", "chain") or tracking:
            recorder = Path("scripts/run_phase_c4_4_verified_regime_smoke.sh")
            script = runtime / recorder
            original_digest = digest(script)
            temp = script.with_suffix(".with_raw_rays")
            content = record_chain_packets(script.read_text(),stage in VIEW_STAGES,speed or unified)
            if calibrated_controller:
                content = record_controller_identity(content, controller_sha)
                anchor=" /care_planner/confidence_map/tracking_evidence "
                if content.count(anchor)!=1:
                    raise ValueError("Missing calibrated task evidence recorder")
                content=content.replace(anchor,anchor+"/care_planner/execution/start_refused /care_arm/arm_group_velocity_controller/state ")
            if certified:
                anchor=" /care_planner/viewpoint/request "
                if content.count(anchor)!=1:raise ValueError("Missing H3 event recorder")
                content=content.replace(anchor,anchor+"/care_planner/certified_path/events ")
            temp.write_text(content)
            shutil.copymode(script, temp)
            os.replace(temp, script)
            changed.append(recorder)
            deployment["geometry_recorder"] = dict(
                original_sha256=original_digest, with_raw_packets_sha256=digest(script)
            )
        if stage in ("p1a", "dispatch") or round3:
            common = (
                "vbc_blocker_aware_acquisition_impl.py",
                "vbc_multi_deadline_obligation_impl.py",
                "candidate_replacement_runtime.py",
                "replacement_execution_runtime.py",
            )
            extra = [Path("src/care_visibility_cdf/scripts") / name for name in common]
            if round3:
                # The same immutable snapshot supplies both copied sources and the native build.
                extra.extend(Path(p) for p in snapshot["additional_files"])
            for relative in dict.fromkeys(extra):
                dest = runtime / relative
                dest.parent.mkdir(parents=True,exist_ok=True)
                # The frozen launcher starts the R1 Python entry from this private source tree.
                tmp = dest.with_suffix(".new")
                shutil.copy2(checkout / relative, tmp)
                os.replace(tmp, dest)
                if digest(dest) != digest(checkout / relative):
                    raise ValueError("Private runtime source differs: " + str(relative))
                changed.append(relative)
        if certified:
            from install_certified_path import install as install_certified
            changed.extend(install_certified(runtime))
        if stage in VIEW_STAGES:
            # Existing catkin relays contain an absolute path to the frozen 611
            # manager. Route both executable lookups to this specific window.
            name="c4_4_verified_regime_manager_node.py"
            source=runtime/"src/egocentric_arm_planner/scripts"/name
            for directory in ("devel/.private/egocentric_arm_planner/lib/egocentric_arm_planner",
                              "devel/lib/egocentric_arm_planner"):
                entry=runtime/directory/name
                temp=entry.with_suffix(".new")
                temp.write_text("#!/bin/sh\nexec /usr/bin/python3 "+shlex.quote(str(source))+' "$@"\n')
                temp.chmod(0o755)
                os.replace(temp,entry)
                changed.append(Path(directory)/name)
        if registered:
            from round11_runtime import install_science, register_review_client
            report = read(Path(os.environ["CARE_ROUND11_NATIVE_BUILD"]))
            if report["pipeline"] != registered["pipeline"] or Path(report["source_tree"]).resolve() != checkout.resolve():
                raise ValueError("Unregistered scientific executable selection")
            additions, relays = install_science(workspace, runtime, checkout, registered, report)
            changed.extend(additions)
            if registered["stage"] == "c5" or (registered.get('round',0)>=15 and registered['pipeline'] not in ('phase_e','611')):
                register_review_client(deployment, runtime, report)
            deployment["round11_source_lineage"] = dict(
                registered=registered, native_build_sha256=digest(Path(os.environ["CARE_ROUND11_NATIVE_BUILD"])),
                instrumented=report["changed_sources"], actual_python_entry_sources=relays)
        if record_world:
            from install_contact_journal import install as install_contacts
            entry, contact_metadata = install_contacts(
                runtime, os.environ["CARE_WORLD_CONTACT_PLUGIN"], contact_dir, actual_world, tag)
            changed.append(entry)
            deployment["native_physics_contact_source"] = str(contact_metadata)
        base = Path("outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime")
        for group in ("files", "entry_files", "binaries"):
            records = deployment.get(group, [])
            if not isinstance(records, list):
                continue
            for item in records:
                if not isinstance(item, dict) or "path" not in item:
                    continue
                path = Path(item["path"])
                if base not in path.parents:
                    continue
                relative = path.relative_to(base)
                if relative in changed:
                    item.update(
                        path=str((runtime / relative).relative_to(workspace)),
                        sha256=digest(runtime / relative),
                    )
        deployment["handoff_612_changes"] = {
            str(rel): digest(runtime / rel) for rel in changed
        }
        if registered and registered.get('round') in (19,20,21) and registered['pipeline']=='LV2' and changes.get('CARE_DIAG_MODEL_SOURCE_BINDING')=='true':
            if not registered.get('diagnostic'):raise ValueError('Model source binding is diagnostic only')
            rel='src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py'
            expected=report['changed_sources'][rel]
            if digest(runtime/rel)!=expected:raise ValueError('R1 entry does not match registered source')
            deployment['round19_model_source_binding']=dict(previous=deployment['R1_node_sha256'],registered=expected,
                native_manifest_sha256=digest(Path(os.environ['CARE_ROUND11_NATIVE_BUILD'])),weights_modified=False)
            deployment['R1_node_sha256']=expected
        if round3:
            deployment["round3_source_revision"] = snapshot["revision"]
        save(folder / "deployment.json", deployment)
    if os.getenv("CARE_WINDOW_CLOCK") == "sim":
        from round11_window_install import install as install_window_clock
        metrics = Path(os.environ["CARE_WINDOW_CLOCK_DIRECTORY"])
        installed = install_window_clock(
            runtime, Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612'), metrics,
            renderer=os.environ["CARE_RENDERER"],
            enable_rgb=os.getenv("CARE_ENABLE_RGB") == "true",
        )
        changes.update(installed["environment"])
        changes["CARE_RENDERER"] = os.environ["CARE_RENDERER"]
        deployment["round11_window"] = installed["manifest"]
        deployed = deployment.setdefault("handoff_612_changes", {})
        deployed.update({str(p): digest(runtime / p) for p in installed["changed"]})
        refresh_registered_paths(deployment,workspace,runtime,list(changed)+list(installed["changed"]),digest)
        save(folder / "deployment.json", deployment)
    try:
        if os.getenv('CARE_DIAG_REBIND_RETAINED_MANIFEST')=='true':
            if not registered or not registered.get('diagnostic'):
                raise RuntimeError('Historical manifest relocation is diagnostic only')
            from round16_manifest_rebind import rebind
            rebind(workspace,folder/'deployment.json')
        receipt = launch_diagnostic(folder, window, changes)
    finally:
        if contact_metadata is not None:
            from install_contact_journal import close as close_contacts
            close_contacts(contact_metadata)
    if calibrated_controller:
        verify_calibration_controller(read(receipt))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--scene", choices=["clutter", "empty"], required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--stage",
        choices=["baseline", "p0", "p1a", "dispatch", *ROUND3_STAGES],
        default="baseline",
    )
    parser.add_argument("--source-tree", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--safety-native",type=Path)
    parser.add_argument("--tracking-envelope",type=Path)
    parser.add_argument("--speed-envelope",type=Path)
    parser.add_argument("--braking-response",type=Path)
    parser.add_argument("--unified-envelope",type=Path)
    args = parser.parse_args()
    if not args.tag.isalnum() or len(args.tag) > 26:
        parser.error("Use a short alphanumeric ROS run tag.")
    print(
        run(
            args.workspace.resolve(),
            args.tag,
            args.scene,
            args.stage,
            args.native,
            args.source_tree,
            args.safety_native, args.tracking_envelope, args.speed_envelope, args.braking_response, args.unified_envelope,
        ),
        flush=True,
    )
