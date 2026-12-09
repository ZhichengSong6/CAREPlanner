"""Install one registered B comparison into its own verified 611 study harness."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
from xml.etree import ElementTree

from round11_known_ground import patch_gate
from round11_protocol import GROUND_FILE, GROUND_FLAGS, GROUND_PATHS, UNKNOWN, json_file
from round11_sources import EDITABLE
from run_round8_regression import STUDY, digest, immutable, load, save
from tracking_deployment import private_directory


RECORDER = Path("scripts/run_phase_c4_4_verified_regime_smoke.sh")
ENTRY = Path("scripts/run_phase_e_case001_r1_mainline.sh")
GATE = Path("scripts/sensor_only_map_gate.py")
TOPICS = (
    "/care_planner/local_planner/hold_accounting",
    "/care_planner/perception/task_tof_ray_observations",
    "/care_planner/perception/valid_interval_tof_rays",
    "/care_planner/perception/tof_ray_observations/source_provenance",
    "/care_planner/execution/tracker_velocity_desired",
    "/care_arm/arm_group_velocity_controller/command",
    "/care_arm/arm_group_velocity_controller/command_stamped",
    "/care_arm/arm_group_velocity_controller/state",
)
C_TOPICS = (
    "/care_planner/local_planner/request_invariant",
    "/care_planner/local_planner/request_invariant_state",
    "/care_planner/final_gcdf/priority_timing",
)
C_FLAGS = (
    "CARE_REQUEST_INVARIANT", "CARE_GCDF_REVIEW_PRIORITY", "CARE_SOLVER_MARGIN_CONSISTENT",
)

def register_review_client(deployment, runtime, build):
    """Bind the worker client's executable check to the registered C5 native build."""
    name = "cpp_forbidden_voxel_gpu_shadow_node"
    relative = Path("devel/lib/care_collision_cdf") / name
    installed = runtime / relative
    catkin_private = runtime / "devel/.private/care_collision_cdf/lib/care_collision_cdf" / name
    record = build["binaries"][str(relative)]
    expected = record["sha256"]
    if any(digest(p) != expected for p in (Path(record["file"]), installed, catkin_private)):
        raise ValueError("The C5 review client differs from its frozen native build")
    previous = Path(deployment["client_binary"])
    if previous.name != name or digest(previous) != deployment["client_binary_sha256"]:
        raise ValueError("The input review client differs from its deployment identity")
    deployment.update(client_binary=str(installed), client_binary_sha256=expected)


def c5_flags(workspace):
    directory = workspace / STUDY / "612_round11/c"
    record = load(directory / "c5_release.json")
    diagnosis = load(directory / "stage_comparison.json")["formal_B5_margin_activation"]
    choice = diagnosis["margin_is_principal"]
    if record.get("authorized") is not True or not isinstance(choice, bool):
        raise ValueError("C5 has no final B5-based activation decision")
    values = dict(zip(C_FLAGS, ("true", "true", str(choice).lower())))
    if record["environment"] != values:
        raise ValueError("C5 environment differs from its matched B5-based decision")
    return values


def trial(workspace, tag):
    pathname = os.getenv("CARE_ROUND11_TRIAL_FILE")
    if not pathname:
        return None
    declared = load(Path(pathname))
    row = declared["row"]
    study = "viscdf_round28" if row.get("round")==29 else "viscdf_round25" if row.get("round")==25 else "viscdf_round22" if row.get("round")==22 else "612_round"+str(row.get("round",11))
    pr = Path(os.environ.get('CARE_ROUND25_REGISTRATION_FILE',str(workspace / STUDY / study / row.get("series", row["stage"]) / "preregistration.json")))
    if (
        declared["tag"] != tag
        or declared["registration_sha256"] != digest(pr)
        or load(pr)["rows"].count(row) != 1
    ):
        raise ValueError("Missing original registered round-11 participant " + tag)
    return row


def put(runtime, rel, data, mode):
    target = runtime / rel
    private_directory(target.parent, runtime)
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_name(target.name + ".round11-input")
    temp.write_bytes(data)
    temp.chmod(mode & 0o777)
    os.replace(temp, target)


def keep_recording_after_directed_session(body):
    before = "        if directed_window.finished(window) and not scene_guard_abort:\n            break\n"
    if body.count(before) != 1:
        raise ValueError("Cannot identify the directed session completion in the live goal watcher")
    # Let the session retain its own 20 s timeout and send its matching owner
    # end request while the enclosing measured physics interval lasts 60 s.
    after = "        if not window.get('directed_termination'):\n            directed_window.finished(window)\n"
    return body.replace(before, after)


def require_revised_processes_before_arm(body):
    anchor = "            arm_pub = prepare_arm(args.required_recorder"
    if body.count(anchor) != 1:
        raise ValueError("Cannot bind the repaired process identities to the real task arm")
    return body.replace(anchor,
        "            from round11_live_identity import await_c5r_processes\n"
        "            await_c5r_processes(repo, os.environ['CARE_WINDOW_CLOCK_DIRECTORY'],\n"
        "                                os.environ['CARE_ROUND11_NATIVE_BUILD'],\n"
        "                                float(os.environ['CARE_ROUND11_PREARM_WALL_S']))\n" + anchor)


def modern_ground_certificate(workspace, runtime, row):
    if row["group"] not in ("B3", "B6"):
        return None
    directory = workspace / STUDY / "612_round11/b/modern_ground"
    source = directory / "known_ground_geometry.json"
    urdf = runtime / "src/arm_description/urdf/Arm.urdf"
    witness = load(directory / "native_python_probe.json")
    receipt = load(directory / "geometry_receipt.json")
    if (
        digest(source) != receipt["sha256"]
        or receipt["urdf_sha256"] != digest(urdf)
        or witness["sha256"] != receipt["sha256"]
        or witness["both_pass_count"] != witness["poses"]
        or witness["maximum_native_python_difference_m"] > 1e-9
        or len(receipt["bodies"]) != 26
    ):
        raise ValueError("Ground certificate does not match the selected physical collision model")
    return source


def effective_controls(row, runtime, certificate=None, c5_flags=None):
    enabled = row["known_ground"]
    values = dict(
        CARE_HOLD_TIMELINE="true",
        CARE_SIM_CLOCK_DEADLINES="true",
        CARE_GROUND_BACKEND="native",
        CARE_RESEARCH_PROFILE="nominal_plane_point_v1",
        CARE_ROUND11_GROUND_COMPARISON="true",
        CARE_ROUND11_GROUND_SHA256=digest(certificate or runtime / GROUND_FILE),
    )
    values.update({k: str(enabled).lower() for k in GROUND_FLAGS})
    if enabled:
        values.update({k: str(runtime / GROUND_FILE) for k in GROUND_PATHS})
    if row["pipeline"] in ("phase_e", "611"):
        from run_baseline import round3_switches

        values.update({name: "false" for name in round3_switches("unified_margin")})
        values["CARE_HANDOFF_TIMING"] = "false"
    if row["stage"] == "c5":
        if c5_flags is None:
            raise ValueError("The pre-registered C5 controls are missing")
        values.update(c5_flags)
    else:
        values.update(dict.fromkeys(C_FLAGS, "false"))
    return dict(environment=values, remove=[] if enabled else list(GROUND_PATHS))


def source_mode(workspace, row):
    if (row.get('round') in (13,15,22,23,24,25,26,27,28,29,31) or (row.get('round')==19 and row.get('pipeline')=='phase_e')) and row.get('diagnostic_prior'):
        return 'round12_1227_postarm'
    if row.get('cross_current_map'):
        return 'common_291'
    if row.get("round",11) >= 12 and row.get("diagnostic_prior"):
        return "round12_1227_postarm"
    if row["pipeline"] != "phase_e":
        return "common_291"
    p = workspace / STUDY / "612_round11/b/phase_e_scope_decision.json"
    if not p.is_file():
        raise ValueError(
            "No user decision covering the released start map and ray source"
        )
    mode = load(p)["approved_mode"]
    if mode not in ("common_291", "released_1227"):
        raise ValueError("Unrecognized approved phase-E map")
    return mode


def historical_box_scene(original):
    if 'obstacles'in original:
        from scene_schema import validate_world
        return dict(original,**validate_world(original))
    world = Path(original["world"])
    if digest(world) != original["world_sha256"]:
        raise ValueError("Historical development obstacle differs from its registered SDF")
    sdf = ElementTree.parse(world)
    model, = sdf.findall(".//world/model")
    collision, = model.findall("./link/collision")
    box = original["box"]
    pose = [float(x) for x in model.findtext("pose").split()]
    size = [float(x) for x in collision.findtext("geometry/box/size").split()]
    if (pose != box["center_m"] + [0., 0., 0.] or size != box["size_m"] or
            model.findtext("static") != "true" or model.find("link/pose") is not None or
            collision.find("pose") is not None):
        raise ValueError("Historical passive-monitor box and actual physical collision geometry differ")
    # The historical single-box schema and the current multi-shape recorder
    # read these two representations of exactly the same registered body.
    return dict(original, obstacles=[dict(box, name=model.attrib["name"], kind="box", yaw_rad=pose[5])])


def install_registration(workspace, folder, window, row):
    runtime = folder / "baseline/fixed/runtime"
    configurations = runtime.parent / "scenes.json"
    scenes = load(configurations)
    # Use the exact historical 007/detour static box when comparing the known
    # successful task, including its native guard geometry and world bytes.
    if row["scene"] in ("detour_box","nonblocking_box"):
        study = (
            workspace / "outputs/r1_full48_repaired_20261110/baseline/fixed/scenes.json"
        )
        if row.get('round') in (22,23,24,25,26,27,28,29,31) and not study.exists() and not Path(str(study)+'.gz').exists():
            study=workspace/'outputs/r1_full48_preparation_20261109/baseline/fixed/scenes.json'
        original = json_file(study)[0]["configurations"][row["scene"]]
        if row.get('round') in (22,23,24,25,26,27,28,29,31):
            expected={'detour_box':'5f1ee4dd3ffd52ce46699eadd42b1100ff228df88c07d90cd0d6b9849d1421fa',
                      'nonblocking_box':'c422d45bd725c82592bfdc26e6363abb961c5db32fb2b4f4050f5abebaf7c60c'}
            if original['world_sha256']!=expected[row['scene']]:raise RuntimeError('Historical development scene changed')
        scenes["configurations"][row["scene"]] = historical_box_scene(original)
        save(configurations, scenes)
    setup = folder / "baseline/run_full48.py"
    if row["pipeline"] == "phase_e":
        release = workspace / ".runtime_tmp/c621_phasee_release"
        shutil.copy2(release / "run.py", setup)
        shutil.copy2(release / "fixed/run_study.py", runtime.parent / "run_study.py")
        if row.get('round')in(29,31):
            from guard_owner_observation import instrument
            owner=runtime.parent/'run_study.py'
            body=instrument(owner.read_text());temporary=owner.with_suffix('.round26')
            temporary.write_text(body);os.replace(temporary,owner)
        for source in (release / "fixed/runtime/outputs/cdf_model_ab").glob("*.py"):
            shutil.copy2(source, runtime / "outputs/cdf_model_ab" / source.name)
    source = setup.read_text()
    if (
        row["scene"] in ("detour_box","nonblocking_box")
        and ("'"+row["scene"]+"'") not in source.split("--configuration", 1)[1].splitlines()[0]
    ):
        anchor = "'--configuration',choices=['baseline',"
        if source.count(anchor) != 1:
            raise ValueError("Unrecognized configuration registry")
        source = source.replace(anchor, anchor + "'"+row["scene"]+"',", 1)
    certificate = modern_ground_certificate(workspace, runtime, row)
    controls = effective_controls(row, runtime, certificate, c5_flags(workspace) if row["stage"] == "c5" else None)
    mode = source_mode(workspace, row)
    controls["environment"]["CARE_ROUND11_PHASE_SCOPE"] = mode
    if row.get("round",11) >= 12:
        current = workspace / STUDY / "612_round12"
        controls["environment"].update(
            CARE_NO_RETURN_FREE=str(row["no_return"]).lower(),
            CARE_NO_RETURN_INTRINSICS="gazebo_square" if row["no_return"] else "legacy",
            CARE_NO_RETURN_FREE_MAX_DEPTH="0.75",
            CARE_NO_RETURN_OPTICS_RECEIPT=str(current/"a/preflight_clutter/optics_receipt.json"),
        )
        if row.get('cross_current_map'):
            receipt=workspace/STUDY/'612_round13/xf_optics/optics_receipt.json'
            if not receipt.exists():raise ValueError('Frozen camera optics have not been measured')
            controls['environment']['CARE_NO_RETURN_OPTICS_RECEIPT']=str(receipt)
        if row.get("round",11) >= 13:
            controls["environment"].update(CARE_DIAGNOSTIC_RUN=str(row.get('diagnostic',True)).lower(), CARE_ROUTE_DIAGNOSTICS="true",
                CARE_ROUTE_HINTS_ALL_FREE=str(row.get('all_free_hints',False)).lower(),
                CARE_REQUEST_INVARIANT_RECOVERY=str(row.get('request_recovery',False)).lower(), CARE_QP_ITER_FALLBACK="false",
                CARE_DIAGNOSTIC_PREARM_RAYS=str(row.get('prearm_accumulation',False)).lower())
        if row.get('round',0) >= 14:
            controls['environment'].update(CARE_KINEMATIC_FEASIBLE_BOUNDS=str(row.get('kinematic_bounds',False)).lower(),
                CARE_TOF_NEAR_GUARD=str(row.get('near_guard',False)).lower(),
                CARE_TOF_RENDER_NEAR='0.02' if row.get('near_guard',False) else '0.15',
                CARE_MAP_PIPELINE_DIAGNOSTICS=str(row.get('pipeline_trace',False)).lower(),
                CARE_PRIOR_DEPENDENCY_TRACE='false')
            if row.get('near_guard',False):
                controls['environment']['CARE_NO_RETURN_OPTICS_RECEIPT']=str(workspace/STUDY/'612_round14/g/near_fixture/optics_receipt.json')
            if row.get('matched_prior_file'):
                if not row.get('diagnostic',True):raise ValueError('Matched prior filter is diagnostic-only')
                controls['environment']['CARE_DIAGNOSTIC_PRIOR_CELL_FILTER']=row['matched_prior_file']
        if mode == "round12_1227_postarm":
            from round12_runtime import install_diagnostic_prior

            controls["environment"].update(install_diagnostic_prior(workspace, runtime))
    if row.get('round') == 15:
        from round15_runtime import install as install_round15
        install_round15(runtime,configurations,scenes,row,controls)
    if row.get('round') == 16:
        from round16_runtime import install as install_round16
        install_round16(runtime,row,controls)
    if row.get('round') == 17:
        from round17_runtime import install as install_round17
        install_round17(workspace,runtime,row,controls)
    if row.get('round') == 18:
        from round18_runtime import install as install_round18
        install_round18(workspace,runtime,row,controls)
    if row.get('round') == 21:
        from round21_runtime import install as install_round21
        install_round21(workspace,runtime,row,controls)
    if row.get('round') == 20:
        from round20_runtime import install as install_round20
        install_round20(workspace,runtime,row,controls)
    if row.get('round') == 19:
        from round19_runtime import install as install_round19
        install_round19(workspace,runtime,row,controls)
    if row.get('round') in (22,23,24,25,26,27,28,29,31):
        from round22_runtime import install as install_round22
        install_round22(workspace,runtime,row,controls)
    if row["stage"] == "d":
        from round11_directed_build import HANDOFF

        controls["environment"].update(HANDOFF)
    if mode == "released_1227":
        controls["remove"].extend(
            [
                "CARE_SENSOR_ONLY",
                "CARE_SELF_VOLUME_ONLY",
                "CARE_INITIAL_WRIST_CLEARANCE_M",
                "CARE_INITIAL_LINK_CLEARANCE_M",
                "CONFIDENCE_MAP_CONFIG_FILE",
            ]
        )
    controls["environment"]["CARE_SENSOR_GATE_TRACE"] = str(
        runtime / "outputs/cdf_model_ab" / (window["tag"] + "_sensor_gate.jsonl")
    )
    declaration = folder / "registered_effective_controls.json"
    immutable(declaration, controls)
    marker = "        return env\n"
    if source.count(marker) != 1:
        raise ValueError("Ambiguous final child process environment factory")
    src = (
        "        controls = json.loads((O.parent / 'registered_effective_controls.json').read_text())\n"
        "        for name in controls['remove']: env.pop(name, None)\n"
        "        env.update(controls['environment'])\n"
    )
    setup.write_text(source.replace(marker, src + marker))
    window.update(
        configuration=row["scene"],
        case=row["case"],
        seed=row["seed"],
        repeat=row["repeat"],
    )
    return controls["environment"]


def geometry_recording(source, phase, stock, stage, legacy_maps=False):
    if phase:
        # The release had the original full map PointCloud2 recorder. Retain it
        # and add the shared real source gate/ROS-depth adapter from the 611.
        start = stock.index("setsid python3 -B scripts/sensor_only_map_gate.py")
        end = stock.index('REC_NAMES+=("/valid_interval_ray_adapter")', start)
        end = stock.index("\n", end)
        after = 'REC_NAMES+=("/phase_e_record_geometry")\n'
        if source.count(after) != 1 or "scripts/sensor_only_map_gate.py" in source:
            raise ValueError("Unexpected released sensor startup")
        source = source.replace(after, after + stock[start:end] + "\n")
    lines = source.splitlines(keepends=True)
    indices = [
        i
        for i, x in enumerate(lines)
        if "exec rosbag record " in x and "geometry_observations.bag" in x
    ]
    if len(indices) != 1:
        raise ValueError("Cannot identify the real geometry/evidence bag")
    i = indices[0]
    original = lines[i]
    topics = list(TOPICS)
    if legacy_maps:
        topics.append("/care_planner/confidence_map/points")
    if stage == "c5":
        topics.extend(C_TOPICS)
    missing = [t for t in topics if t not in original.split()]
    lines[i] = original.replace(
        " __name:=phase_e_record_geometry",
        " " + " ".join(missing) + " __name:=phase_e_record_geometry",
        1,
    )
    anchor = 'REC_NAMES+=("/phase_e_record_geometry")\n'
    if "".join(lines).count(anchor) != 1:
        raise ValueError("Missing independent recorder process group")
    return "".join(lines).replace(
        anchor,
        anchor
        + 'setsid /usr/bin/python3 -B scripts/round11_live_identity.py --directory "${CARE_WINDOW_CLOCK_DIRECTORY}" '
        '> "${LOG}/round11_live_identity.log" 2>&1 &\nREC_PIDS+=("$!")\n',
    )


def install_science(workspace, runtime, tree, row, native):
    from private_runtime import NATIVE

    recorded = native["pristine_sha256"]
    instrumentation = native["changed_sources"]
    if any(digest(tree / p) != sha for p, sha in instrumentation.items()):
        raise ValueError("Clock or hold probe differs from the compiled deployment")
    old = row["pipeline"] in ("phase_e", "611")
    phase = row["pipeline"] == "phase_e"
    mode = source_mode(workspace, row)
    changes = []
    for p, sha in recorded.items():
        current = digest(tree / p)
        if current != sha and current != instrumentation.get(p):
            raise ValueError("Source lineage changed " + p)
    if row.get("round",11) >= 12:
        for rel in native["round12_perception_sources"]:
            source = tree / rel
            put(runtime, rel, source.read_bytes(), source.stat().st_mode)
            changes.append(Path(rel))
        from round12_runtime import check_finite_routes
        verified = check_finite_routes(runtime)
        save(runtime / "round12_route_guard.json", dict(require_hit=True, files=verified))
        print("[NO_RETURN_FREE] finite route gates verified: " + ", ".join(verified), flush=True)
    if old or (row.get('round')==15 and 'S' in row.get('restore_groups',[])):
        for namespace in ("src", "scripts"):
            for src in (tree / namespace).rglob("*"):
                if (
                    not src.is_file()
                    or src.suffix not in EDITABLE
                    or "__pycache__" in src.parts
                ):
                    continue
                rel = src.relative_to(tree)
                target = runtime / rel
                if not target.is_file() or digest(target) != digest(src):
                    put(runtime, rel, src.read_bytes(), src.stat().st_mode)
                    changes.append(rel)
    if (row.get('round')==16 and row.get('intervention')=='F') or row.get('round') in (17,18) or (row.get('round') in (19,20,21) and not old):
        for rel in native['round16_f_sources']:
            source=tree/rel
            put(runtime,rel,source.read_bytes(),source.stat().st_mode)
            changes.append(Path(rel))
    if phase:
        # The archive's Bash wrapper is invoked under nounset after the
        # launcher removes the inherited Conda environment.
        pack = Path("scripts/run_and_pack_c5_5_vbc_gcdf_regime.sh")
        text = (runtime / pack).read_text()
        unsafe = "(( CONDA_SHLVL > 0 ))"
        if unsafe in text:
            put(runtime,pack,text.replace(unsafe,"(( ${CONDA_SHLVL:-0} > 0 ))").encode(),
                (runtime/pack).stat().st_mode)
            changes.append(pack)
    if row["pipeline"] == "611":
        # P0 added this diagnostics helper before the feature-overlay range.
        # An older, otherwise intact 611 deployment cannot import the 612
        # reviewer when this source is left at its pre-P0 revision.
        rel = Path("src/egocentric_arm_planner/scripts/handoff_schedule.py")
        checkout = Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612')
        source = subprocess.check_output(["git", "show", "b52b998:" + str(rel)], cwd=checkout)
        put(runtime, rel, source, (tree / rel).stat().st_mode)
        changes.append(rel)
    for rel, item in native["binaries"].items():
        path = Path(rel)
        source = Path(item["file"])
        if digest(source) != item["sha256"]:
            raise ValueError("Changed native binary " + source.name)
        targets = [path]
        if len(path.parts) == 4:  # package nodes are found via either catkin prefix
            pkg = path.parts[2]
            targets.append(Path("devel/.private") / pkg / "lib" / pkg / path.name)
        else:
            mappings = {
                "libcare_velocity_controller.so": "care_velocity_controller",
                "libegocentric_arm_planner.so": "egocentric_arm_planner",
            }
            if path.name in mappings:
                targets.append(
                    Path("devel/.private") / mappings[path.name] / "lib" / path.name
                )
        for rel in targets:
            put(runtime, rel, source.read_bytes(), 0o755)
            changes.append(rel)
    setup = Path("devel/setup.bash")
    body = (
        (runtime / setup).read_text()
        + "\nexport LD_LIBRARY_PATH="
        + shlex.quote(str(runtime / "devel/lib"))
        + ':"${LD_LIBRARY_PATH:-}"\n'
    )
    put(runtime, setup, body.encode(), 0o755)
    changes.append(setup)
    if (
        len(
            [p for p in changes if p.parts[:2] == ("devel", "lib") and p.name == NATIVE]
        )
        != 1
    ):
        raise ValueError("Private active native planner was not installed")
    # Catkin-generated script relays use absolute source paths from their
    # original build. Overlays must invoke the registered, per-window scripts.
    paths = {}
    for package in (
        "egocentric_arm_planner",
        "care_visibility_cdf",
        "care_confidence_map",
    ):
        for source in (runtime / "src" / package / "scripts").glob("*.py"):
            if not (runtime / "devel/lib" / package / source.name).is_file():
                continue
            line = (
                "#!/bin/sh\nexec /usr/bin/python3 "
                + shlex.quote(str(source))
                + ' "$@"\n'
            ).encode()
            for rel in [
                Path("devel/lib") / package / source.name,
                Path("devel/.private") / package / "lib" / package / source.name,
            ]:
                put(runtime, rel, line, 0o755)
                changes.append(rel)
            paths[str(source.relative_to(runtime))] = digest(source)
    if row.get('cross_current_map'):
        trace_file=Path('src/care_visibility_cdf/scripts/observation_research_trace.py')
        text=(runtime/trace_file).read_text()
        broken='deadline_monotonic_s=deadline, measured_monotonic_s=now'
        prefix,marker,context=text.partition('def completion_context(')
        if not marker or context.count(broken)!=2:raise ValueError('Unrecognized frozen completion-clock adapter')
        updated=prefix+marker+context.replace(broken,'**clocks')
        put(runtime,trace_file,updated.encode(),(runtime/trace_file).stat().st_mode)
        changes.append(trace_file)
    stock = workspace / UNKNOWN / "baseline/fixed/runtime"
    if phase and mode in ("common_291","round12_1227_postarm"):
        # The original launch always overwrote the source path with its much
        # larger prior. This experiment explicitly registers the common 291-cell
        # cold start; retain the phase-E default when the variable is absent.
        src = (runtime / ENTRY).read_text()
        a = 'export CONFIDENCE_MAP_CONFIG_FILE="${REPO}/src/care_confidence_map/config/confidence_map_static_box_ray.yaml"'
        b = 'export CONFIDENCE_MAP_CONFIG_FILE="${CONFIDENCE_MAP_CONFIG_FILE:-${REPO}/src/care_confidence_map/config/confidence_map_static_box_ray.yaml}"'
        if src.count(a) != 1:
            raise ValueError("Released phase-E prior selection changed")
        put(runtime, ENTRY, src.replace(a, b).encode(), 0o755)
        changes.append(ENTRY)
    gate_source = Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612') / GATE if row.get('prearm_accumulation') else stock / GATE
    gate = patch_gate(gate_source.read_text())
    put(runtime, GATE, gate.encode(), 0o755)
    helper = GATE.with_name("round11_known_ground.py")
    put(runtime, helper, Path(__file__).with_name(helper.name).read_bytes(), 0o644)
    identity = GATE.with_name("round11_live_identity.py")
    put(runtime, identity, Path(__file__).with_name(identity.name).read_bytes(), 0o755)
    changes.extend([GATE, helper, identity])
    recorder = geometry_recording(
        (runtime / RECORDER).read_text(),
        phase and mode in ("common_291","round12_1227_postarm"),
        (stock / RECORDER).read_text(),
        row["stage"],
        legacy_maps=old,
    )
    if row.get('round')==15 or row.get('passive_capture_repair'):
        # Diagnostic audit restorations may use the P0 control stage. Retain
        # the same passive native-map and request observations in that stage.
        lines=recorder.splitlines(keepends=True)
        index,=[i for i,line in enumerate(lines) if 'exec rosbag record ' in line and 'geometry_observations.bag' in line]
        extra=['/care_planner/confidence_map/tracking_evidence',*C_TOPICS]
        if row.get('round')==16 and row.get('intervention')=='F':
            extra.extend(['/care_planner/local_planner/replan_request/invariant','/rosout_agg'])
        if row.get('round') in (17,18,19,20,21,22,23,24,25):
            extra.extend(['/care_planner/local_planner/replan_request/invariant','/rosout_agg',
                '/care_planner/rolling_task/route_proposal','/care_planner/rolling_task/observed_route'])
        if row.get('record_map_points'):extra.append('/care_planner/confidence_map/points')
        if row.get('diagnostic_grid'):extra.extend(['/care_planner/diagnostics/tracking_evidence','/care_planner/diagnostics/tracking_strict_shadow'])
        missing=[topic for topic in extra if topic not in lines[index].split()]
        lines[index]=lines[index].replace(' __name:=phase_e_record_geometry',' '+' '.join(missing)+' __name:=phase_e_record_geometry',1)
        recorder=''.join(lines)
    if row.get('cross_current_map'):
        # The registered evidence gate deliberately forwards no rays before
        # arm. Waiting for nonempty map rays here would deadlock that gate.
        marker='--config "${TOF_FUSION_CONFIG_FILE}" --timeout "${PERCEPTION_READY_TIMEOUT_S}"'
        if recorder.count(marker)!=1:raise ValueError('Unrecognized frozen pre-arm perception check')
        recorder=recorder.replace(marker,marker+' --raw-only')
    if row.get("round",11) >= 12 and row["no_return"]:
        marker = " /care_planner/confidence_map/tracking_evidence "
        if old and marker not in recorder:
            original = " /care_planner/confidence_map/points "
            if recorder.count(original) != 1:
                raise ValueError("Missing frozen complete-map recorder")
            recorder=recorder.replace(original,original+"/care_planner/confidence_map/tracking_evidence ")
        if recorder.count(marker) != 1:
            raise ValueError("Cannot register the strict shadow alongside the native map")
        recorder = recorder.replace(marker, marker + "/care_planner/confidence_map/tracking_strict_shadow ")
    put(runtime, RECORDER, recorder.encode(), 0o755)
    changes.append(RECORDER)
    certificate = modern_ground_certificate(workspace, runtime, row)
    if certificate:
        put(runtime, GROUND_FILE, certificate.read_bytes(), 0o644)
        changes.append(Path(GROUND_FILE))
    if row["stage"] == "d":
        end = Path("scripts/wait_for_phase_d_goal.py")
        body = keep_recording_after_directed_session((runtime / end).read_text())
        put(runtime, end, body.encode(), 0o755)
        changes.append(end)
    if row.get("series") == "c5r" or (row.get("round",11) >= 12 and row["stage"] == "c5"):
        end = Path("scripts/wait_for_phase_d_goal.py")
        body = require_revised_processes_before_arm((runtime / end).read_text())
        put(runtime, end, body.encode(), 0o755)
        changes.append(end)
    if row.get('cross_current_map'):
        end=Path('scripts/wait_for_phase_d_goal.py')
        body=(runtime/end).read_text()
        anchor='            arm_pub = prepare_arm(args.required_recorder'
        if body.count(anchor)!=1:raise ValueError('Ambiguous diagnostic arm hook')
        body=body.replace(anchor,"            from round13_cross_ready import await_cross_perception\n            await_cross_perception()\n"+anchor)
        put(runtime,end,body.encode(),0o755);changes.append(end)
        helper=Path('scripts/round13_cross_ready.py')
        put(runtime,helper,(Path('/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612')/helper).read_bytes(),0o755)
        changes.append(helper)
    if row.get('round') in (22,23,24,25,26,27,28,29,31):
        from round22_runtime import install_goal_observer
        changes.extend(install_goal_observer(runtime,row))
    importer = Path(__file__).with_name("round11_preflight_import.py")
    if row.get('round')==16 and row.get('smoke_sim_s'):
        helper=Path('scripts/wait_for_phase_d_goal.py');text=(runtime/helper).read_text();anchor='    args = ap.parse_args()\n'
        if text.count(anchor)!=1:raise ValueError('Unknown smoke duration hook')
        put(runtime,helper,text.replace(anchor,anchor+'    args.timeout_s = 20.0  # Registered smoke, excluded from task results.\n').encode(),0o755)
        changes.append(helper)
    if row.get('round')==17:
        from round17_runtime import install_goal_observer
        changes.extend(install_goal_observer(runtime,row))
    if row.get('round')==18:
        from round18_runtime import install_goal_observer
        changes.extend(install_goal_observer(runtime,row))
    if row.get('round')==21:
        from round21_runtime import install_goal_observer
        changes.extend(install_goal_observer(runtime,row))
    if row.get('round')==20:
        from round20_runtime import install_goal_observer
        changes.extend(install_goal_observer(runtime,row))
    if row.get('round')==19:
        from round19_runtime import install_goal_observer
        changes.extend(install_goal_observer(runtime,row))
    if row.get('round') in (15,16) and row.get('host_probe'):
        from round15_host_install import install as install_host_probe
        changes.extend(install_host_probe(runtime,row))
    if row.get('round')==25 and row.get('stack')=='Fplus':
        from tb2_runtime import install_actor_runtime
        extra=install_actor_runtime(runtime,row);changes.extend(extra)
        for relative in extra:paths[str(relative)]=digest(runtime/relative)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "PYTHONDONTWRITEBYTECODE":"1"}
    controls = effective_controls(row, runtime, certificate, c5_flags(workspace) if row["stage"] == "c5" else None)
    environment.update(controls["environment"])
    proc = subprocess.run(
        ["bash", "-c", 'source "$1/devel/setup.bash" && exec /usr/bin/python3 -B "$2" "$1"',
         "private-scientific-import", str(runtime), str(importer)],
        check=True, capture_output=True, text=True,
        env=environment,
    )
    import json
    save(runtime.parents[2] / "scientific_import.json", json.loads(proc.stdout.splitlines()[-1]))
    return list(dict.fromkeys(changes)), paths
