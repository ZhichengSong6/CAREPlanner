"""Install generated ROS types without writing to the shared catkin build."""

from pathlib import Path
import os
import shlex
import subprocess

PACKAGE = Path("src/egocentric_arm_planner")
SERVICE = PACKAGE / "srv/CertifyPath.srv"
GEOMETRY = [
    Path("experiments/online_handoff_612") / f
    for f in (
        "oracle_path.py",
        "oracle_ray_model.py",
        "oracle_clearance.cpp",
        "monitor_grid_replay.py",
        "compute_fixed_mount_mask.py",
        "audit_mount_envelope.py",
    )
]
GEOMETRY += [Path("scripts/path_seed_geometry.py")]


def preview_service(launch):
    anchor = (
        '    <param name="anchor_topic" value="$(arg local_scp_body_anchor_topic)" />'
    )
    if launch.count(anchor) != 1:
        raise ValueError("Missing unique production GCDF selector")
    enable = "    <env if=\"$(eval optenv('CARE_CERTIFIED_PATH_EXEC', 'false') == 'true')\" name=\"CARE_NATIVE_VIEW_SELECTION\" value=\"true\" />\n"
    return (
        launch if enable + anchor in launch else launch.replace(anchor, enable + anchor)
    )


def generate(parent, srv):
    dest = parent / "egocentric_arm_planner/srv"
    dest.mkdir(parents=True, exist_ok=True)
    opts = [
        "/usr/bin/python3",
        "/opt/ros/noetic/lib/genpy/gensrv_py.py",
        "-p",
        "egocentric_arm_planner",
        "-o",
        str(dest),
    ]
    for pkg in ("std_msgs", "trajectory_msgs"):
        opts += ["-I" + pkg + ":/opt/ros/noetic/share/" + pkg + "/msg"]
    subprocess.run(opts + [str(srv)], check=True)
    (dest / "__init__.py").write_text("from ._CertifyPath import *\n")
    (dest.parent / "__init__.py").write_text(
        "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n"
    )


def install(runtime):
    parent = runtime / "certified_python"
    generate(parent, runtime / SERVICE)
    setup = runtime / "devel/setup.bash"
    with setup.open("a") as stream:
        stream.write(
            "export PYTHONPATH=" + shlex.quote(str(parent)) + ':"${PYTHONPATH:-}"\n'
        )
    rel = PACKAGE / "launch/phaseC4_4_verified_regime_planner.launch"
    dest = runtime / rel
    temp = dest.with_suffix(".certified")
    temp.write_text(preview_service(dest.read_text()))
    os.replace(temp, dest)
    from shutil import copyfile
    import hashlib
    import json
    from oracle_path import load_distance

    directory = Path("experiments/online_handoff_612")
    kernel = directory / "oracle_clearance.cpp"
    source_hash = hashlib.sha256((runtime / kernel).read_bytes()).hexdigest()
    if (
        source_hash
        != hashlib.sha256(
            Path(__file__).with_name(kernel.name).read_bytes()
        ).hexdigest()
    ):
        raise ValueError("Private H3 kernel differs from the frozen study source")
    library = Path(load_distance()._name)
    compiled = directory / (source_hash[:20] + ".so")
    if library.name != compiled.name:
        raise ValueError("Native clearance kernel identity")
    copyfile(library, runtime / compiled)
    kernel_manifest = directory / "certified_kernel.json"
    (runtime / kernel_manifest).write_text(
        json.dumps(
            dict(
                source_sha256=source_hash,
                binary_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )

    profile_files = []
    if os.getenv("CARE_CERTIFIED_SPEED_PROFILE") == "true":
        library = Path(os.environ["CARE_CERTIFIED_REFERENCE_LIBRARY"])
        attestation = json.loads(library.with_suffix(".json").read_bytes())
        if (
            hashlib.sha256(library.read_bytes()).hexdigest()
            != attestation["binary_sha256"]
        ):
            raise ValueError("Certified reference preview library identity mismatch")
        # The selector links the same continuous audit, primitive FK and G2 lookup.
        for name, digest in attestation["sources"].items():
            if hashlib.sha256((runtime / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Frozen certified-reference source differs: " + name)
        rel_library = Path("libcare_certified_reference.so")
        copyfile(library, runtime / rel_library)
        profile_files.append(rel_library)

    watcher = Path("scripts/wait_for_phase_d_goal.py")
    helper = Path("scripts/directed_episode_watch.py")
    copyfile(Path(__file__).with_name(helper.name), runtime / helper)
    source = (runtime / watcher).read_text()
    anchor = "    scene_guard_abort = None"
    if source.count(anchor) != 1 or source.count("        if scene_guard_abort:") != 1:
        raise ValueError("Missing actual goal watcher/guard")
    source = source.replace(
        anchor,
        "    from directed_episode_watch import DirectedWindow\n    directed_window = DirectedWindow()\n"
        + anchor,
    )
    source = source.replace(
        "        if scene_guard_abort:",
        "        if directed_window.finished(window) and not scene_guard_abort:\n            break\n        if scene_guard_abort:",
    )
    source = source.replace(
        "    if scene_guard_abort:\n        reason =",
        '    if window.get("directed_termination"):\n        reason=window["directed_termination"]\n    if scene_guard_abort:\n        reason =',
    )
    tmp = (runtime / watcher).with_suffix(".h5")
    tmp.write_text(source)
    tmp.chmod((runtime / watcher).stat().st_mode)
    os.replace(tmp, runtime / watcher)
    return [
        compiled,
        *profile_files,
        kernel_manifest,
        watcher,
        helper,
        rel,
        *(p.relative_to(runtime) for p in parent.rglob("*.py")),
    ]
