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
    return [rel, *(p.relative_to(runtime) for p in parent.rglob("*.py"))]
