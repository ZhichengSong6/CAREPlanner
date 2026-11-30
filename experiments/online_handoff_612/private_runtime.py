"""Install an isolated catkin overlay for the modified planner without touching the 611 deployment."""

from pathlib import Path
import shlex
import shutil

PKG = Path("src/egocentric_arm_planner")
NATIVE = "local_sparse_scp_planner_node"
SOURCES = [
    PKG / "src/local_sparse_scp_planner.cpp",
    PKG / "include/egocentric_arm_planner/local_sparse_scp_planner.hpp",
    PKG / "include/egocentric_arm_planner/plan_block_timing.hpp",
    PKG / "scripts/optimized_trajectory_continuity_node.py",
    PKG / "scripts/handoff_schedule.py",
]


def install(runtime, source, binary, sources=None):
    devel = runtime / "devel"
    if not devel.is_symlink():
        raise ValueError("Expected a freshly prepared private study deployment")
    original = devel.resolve()
    # Replace only the per-trial symlink. Its original target remains immutable.
    devel.unlink()
    devel.mkdir()
    for item in original.iterdir():
        if item.name not in (".catkin", "lib", ".private", "setup.bash"):
            (devel / item.name).symlink_to(item)
    for rel in (SOURCES if sources is None else sources):
        target = runtime / rel
        if target.is_symlink():
            target.unlink()
        shutil.copy2(source / rel, target)
    (devel / ".catkin").write_text(str(runtime / "src"))
    for where in [
        "lib",
        ".private",
        ".private/egocentric_arm_planner",
        ".private/egocentric_arm_planner/lib",
    ]:
        branch = devel / where
        branch.mkdir(exist_ok=True, parents=True)
        for item in (original / where).iterdir():
            if item.name in ("egocentric_arm_planner", "lib") and (
                where != "lib" or item.name == "egocentric_arm_planner"
            ):
                continue
            (branch / item.name).symlink_to(item)
    pkg_bin = devel / ".private/egocentric_arm_planner/lib/egocentric_arm_planner"
    pkg_bin.mkdir()
    (devel / "lib/egocentric_arm_planner").symlink_to(pkg_bin)
    for entry in (
        original / ".private/egocentric_arm_planner/lib/egocentric_arm_planner"
    ).iterdir():
        path = pkg_bin / entry.name
        if entry.name == NATIVE:
            shutil.copy2(binary, path)
        elif entry.name == "optimized_trajectory_continuity_node.py":
            script = runtime / PKG / "scripts" / entry.name
            path.write_text(
                "#!/bin/sh\nexec /usr/bin/python3 "
                + shlex.quote(str(script))
                + ' "$@"\n'
            )
            path.chmod(0o755)
        else:
            path.symlink_to(entry)
    setup = devel / "setup.bash"
    setup.write_text(
        "source "
        + shlex.quote(str(original / "setup.bash"))
        + "\n"
        + "export CMAKE_PREFIX_PATH="
        + shlex.quote(str(devel))
        + ':"$CMAKE_PREFIX_PATH"\n'
        + "export ROS_PACKAGE_PATH="
        + shlex.quote(str(runtime / "src"))
        + ':"$ROS_PACKAGE_PATH"\n'
    )
    return setup
