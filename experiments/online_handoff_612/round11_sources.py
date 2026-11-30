"""Materialize writable phase-E, 611-configuration, F2 and G2 sources for C1 and A6."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from round11_phase_release import restore
from round11_protocol import BASE, UNKNOWN
from run_round8_regression import STUDY, digest, immutable, load


PKG = Path("src/egocentric_arm_planner")
TRANSLATION = PKG / "src/local_sparse_scp_planner.cpp"
HEADER = PKG / "include/egocentric_arm_planner/local_sparse_scp_planner.hpp"
CONTINUITY = PKG / "scripts/optimized_trajectory_continuity_node.py"
R1 = Path("src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py")
MAPPER = Path("src/care_confidence_map/src/confidence_map_node.cpp")
TRACKER = PKG / "src/trajectory_execution_manager.cpp"
SELECTOR = Path(
    "src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp"
)
ACTIVE = (TRANSLATION, HEADER, CONTINUITY, R1, MAPPER, TRACKER, SELECTOR)
EDITABLE = {
    ".cpp",
    ".cc",
    ".hpp",
    ".h",
    ".hh",
    ".inc",
    ".c",
    ".py",
    ".sh",
    ".bash",
    ".launch",
    ".xml",
    ".urdf",
    ".xacro",
    ".yaml",
    ".yml",
    ".json",
    ".msg",
    ".srv",
    ".cmake",
    ".cfg",
    ".world",
}


def copy_tree(root, output):
    for allowed in ("src", "scripts"):
        for folder, dirs, files in os.walk(root / allowed):
            sub = Path(folder)
            dest = output / sub.relative_to(root)
            dest.mkdir(parents=True, exist_ok=True)
            dirs[:] = [
                n for n in dirs if n not in ("__pycache__", ".git", "node_modules")
            ]
            for name in dirs:
                source = sub / name
                if source.is_symlink():
                    (dest / name).symlink_to(source.resolve(), target_is_directory=True)
            for name in files:
                source = sub / name
                target = dest / name
                if not source.is_file() or name.endswith(".pyc"):
                    continue
                if source.suffix in EDITABLE or name in (
                    "CMakeLists.txt",
                    "package.xml",
                ):
                    shutil.copy2(source, target)
                else:
                    target.symlink_to(source.resolve())


def write(output, rel, data, mode):
    p = output / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_symlink():
        p.unlink()
    p.write_bytes(data)
    p.chmod(mode & 0o777)


def stage_sources(workspace, checkout):
    phase = restore(workspace, checkout) / "fixed/runtime"
    legacy = workspace / UNKNOWN / "baseline/fixed/runtime"
    j = workspace / STUDY / "612_round10/j1/i3a"
    cfg = load(j / "deployment.json")
    parent = workspace / ".runtime_tmp/c621_sources"
    out = workspace / STUDY / "612_round11/b/source_trees.json"
    if out.is_file():
        report = load(out)
        for p in report["pipelines"].values():
            for rel, sha in p["active"].items():
                if digest(Path(p["path"]) / rel) != sha:
                    raise ValueError("Source was changed in pristine template " + rel)
        return report
    report = dict(baseline_commit=BASE, pipelines={})
    for name, stock in (
        ("phase_e", phase),
        ("611", legacy),
        ("F1_F2", legacy),
        ("G2_H1_cap", legacy),
    ):
        dest = parent / name
        if dest.exists():
            raise FileExistsError("Partially prepared version " + str(dest))
        copy_tree(stock, dest)
        overlay = {}
        if name == "611":
            # The experimental variable is the 612 development line with all its
            # new switches off. Keep every original 611 dependency which did not
            # change on that line, including its registered R1 runtime assets.
            changes = subprocess.check_output(
                [
                    "git",
                    "diff",
                    "--name-only",
                    "--diff-filter=AMRT",
                    "380f5cb",
                    BASE,
                    "--",
                    "src",
                ],
                cwd=checkout,
                text=True,
            ).splitlines()
            active = list(dict.fromkeys([str(x) for x in ACTIVE] + changes))
            for rel in active:
                if (
                    Path(rel).suffix not in EDITABLE
                    or "/test/" in rel
                    or "/tests/" in rel
                ):
                    continue
                data = subprocess.check_output(
                    ["git", "show", BASE + ":" + rel], cwd=checkout
                )
                mode = int(
                    subprocess.check_output(
                        ["git", "ls-tree", BASE, "--", rel], cwd=checkout, text=True
                    ).split()[0],
                    8,
                )
                write(dest, rel, data, mode)
                overlay[rel] = digest(dest / rel)
        if name in ("F1_F2", "G2_H1_cap"):
            group = cfg["groups"]["baseline" if name == "F1_F2" else "g2"]
            source = Path(group["source"])
            manifest = load(source / "round3_sources.json")
            for rel, sha in manifest["files"].items():
                f = source / rel
                if digest(f) != sha:
                    raise ValueError("Frozen round-ten source differs: " + rel)
                write(dest, rel, f.read_bytes(), f.stat().st_mode)
                overlay[rel] = sha
            safety = load(Path(group["safety_native"]) / "build.json")
            for rel, sha in safety["sources"].items():
                if not (dest / rel).is_file() or digest(dest / rel) != sha:
                    candidates = [source / rel, checkout / rel, legacy / rel]
                    matching = next(
                        (x for x in candidates if x.is_file() and digest(x) == sha),
                        None,
                    )
                    if matching is None:
                        rev = manifest["revision"]
                        data = subprocess.check_output(
                            ["git", "show", rev + ":" + rel], cwd=checkout
                        )
                        write(dest, rel, data, 0o644)
                    else:
                        write(dest, rel, matching.read_bytes(), matching.stat().st_mode)
                if digest(dest / rel) != sha:
                    raise ValueError("Missing real safety source " + rel)
                overlay[rel] = sha
        report["pipelines"][name] = dict(
            path=str(dest),
            foundation=str(stock),
            overlay=overlay,
            active={str(p): digest(dest / p) for p in ACTIVE},
        )
    immutable(out, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    stage_sources(a.workspace.resolve(), Path(__file__).resolve().parents[2])
