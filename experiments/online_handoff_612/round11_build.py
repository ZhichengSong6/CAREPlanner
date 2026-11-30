"""Prepare and build only the native units used by the registered round-eleven pipelines."""

import argparse
import gzip
import hashlib
from pathlib import Path
import shlex
import subprocess

from c1_install_probe import install as apply_hold_probe
from round11_clock_install import install as apply_clocks
from round11_protocol import UNKNOWN, json_file
from round11_sources import copy_tree, stage_sources
from run_round8_regression import STUDY, digest, immutable, load, save


PLANNER = "local_sparse_scp_planner_node"
QPW = "velocity_qp_mpc_waypoint_node"
MAP = "confidence_map_node"
VBC = "trajectory_vbc_selector_temporal_cluster_node"
TRACK = "trajectory_execution_manager_node"
PKG = "egocentric_arm_planner"
CMAP = "care_confidence_map"
TARGETS = {PLANNER: PKG, QPW: PKG, TRACK: PKG, MAP: CMAP, VBC: CMAP}


def prepare(workspace, checkout, pipeline):
    pristine = stage_sources(workspace, checkout)["pipelines"][pipeline]
    out = workspace / ".runtime_tmp/c621_build" / pipeline
    dest = out / "tree"
    receipt = out / "instrumentation.json"
    if receipt.exists():
        entry = load(receipt)
        if any(digest(dest / p) != s for p, s in entry["instrumented"].items()):
            raise ValueError("Clock or C1 source changed after freeze")
        return out
    copy_tree(Path(pristine["path"]), dest)
    clocks = apply_clocks(dest)
    hold = apply_hold_probe(dest)
    if not hold["stripped_matches_original"]:
        raise ValueError("C1 changed planner decisions")
    changed = set(clocks) | {
        "src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp",
        "src/egocentric_arm_planner/src/c1_hold_probe.hpp",
    }
    record = dict(
        pipeline=pipeline,
        source=pristine["path"],
        clocks=clocks,
        c1=hold,
        instrumented={p: digest(dest / p) for p in sorted(changed)},
    )
    immutable(receipt, record)
    immutable(
        workspace / STUDY / "612_round11/b/build" / pipeline / "instrumentation.json",
        record,
    )
    return out


def unpack_matching(path, expected, roots=()):
    paths = [path, path.resolve(strict=False), *roots]
    for raw in paths:
        for q in (raw, Path(str(raw) + ".gz")):
            if not q.is_file():
                continue
            value = q.read_bytes()
            if q.suffix == ".gz":
                value = gzip.decompress(value)
            if hashlib.sha256(value).hexdigest() == expected:
                return value, q
    raise ValueError(
        "No original executable with registered SHA256 for "
        + str(path)
        + " "
        + expected
    )


def phase_binaries(workspace, out):
    near = workspace / "outputs/r1_near_prefix_observation_20261106/baseline"
    run, _ = json_file(near / "runs/np_010_4.json")
    targets, manifest = json_file(Path(run["runtime_manifest"]))
    chosen = {}
    for rel, sha in targets.items():
        name = Path(rel).name
        if not (
            rel.startswith("runtime/devel/lib/")
            and (
                name.endswith(("_node", ".so"))
                or name == "cpp_forbidden_voxel_gpu_shadow_node"
            )
        ):
            continue
        original = near / "fixed" / rel
        value, source = unpack_matching(original, sha)
        target = out / Path(rel).relative_to("runtime")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(value)
        target.chmod(0o755)
        chosen[str(Path(rel).relative_to("runtime"))] = dict(
            sha256=sha, source=str(source)
        )
    return dict(
        original_run_sha256=run["result"]["archive_sha256"],
        manifest=manifest,
        binaries=chosen,
    )


def compile_target(workspace, folder, target):
    tree = folder / "tree"
    runtime = workspace / UNKNOWN / "baseline/fixed/runtime"
    obsolete = str(runtime).replace(
        "r1_unknown_task_lookahead_", "r1_unknown_task_continuation_"
    )
    pkg = TARGETS[target]
    build = runtime / "build" / pkg
    recipe = build / "CMakeFiles" / (target + ".dir")
    settings = dict(
        line.split(" = ", 1)
        for line in (recipe / "flags.make").read_text().splitlines()
        if " = " in line
    )
    flags = [
        flag
        for name in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS")
        for flag in shlex.split(settings[name].replace(obsolete, str(runtime)))
    ]
    includes = [
        "-I" + str(tree / "src" / p / "include")
        for p in (PKG, CMAP, "care_collision_cdf", "care_velocity_controller")
    ]
    includes += ["-I" + str(tree / "src/third_party/piqp/include")]
    link = shlex.split(
        (recipe / "link.txt").read_text().replace(obsolete, str(runtime))
    )
    objects = []
    units = []
    for item in link:
        if item.startswith("CMakeFiles/" + target + ".dir/src/") and item.endswith(
            ".cpp.o"
        ):
            objects.append(item)
            units.append(item.split("/src/", 1)[-1][: -len(".o")])
    if not units:
        raise ValueError("No source units in the original native link recipe " + target)
    if target == TRACK and "trajectory_execution_manager.cpp" not in units:
        units.append("trajectory_execution_manager.cpp")
    local = folder / "native"
    local.mkdir(exist_ok=True)
    obj_dir = local / (target + ".objects")
    obj_dir.mkdir(exist_ok=True)
    objs = []
    src = {}
    record = local / (target + ".json")
    if record.exists():
        meta = load(record)
        if digest(local / target) != meta["sha256"] or any(
            digest(tree / k) != v for k, v in meta["sources"].items()
        ):
            raise ValueError("Changed isolated native build " + target)
        return meta
    for unit in units:
        path = tree / "src" / pkg / "src" / unit
        src[str(path.relative_to(tree))] = digest(path)
        output = obj_dir / (unit + ".o")
        subprocess.run(
            [
                "/usr/bin/c++",
                *includes,
                *flags,
                "-O2",
                "-c",
                str(path),
                "-o",
                str(output),
            ],
            check=True,
            cwd=build,
        )
        objs.append(str(output))
    i = link.index(objects[0])
    link = [v for v in link if v not in objects]
    link[i:i] = objs
    link[link.index("-o") + 1] = str(local / target)
    subprocess.run([*link, "-lcrypto"], cwd=build, check=True)
    result = dict(
        sources=src,
        sha256=digest(local / target),
        flags_sha256=digest(recipe / "flags.make"),
        link_recipe_sha256=digest(recipe / "link.txt"),
    )
    save(record, result)
    return result


def native(workspace, checkout, pipeline):
    folder = prepare(workspace, checkout, pipeline)
    dest = folder / "native"
    dest.mkdir(exist_ok=True)
    entries = {}
    for target in (PLANNER, QPW, MAP, VBC, *((TRACK,) if pipeline == "611" else ())):
        r = compile_target(workspace, folder, target)
        entries["devel/lib/" + TARGETS[target] + "/" + target] = {
            "sha256": r["sha256"],
            "file": str(dest / target),
        }
    if pipeline == "phase_e":
        orig = phase_binaries(workspace, folder / "original_binaries")
        for rel, item in orig["binaries"].items():
            entries.setdefault(
                rel,
                dict(
                    file=str(folder / "original_binaries" / rel), sha256=item["sha256"]
                ),
            )
        save(folder / "phase_e_original_binaries.json", orig)
    if pipeline in ("F1_F2", "G2_H1_cap"):
        p = workspace / STUDY / "612_round10/j1/i3a/deployment.json"
        settings = load(p)["groups"]["baseline" if pipeline == "F1_F2" else "g2"]
        safety = Path(settings["safety_native"])
        r = load(safety / "build.json")
        for name, sha in r["binaries"].items():
            if digest(safety / name) != sha:
                raise ValueError("Round-ten safety native differs")
            entries.setdefault(
                "devel/lib/" + TARGETS[name] + "/" + name,
                dict(file=str(safety / name), sha256=sha),
            )
        # The historical installer checks all original safety sources at once.
        # Bind its new map/selector objects to their actual A6 translation units.
        safety_dir = folder / "safety"
        safety_dir.mkdir(exist_ok=True)
        for name in r["binaries"]:
            entry = entries["devel/lib/" + TARGETS[name] + "/" + name]
            path = safety_dir / name
            if not path.exists():
                path.symlink_to(entry["file"])
        immutable(
            safety_dir / "build.json",
            dict(
                sources={rel: digest(folder / "tree" / rel) for rel in r["sources"]},
                binaries={name: digest(safety_dir / name) for name in r["binaries"]},
                original_build_sha256=digest(safety / "build.json"),
            ),
        )
        old_snapshot = load(Path(settings["source"]) / "round3_sources.json")
        clocks = load(folder / "instrumentation.json")["instrumented"]
        files = sorted(set(old_snapshot["files"]) | set(clocks))
        immutable(
            folder / "tree/round3_sources.json",
            dict(
                revision=old_snapshot["revision"] + "+round11_A6_C1",
                native_sha256=digest(dest / PLANNER),
                additional_files=sorted(
                    set(old_snapshot["additional_files"]) | set(clocks)
                ),
                files={rel: digest(folder / "tree" / rel) for rel in files},
            ),
        )
    src = load(workspace / STUDY / "612_round11/b/source_trees.json")["pipelines"][
        pipeline
    ]
    instrumented = load(folder / "instrumentation.json")
    report = dict(
        pipeline=pipeline,
        source_tree=str(folder / "tree"),
        pristine_sha256=src["active"],
        changed_sources=instrumented["instrumented"],
        binaries=entries,
        c1_source_sha256=instrumented["c1"]["instrumented_sha256"],
    )
    immutable(
        workspace / STUDY / "612_round11/b/build" / pipeline / "native.json", report
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("stage", choices=("prepare", "build"))
    p.add_argument(
        "pipelines", nargs="+", choices=("phase_e", "611", "F1_F2", "G2_H1_cap")
    )
    a = p.parse_args()
    root = a.workspace.resolve()
    checkout = Path(__file__).resolve().parents[2]
    for version in a.pipelines:
        (prepare if a.stage == "prepare" else native)(root, checkout, version)
