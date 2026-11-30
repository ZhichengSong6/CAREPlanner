"""Assemble the audited C2/C3/C4 interventions on the exact B5 source and safety binaries."""

import argparse
from pathlib import Path
import shutil
import subprocess

from round11_build import PLANNER
from run_round8_regression import STUDY, digest, immutable, load, save


def registry_source(checkout, rev, rel):
    return subprocess.check_output(["git", "show", rev + ":" + rel], cwd=checkout)


def replace(tree, rel, raw, mode=0o644):
    target = tree / rel
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.is_symlink():
        target.unlink()
    target.write_bytes(raw)
    target.chmod(mode)
    return digest(target)


def build(workspace, checkout):
    root = workspace / STUDY / "612_round11"
    pipeline = "G2_H1_cap_C"
    base = workspace / ".runtime_tmp/c621_build/G2_H1_cap"
    dest = base.parent / pipeline
    tree = dest / "tree"
    if not tree.exists():
        shutil.copytree(base / "tree", tree, symlinks=True)
    original = load(root / "b/build/G2_H1_cap/native.json")
    old_safety = load(base / "safety/build.json")
    changes = {}
    compiled_header_overrides = {}
    solver = workspace / ".runtime_tmp/c621_c4_compile"
    info = load(solver / "native" / (PLANNER + ".json"))
    if digest(solver / "native" / PLANNER) != info["sha256"]:
        raise ValueError("C4 executable no longer matches its native build")
    solver_files = set(info["sources"]) | {
        "src/care_confidence_map/include/care_confidence_map/unified_margin.hpp",
        *("src/egocentric_arm_planner/include/egocentric_arm_planner/" + name for name in (
            "local_sparse_scp_planner.hpp", "request_invariant_state.hpp",
            "primitive_observation_guard.hpp", "solver_margin_bounds.hpp",
        )),
        "src/egocentric_arm_planner/src/c1_hold_probe.hpp",
    }
    for rel in sorted(solver_files):
        f = solver / "tree" / rel
        if rel in info["sources"] and digest(f) != info["sources"][rel]:
            raise ValueError("C4 translation unit differs from the actual compile")
        if rel in old_safety["sources"] and digest(f) != old_safety["sources"][rel]:
            compiled_header_overrides[rel] = replace(dest / "c4_compile_contracts", rel, f.read_bytes())
        else:
            changes[rel] = replace(tree, rel, f.read_bytes())
    c3 = load(root / "c/c3_build.json")
    queue = Path(c3["binary"])
    if digest(queue) != c3["binary_sha256"]:
        raise ValueError("C3 executable no longer matches its native build")
    for file, sha in c3["source_sha256"].items():
        rel = "src/care_collision_cdf/src/" + file
        changes[rel] = replace(tree, rel, registry_source(checkout, "662f5fe", rel))
        if changes[rel] != sha:
            raise ValueError("C3 native compiler source differs")
    for rel in (
        "src/egocentric_arm_planner/scripts/request_invariant.py",
        "src/egocentric_arm_planner/scripts/request_invariant_node.py",
        "src/egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch",
    ):
        data = registry_source(checkout, "f7c409c", rel)
        if rel.endswith(".launch"):
            original_launch = (base / "tree" / rel).read_bytes()
            start = b'  <node if="$(optenv CARE_REQUEST_INVARIANT false)"'
            if data.count(start) != 1 or start in original_launch or original_launch.count(b"</launch>") != 1:
                raise ValueError("Unexpected native C2 launch insertion point")
            block = start + data.split(start, 1)[1].split(b"  </node>", 1)[0] + b"  </node>\n"
            data = original_launch.replace(b"</launch>", block + b"</launch>")
        changes[rel] = replace(tree, rel, data, 0o755 if rel.endswith(".py") else 0o644)

    native = dest / "native"
    native.mkdir(exist_ok=True)
    binaries = dict(original["binaries"])
    for rel, f in (
        ("devel/lib/egocentric_arm_planner/" + PLANNER, solver / "native" / PLANNER),
        ("devel/lib/care_collision_cdf/" + queue.name, queue),
    ):
        target = native / f.name
        if not target.exists():
            target.symlink_to(f)
        if digest(target) != digest(f):
            raise ValueError("A different executable occupies " + str(target))
        binaries[rel] = dict(file=str(target), sha256=digest(target))
    # run_baseline validates all matching map/selector source files. C4 uses
    # an extended header in the planner; retain the original B5 selector and
    # its true compile source digest independently.
    safety = dest / "safety"
    safety.mkdir(exist_ok=True)
    for name, sha in old_safety["binaries"].items():
        target = safety / name
        if not target.exists():
            target.symlink_to(base / "safety" / name)
        if digest(target) != sha:
            raise ValueError("Changed C5 map, selector, or tracker")
    current_sources = {rel:digest(tree / rel) for rel in old_safety["sources"]}
    if current_sources != old_safety["sources"]:
        raise ValueError("A retained safety executable lost its original source identity")
    immutable(safety / "build.json", dict(
        sources=current_sources, binaries=old_safety["binaries"],
        original_selector_and_tracker_sources=old_safety["sources"],
        original_build_sha256=digest(base / "safety/build.json"),
    ))
    initial = load(base / "tree/round3_sources.json")
    selected = sorted(set(initial["files"]) | set(changes))
    manifest = dict(
        revision=initial["revision"] + "+C2-C3-C4",
        native_sha256=info["sha256"],
        additional_files=sorted(set(initial["additional_files"]) | set(changes)),
        files={rel:digest(tree / rel) for rel in selected},
    )
    if (tree / "round3_sources.json").exists() and load(tree / "round3_sources.json") not in (initial, manifest):
        raise ValueError("Unexpected C5 snapshot inventory")
    save(tree / "round3_sources.json", manifest)
    receipt = dict(
        original, pipeline=pipeline, source_tree=str(tree), binaries=binaries,
        changed_sources={**original["changed_sources"], **changes},
        parent_native_sha256=digest(root / "b/build/G2_H1_cap/native.json"),
        C2_revision="f7c409c", C3_revision="662f5fe", C4_revision="8166711",
        C4_compiler_header_overrides=compiled_header_overrides,
    )
    immutable(root / "b/build" / pipeline / "native.json", receipt)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", required=True, type=Path)
    a = cli.parse_args()
    print(build(a.workspace.resolve(), Path(__file__).resolve().parents[2])["pipeline"])
