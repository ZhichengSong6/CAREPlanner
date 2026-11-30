"""Independently register the repaired segment constraint in the six original C5 conditions."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_baseline import checked_snapshot
from run_round8_regression import STUDY, digest, immutable, load, save


PIPELINE = "G2_H1_cap_Cr"
ORIGINAL = "G2_H1_cap_C"
PLANNER = "local_sparse_scp_planner_node"
PLANNER_ENTRY = "devel/lib/egocentric_arm_planner/" + PLANNER
SOURCES = {
    "src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp",
    "src/egocentric_arm_planner/include/egocentric_arm_planner/solver_margin_bounds.hpp",
}


def register(root):
    directory = root / STUDY / "612_round11"
    prereg = directory / "c5/preregistration.json"
    source = load(prereg)
    originals = source["rows"]
    expected = {(scene, n) for scene in ("baseline", "height_clutter") for n in (1, 2, 3)}
    if ({(r["scene"], r["repeat"]) for r in originals} != expected or len(originals) != 6
            or any(r["case"] != "014" or r["stage"] != "c5" or r["pipeline"] != ORIGINAL for r in originals)):
        raise ValueError("The reference trial is not the registered original C5 condition")
    rows = [dict(r, group="C5r", series="c5r", pipeline=PIPELINE) for r in originals]
    record = dict(source, rows=rows, original_rows=originals, c5_registration_sha256=digest(prereg),
                  c5_release_sha256=digest(directory / "c/c5_release.json"),
                  original_native_sha256=digest(directory / "b/build" / ORIGINAL / "native.json"),
                  comparison="Each original C5 trial retains the registered scene, seed, controller and safety settings. Only the SCP segment speed constraints change.")
    immutable(directory / "c5r/preregistration.json", record)
    return rows


def validate_compiler_receipt(build):
    if set(build["sources"]) != SOURCES:
        raise ValueError("C5r must declare exactly the two repaired solver sources")
    receipts = [(Path(build["binary"]), build["binary_sha256"])]
    receipts += [(Path(item["file"]), item["sha256"]) for item in build["sources"].values()]
    if not build["revision"] or any(digest(path) != expected for path, expected in receipts):
        raise ValueError("The C5r compiler sources or executable differ from the registered build")


def freeze(root):
    register(root)
    directory = root / STUDY / "612_round11"
    output = directory / "c5r"
    old_file = directory / "b/build" / ORIGINAL / "native.json"
    compiler_file = directory / "c/c4r/native_build.json"
    gate_file = directory / "c/c4r/replay_gate.json"
    gate, build, old = load(gate_file), load(compiler_file), load(old_file)
    if gate.get("qualified") is not True or gate.get("native_build_sha256") != digest(compiler_file):
        raise ValueError("C5r requires a passing recorded trajectory replay on this exact repaired build")
    validate_compiler_receipt(build)
    if old["binaries"][PLANNER_ENTRY]["sha256"] == build["binary_sha256"]:
        raise ValueError("The registered repair has the original executable")
    if (output / "release.json").is_file():
        return validate_release(root)

    old_tree = Path(old["source_tree"])
    parent = old_tree.parent
    destination = parent.parent / PIPELINE
    tree = destination / "tree"
    original_snapshot = checked_snapshot(old_tree, parent / "native" / PLANNER, digest)
    tree.parent.mkdir(exist_ok=True, parents=True)
    if not tree.exists():
        shutil.copytree(old_tree, tree, symlinks=True)
    patches = {}
    for rel, item in build["sources"].items():
        if rel not in original_snapshot["files"] or digest(old_tree / rel) != old["changed_sources"][rel]:
            raise ValueError("A repaired source is outside the original matched C5 deployment")
        if item["sha256"] == digest(old_tree / rel):
            raise ValueError("A declared corrected source is unchanged: " + rel)
        target = tree / rel
        if target.is_symlink():
            raise ValueError("A private solver source unexpectedly points outside the new snapshot")
        shutil.copy2(item["file"], target)
        patches[rel] = item["sha256"]
    native = destination / "native" / PLANNER
    native.parent.mkdir(exist_ok=True)
    shutil.copy2(build["binary"], native)
    if not (destination / "safety").exists():
        (destination / "safety").symlink_to(parent / "safety", target_is_directory=True)
    if (destination / "safety").resolve() != (parent / "safety").resolve():
        raise ValueError("The repaired trial must use the exact original C5 selector and tracker")

    snapshot = dict(original_snapshot, revision=original_snapshot["revision"] + "+" + build["revision"],
                    files={**original_snapshot["files"], **patches}, native_sha256=build["binary_sha256"])
    save(tree / "round3_sources.json", snapshot)
    checked_snapshot(tree, native, digest)
    updated = dict(old, pipeline=PIPELINE, source_tree=str(tree),
                   binaries={**old["binaries"], PLANNER_ENTRY: dict(file=str(native), sha256=digest(native))},
                   changed_sources={**old["changed_sources"], **patches},
                   C4_repaired_revision=build["revision"], original_c5_native_sha256=digest(old_file))
    immutable(output / "native.json", updated)
    from run_round11_b import tag_for
    inputs = load(output / "preregistration.json")
    comparisons = {}
    attempts = []
    for original, new in zip(inputs["original_rows"], inputs["rows"]):
        archived = directory / "c5/attempts" / (tag_for(original, 1) + ".json")
        matched, = [entry for entry in load(archived) if entry["valid"]]
        if matched["registered"] != original:
            raise ValueError("The original C5 window has different registered inputs")
        comparisons[tag_for(new, 1)] = dict(tag=matched["tag"], archive_sha256=matched["archive_sha256"])
        attempts.append(archived)
    tracked = [old_file, directory / "c/c5_release.json", directory / "c5/preregistration.json",
               output / "preregistration.json", compiler_file, gate_file, output / "native.json",
               tree / "round3_sources.json", parent / "safety/build.json", *attempts]
    immutable(output / "release.json", dict(files={str(p.relative_to(root)): digest(p) for p in tracked},
                                            planner_sha256=digest(native),
                                            matched_archives=comparisons,
                                            original_planner_sha256=old["binaries"][PLANNER_ENTRY]["sha256"]))
    return validate_release(root)


def validate_release(root):
    output = root / STUDY / "612_round11/c5r"
    release = load(output / "release.json")
    if any(digest(root / rel) != sha for rel, sha in release["files"].items()):
        raise ValueError("A frozen original or corrected C5r input was replaced")
    current = load(output / "native.json")
    for record in current["binaries"].values():
        if digest(Path(record["file"])) != record["sha256"]:
            raise ValueError("The registered binary manifest differs from the deployed build")
    checked_snapshot(Path(current["source_tree"]), Path(current["binaries"][PLANNER_ENTRY]["file"]), digest)
    return release


def matched_inputs(root, stage, tag, previous):
    current, original = (root / ".runtime_tmp" / name for name in (tag, previous))
    rows = [load(f / "comparison.json") for f in (current, original)]
    keys = ("case", "scene", "seed", "world_sha256")
    actual = {k:[r[k] for r in rows] for k in keys}
    controls = [load(f / "registered_effective_controls.json") for f in (current, original)]
    for c in controls:
        c["environment"].pop("CARE_SENSOR_GATE_TRACE")  # per-window output file
    initial = [load(f / "baseline/fixed/bootstrap_gate.json") for f in (current, original)]
    source_q = initial[0]["initial_q"]
    limit = initial[0]["maximum_prearm_joint_deviation_rad"]
    frames = [load(f / "baseline/runs" / (f.name + ".json"))["result"]["benchmark_window"]["first_measured_q"]
              for f in (current, original)]
    offsets = [max(abs(a-b) for a,b in zip(q, source_q)) if len(q) == len(source_q) == 7 else math.inf
               for q in frames]
    nodes = [load(stage / name / "timing" / f.name / "active_nodes.json")["nodes"]
             for f, name in ((current,"c5r"), (original,"c5"))]
    safety = {}
    for name in ("/confidence_map_node", "/trajectory_vbc_selector_node",
                 "/execution_vbc_audit/trajectory_vbc_selector_node", "/optimized_trajectory_continuity",
                 "/c5_4_local_scp_cdf_selector", "/care_request_invariant", "/gazebo"):
        def identity(rec):
            return dict(executable=rec["executable_sha256"],
                        scripts={Path(k).name:v for k,v in rec["scripts"].items()})
        safety[name] = [identity(n[name]) for n in nodes]
    return dict(task=actual, controls_match=controls[0] == controls[1],
                same_bootstrap_definition=initial[0] == initial[1], nominal_initial_q=source_q,
                initial_q=frames, prearm_deviation_limit_rad=limit, max_nominal_deviations_rad=offsets,
                input_match=all(a==b for a,b in actual.values()) and controls[0]==controls[1]
                            and initial[0]==initial[1] and all(x <= limit for x in offsets),
                safety_identities=safety, safety_match=all(a==b for a,b in safety.values()))


def postcheck(root, row, result):
    """Finish the measured safety and input checks before dispatching the next trial."""
    from run_round11_b import tag_for
    stage = root / STUDY / "612_round11"
    output = stage / "c5r"
    nominal = tag_for(row, 1)
    tag = result["tag"]
    matched = validate_release(root)["matched_archives"][nominal]
    parent, = [r for r in load(stage / "c5/attempts" / (tag_for(dict(row, group="C5"), 1) + ".json")) if r["valid"]]
    if parent["tag"] != matched["tag"] or parent["archive_sha256"] != matched["archive_sha256"]:
        raise ValueError("The paired original changed")
    module = Path(__file__).with_name("score_round11_b.py")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run(["bash", "-c", 'source /opt/ros/noetic/setup.bash && exec "$@"',
                    "round11-c5r-score", sys.executable, "-B", str(module), "--workspace", str(root),
                    "--stage", "c5r", "--pending", tag], check=True, env=env)
    metric = load(output / "metrics" / tag / "metrics.json")
    inputs = matched_inputs(root, stage, tag, matched["tag"])
    prearm = load(output / "timing" / tag / "c5r_prearm.json")
    verified_before_arm = (not prearm["errors"] and
                           prearm["measured_monotonic_ns"] <= metric["clock"]["arm_monotonic_ns"])
    hard = metric["S2_measured"]
    errors = []
    if hard["archive_sha256"] != result["archive_sha256"] or not hard["physical_frames"]:
        errors.append("missing_measured_floor_evidence")
    if not math.isfinite(hard["d_min_m"]) or hard["d_min_m"] < .005:
        errors.append("measured_unknown_clearance_below_5mm")
    if not inputs["input_match"] or result["native_locked_prior_cells"] != parent["native_locked_prior_cells"]:
        errors.append("different_registered_inputs")
    if not inputs["safety_match"] or not verified_before_arm or result["c5_actual_controls"]["errors"]:
        errors.append("safety_owners_or_prearm_evidence_changed")
    if result["moving_contact_frames"] or result["physics_ticks"] != result["expected_physics_ticks"]:
        errors.append("physical_contact_violation_or_incomplete_coverage")
    record = dict(tag=tag, matched=matched, errors=errors, qualified_to_continue=not errors,
                  inputs=inputs, actual_controls=result["c5_actual_controls"], verified_before_arm=verified_before_arm,
                  archive_sha256=result["archive_sha256"], real_measured_d_min_m=hard["d_min_m"],
                  measured_joint_frames=hard["physical_frames"], below_floor_frames=hard["below_h_frames"],
                  complete_physics_ticks=result["physics_ticks"], moving_contact_frames=result["moving_contact_frames"])
    save(output / "metrics" / tag / "postcheck.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("register", "freeze", "prepare", "run", "series", "postcheck"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--scene", choices=("baseline", "height_clutter"), default="baseline")
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    root = args.workspace.resolve()
    rows = register(root)
    if args.operation == "register":
        return print(len(rows), "registered")
    if args.operation == "freeze":
        return print(freeze(root))
    from run_round11_b import arguments, run, tag_for
    row, = [r for r in rows if r["scene"] == args.scene and r["repeat"] == args.repeat]
    if args.operation == "prepare":
        stage = root / STUDY / "612_round11"
        output = stage / "c5r"
        trials = {}
        for r in rows:
            tag = tag_for(r, 1)
            _, cmd, env = arguments(root, output, output / "preregistration.json", r, tag,
                                    renderer_settings=load(stage / "a/gate.json")["launch_env"])
            trials[tag] = dict(command=cmd, environment=env)
        immutable(output / "dry_run.json", dict(trials=trials, gazebo_started=False))
        return print(output / "dry_run.json")
    if args.operation == "postcheck":
        accepted, = [r for r in load(root / STUDY / "612_round11/c5r/attempts" / (tag_for(row,1) + ".json")) if r["valid"]]
        check = postcheck(root, row, accepted)
        print(check["tag"], check["real_measured_d_min_m"], check["errors"])
        return 0 if check["qualified_to_continue"] else 3
    lock = root / STUDY / "612_round11/gazebo_series.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected = rows if args.operation == "series" else [row]
        for r in selected:
            result = run(root, ("c5r", r["group"], r["case"], r["scene"], r["repeat"]))
            print({k: result[k] for k in ("tag", "valid", "reason")}, flush=True)
            if not result["valid"]:
                return 2
            check = postcheck(root, r, result)
            print(check["tag"], check["real_measured_d_min_m"], check["errors"], flush=True)
            if not check["qualified_to_continue"]:
                return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
