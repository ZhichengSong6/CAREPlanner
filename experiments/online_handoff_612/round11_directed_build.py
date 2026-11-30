"""Freeze the grouped 16937 experiment against its original source, safety binaries and forecasts."""

import os
from pathlib import Path
import shutil
import subprocess

from run_round8_regression import STUDY, digest, immutable, load

REVISION = "d55c112"
HANDOFF = {
    "CARE_CERTIFIED_HANDOFF_OVERLAP_SIM_S": "0.06",
    "CARE_CERTIFIED_HANDOFF_P99_SIM_S": "0.363",
    "CARE_CERTIFIED_HANDOFF_PIPELINE": "true",
    "CARE_CERTIFIED_HANDOFF_TRACE": "true",
    "CARE_J1_FINISH_CERTIFIED_PATH": "true",
    "CARE_J1_RECOVER_CERTIFIED_PATH": "true",
}
TRACKER = "trajectory_execution_manager_node"


def copy(source, target):
    if target.is_file() and digest(source) == digest(target):
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(target.suffix + ".copy")
    shutil.copy2(source, temp)
    os.replace(temp, target)


def freeze(workspace, checkout):
    from blind_directed_prediction import algorithm_sources

    stage = workspace / STUDY / "612_round11"
    out = stage / "d"
    previous = stage.parent / "612_round10/j1/i3c"
    historical = load(previous / "deployment_revision.json")
    previous_reg = load(previous / "preregistration.json")
    archive = Path(historical["snapshot"])
    original = load(archive / "round3_sources.json")
    if digest(archive / "round3_sources.json") != historical["source_manifest_sha256"]:
        raise ValueError("Historical 16937 source manifest changed")
    c611 = load(stage / "b/build/611/native.json")
    ctree = Path(c611["source_tree"])
    pristine = workspace / ".runtime_tmp/c621_sources/611"
    real = workspace / ".runtime_tmp/c620cclutter1/baseline/fixed/runtime"
    dest = workspace / ".runtime_tmp/c621_build/R9_directed"
    tree, safety = dest / "tree", dest / "safety"
    changed, before = {}, {}
    for rel, expected in original["files"].items():
        if digest(archive / rel) != expected or digest(real / rel) != expected:
            raise ValueError("Registered source differs from its actually deployed original: " + rel)
        copy(archive / rel, tree / rel)
    scripts = "src/egocentric_arm_planner/scripts/"
    updated = {
        scripts + "certified_path_runtime.py", scripts + "certified_path_search.py",
        scripts + "certified_handoff_groups.py", "src/care_visibility_cdf/scripts/viewpoint_goal.py",
    }
    for rel, expected in c611["changed_sources"].items():
        if rel in updated:
            continue
        if digest(ctree / rel) != expected:
            raise ValueError("A6/C1 build has changed: " + rel)
        old, here = pristine / rel, real / rel
        if old.exists() != here.exists() or (old.is_file() and digest(old) != digest(here)):
            raise ValueError("This native clock patch needs a distinct original: " + rel)
        before[rel] = digest(old) if old.is_file() else None
        copy(ctree / rel, tree / rel)
        changed[rel] = expected
    for rel in sorted(updated):
        raw = subprocess.check_output(["git", "show", REVISION + ":" + rel], cwd=checkout)
        compiled = tree / rel
        compiled.parent.mkdir(parents=True, exist_ok=True)
        compiled.write_bytes(raw)
        before[rel] = original["files"].get(rel)
        changed[rel] = digest(compiled)
    # R9's tracker implements the actual certified-path switch. Its compiled
    # source differs from the ordinary 611 tracker, while the map/selector
    # match the historical scientific source before the A6 timer changes.
    prior_safety = Path(historical["safety_native"])
    old_safety = load(prior_safety / "build.json")
    executor = "devel/lib/egocentric_arm_planner/" + TRACKER
    binaries = dict(c611["binaries"])
    binaries[executor] = dict(file=str(prior_safety / TRACKER), sha256=old_safety["binaries"][TRACKER])
    for name, sha in old_safety["binaries"].items():
        if digest(prior_safety / name) != sha:
            raise ValueError("Historical safety deployment differs: " + name)
    for rel, item in binaries.items():
        if digest(Path(item["file"])) != item["sha256"]:
            raise ValueError("Registered native differs: " + rel)
        if Path(rel).name in old_safety["binaries"]:
            copy(Path(item["file"]), safety / Path(rel).name)
    for rel, sha in old_safety["sources"].items():
        if digest(archive / rel) != sha:
            raise ValueError("Previous safety compiler source changed: " + rel)
    safety_record = dict(sources={rel:digest(tree / rel) for rel in old_safety["sources"]},
                         binaries={name:digest(safety / name) for name in old_safety["binaries"]})
    immutable(safety / "build.json", safety_record)
    planner = next(Path(item["file"]) for rel,item in binaries.items() if rel.endswith("/local_sparse_scp_planner_node"))
    files = sorted(set(original["files"]) | set(changed))
    snapshot = dict(revision=REVISION, files={rel:digest(tree / rel) for rel in files},
                    additional_files=sorted(set(original["additional_files"]) | set(changed)), native_sha256=digest(planner))
    immutable(tree / "round3_sources.json", snapshot)
    native = dict(pipeline="R9_directed", source_tree=str(tree), binaries=binaries,
                  pristine_sha256=original["files"], changed_sources=changed, original_sha256=before,
                  source_manifest_sha256=digest(archive / "round3_sources.json"),
                  A6_C1_native_sha256=digest(stage / "b/build/611/native.json"),
                  generating_revision=REVISION)
    immutable(out / "native.json", native)
    history = load(out / "q1_preregistration.json")
    rows, forecasts = [], []
    for index, (old, group) in enumerate(zip(previous_reg["forecasts"], history["results"]), 1):
        grouped = out / "registered" / (old["source_tag"] + "_16937.json")
        original_profile = Path(old["profile"])
        if (old["target_flat"] != 16937 or digest(original_profile) != old["profile_sha256"] or
                old["profile_sha256"] != group["source_profile_sha256"] or
                digest(Path(old["prediction"])) != old["prediction_sha256"] or
                old["first_predicted_fused_s"] != group["original_prediction_s"] or
                not group["active_knots_identical"] or group["new_segments"] != 9 or
                min(group["retained_overlap_s"]) < .06 or len(load(grouped)["segments"]) != 9):
            raise ValueError("Original forecast or full path geometry does not match the grouped study")
        forecasts.append(dict(old, execution_profile=str(grouped), execution_profile_sha256=digest(grouped)))
        rows.append(dict(stage="d", kind="directed", group="D", case="014", scene="height_clutter",
                         seed=old["seed"], repeat=index, pipeline="R9_directed", known_ground=False))
    if len(forecasts) != 3:
        raise ValueError("The three separate registered 16937 forecasts are required")
    immutable(out / "preregistration.json", dict(previous_reg, forecasts=forecasts, rows=rows,
              historical_registration_sha256=digest(previous / "preregistration.json"),
              original_geometry_and_forecasts_sha256=digest(out / "q1_preregistration.json"),
              controls=HANDOFF, required_handoffs_per_window=8, required_sim_seconds=60))
    revision = dict(historical, planner=str(planner), planner_sha256=digest(planner),
                    snapshot=str(tree), source_manifest_sha256=digest(tree / "round3_sources.json"),
                    snapshot_revision=REVISION, safety_native=str(safety), binaries=safety_record["binaries"],
                    finish_registered_path=True, recover_registered=True, native_source_manifest=str(out / "native.json"),
                    native_source_manifest_sha256=digest(out / "native.json"))
    immutable(out / "deployment_revision.json", revision)
    blind = load(previous / "blind_protocol.json")
    immutable(out / "blind_protocol.json", dict(blind, registrations_sha256=digest(out / "preregistration.json"),
              historical_protocol_sha256=digest(previous / "blind_protocol.json"), algorithm_files=algorithm_sources(),
              required_handoffs=8, ownership="Latch only the first genuine same-token target write; keep all stops, leases and the complete audit on every segment."))
    return revision
