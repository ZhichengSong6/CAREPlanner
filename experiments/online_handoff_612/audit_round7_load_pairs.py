#!/usr/bin/env python3
"""Compare the actual deployed inputs of the three case014 host-load repeats."""

import argparse
import hashlib
import json
from pathlib import Path


WRAPPERS = {
    "devel/.private/egocentric_arm_planner/lib/egocentric_arm_planner/"
    "optimized_trajectory_continuity_node.py",
    "devel/lib/egocentric_arm_planner/optimized_trajectory_continuity_node.py",
    "devel/setup.bash",
}
HASHES = (
    "round3_source_revision", "source_manifest_sha256", "R1_node_sha256",
    "client_binary_sha256", "worker_sha256", "calibrated_controller_sha256",
    "cost_performance_sha256",
)


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized_artifact(path, archive_hash, runtime, relative):
    content = path.read_bytes()
    raw = sha(content)
    if raw != archive_hash:
        raise ValueError(f"Archived digest disagrees with deployed file {path}")
    if relative in WRAPPERS:
        root_bytes = str(runtime).encode()
        if root_bytes not in content:
            raise ValueError(f"Missing private root in launch wrapper {path}")
        content = content.replace(root_bytes, b"@PRIVATE_RUNTIME@")
    return {"archive_sha256": raw, "comparable_sha256": sha(content)}


def different(old, new):
    return {
        k: {"original": old.get(k), "repeat": new.get(k)}
        for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)
    }


def inputs(workspace, tag):
    folder = workspace / ".runtime_tmp" / tag
    runtime = folder / "baseline/fixed/runtime"
    receipt_path = folder / "baseline/runs" / f"{tag}.json"
    receipt = read(receipt_path)
    deployed = read(folder / "deployment.json")
    protocol_path = folder / "protocol.json"
    if sha(protocol_path.read_bytes()) != deployed["benchmark_protocol_sha256"]:
        raise ValueError(f"Protocol changed after deployment in {tag}")
    window, = read(protocol_path)["windows"]
    if window.pop("tag") != tag or receipt["tag"] != tag or receipt["status"] != "COMPLETE":
        raise ValueError(f"Deployment has no completed matching task for {tag}")
    env = receipt["actual_environment"]
    source = read(folder / "comparison.json")
    scenes = read(Path(env["CARE_STATIC_SCENE_JSON"]))
    world = Path(scenes["configurations"][env["CARE_STATIC_SCENE_ID"]]["world"])
    actual_world = sha(world.read_bytes())
    if actual_world != source["world_sha256"]:
        raise ValueError(f"Retained world differs from the deployment for {tag}")
    if not (window["seed"] == source["seed"] == int(env["CARE_SIM_SEED"])):
        raise ValueError(f"Conflicting case seed for {tag}")
    artifacts = {
        rel: normalized_artifact(runtime / rel, recorded, runtime, rel)
        for rel, recorded in deployed["handoff_612_changes"].items()
    }
    inventory = {
        group: {v["path"].replace(tag, "@TRIAL@"): v["sha256"] for v in deployed[group]}
        for group in ("entry_files", "binaries", "interpreters")
    }
    return dict(
        tag=tag, seed=window["seed"], case=window["case"], world_sha256=actual_world,
        world=str(world), protocol_window=window,
        actual_environment={k: str(v).replace(tag, "@TRIAL@") for k, v in env.items()},
        program={key: deployed[key] for key in HASHES}, inventory=inventory,
        patched_artifacts=artifacts, shutdown=read(folder / "supervisor.cleanup.json"),
        protocol_source=str(protocol_path), deployment_source=str(folder / "deployment.json"),
        task_receipt_source=str(receipt_path), task_receipt_sha256=sha(receipt_path.read_bytes()),
    )


def compare(old, new):
    core = ("seed", "case", "world_sha256")
    counts = {group: len(old["inventory"][group]) for group in old["inventory"]}
    files_old = {k: v["comparable_sha256"] for k, v in old["patched_artifacts"].items()}
    files_new = {k: v["comparable_sha256"] for k, v in new["patched_artifacts"].items()}
    details = {
        "case_seed_world": different({k: old[k] for k in core}, {k: new[k] for k in core}),
        "protocol_window": different(old["protocol_window"], new["protocol_window"]),
        "actual_environment": different(old["actual_environment"], new["actual_environment"]),
        "program": different(old["program"], new["program"]),
        "patched_artifacts": different(files_old, files_new),
        **{k: different(old["inventory"][k], new["inventory"][k]) for k in counts},
    }
    return dict(
        original=old["tag"], clean_repeat=new["tag"], seed=old["seed"],
        world_sha256=old["world_sha256"], verified_same=not any(details.values()),
        differences=details, inventory_counts=counts, actual_environment_keys=len(old["actual_environment"]),
        physically_rehashed_files=len(files_old),
        normalized_private_wrappers=sorted(WRAPPERS),
        before_source=old["task_receipt_source"], after_source=new["task_receipt_source"],
    )


def report(workspace, groups_path, output):
    groups = read(groups_path)
    originals = groups["original_with_calibration_processes"]
    clean = groups["three_clean_load_controls"]
    old_by_key = {tag.split("retry")[0]: tag for tag in originals}
    pairs = []
    evidence = {}
    for tag in clean:
        base = tag.replace("clean", "", 1).split("retry")[0]
        old = old_by_key[base]
        for t in (old, tag):
            evidence[t] = inputs(workspace, t)
        pairs.append(compare(evidence[old], evidence[tag]))
    result = dict(
        source_cohorts=str(groups_path), all_three_pairs_complete=len(pairs) == 3,
        all_recorded_pairs_match=all(p["verified_same"] for p in pairs) if pairs else None,
        scope="Actual case, scene, seed, full protocol window, all recorded environment values,"
              " stage-patched deployed files, controller and archived binary inventories.",
        path_normalization="Only the per-run tag in recorded paths/environment strings and the exact"
                           " private runtime prefix in three generated shell entry points are replaced.",
        pairs=pairs, evidence=evidence,
    )
    tmp = output.with_suffix(".writing")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--cohorts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = report(args.workspace.resolve(), args.cohorts.resolve(), args.output)
    for pair in result["pairs"]:
        print(pair["original"], pair["clean_repeat"], pair["verified_same"])
