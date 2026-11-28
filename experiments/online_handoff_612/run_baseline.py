"""Repeat the two original 611 case014 windows in private, same-seed deployments."""

import argparse
import fcntl
import os
import shutil
import sys
from pathlib import Path


def run(workspace, tag, scene, stage, native):
    lock_dir = workspace / ".runtime_tmp"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / (tag + ".run.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_window(workspace, tag, scene, stage, native)


def run_window(workspace, tag, scene, stage, native):
    study = workspace / "experiments/unknown_task_lookahead_20261117"
    sys.path[:0] = [str(study / "revisions/terminal_brake_followup"), str(study)]
    from run_empty_scene_control import prepare_control
    from run_realtime_timing_diagnostic import digest, launch_diagnostic, read, save

    folder = workspace / ".runtime_tmp" / tag
    changes = {
        "CARE_HANDOFF_TIMING": "false" if stage == "baseline" else "true",
        "CARE_REPLACEMENT_DEDICATED_TICK": "true"
        if stage in ("p1a", "dispatch")
        else "false",
        "CARE_REPLACEMENT_GRANT_DISPATCH": "true" if stage == "dispatch" else "false",
    }
    receipt = folder / "baseline/runs" / (tag + ".json")
    if receipt.is_file():
        prior = read(receipt)
        if (
            prior.get("status") == "COMPLETE"
            and prior.get("configuration")
            == ("baseline" if scene == "empty" else "height_clutter")
            and all(
                prior.get("actual_environment", {}).get(key, "false") == value
                for key, value in changes.items()
            )
        ):
            return receipt
        raise ValueError(
            "This tag already belongs to a different or unfinished window: " + tag
        )
    manifest_path = folder / "control_manifest.json"
    if not manifest_path.exists():
        folder, _ = prepare_control(611, tag)
    manifest = read(manifest_path)
    window = dict(
        manifest["original"],
        tag=tag,
        configuration="baseline" if scene == "empty" else "height_clutter",
    )
    protocol = read(folder / "protocol.json")
    protocol["windows"] = [window]
    save(folder / "protocol.json", protocol)
    deployment = read(folder / "deployment.json")
    deployment["benchmark_protocol_sha256"] = digest(folder / "protocol.json")
    save(folder / "deployment.json", deployment)
    runtime = folder / "baseline/fixed/runtime"
    for path, expected in manifest["native_and_online_sources"].items():
        if digest(runtime / path) != expected:
            raise ValueError("611 source mismatch: " + path)
    actual_world = Path(
        read(runtime.parent / "scenes.json")["configurations"][window["configuration"]][
            "world"
        ]
    )
    save(
        folder / "comparison.json",
        dict(
            reference_tag=manifest["original"]["tag"],
            case=window["case"],
            scene=scene,
            seed=window["seed"],
            world_sha256=digest(actual_world),
            reference_sources=manifest["native_and_online_sources"],
        ),
    )
    if stage in ("p0", "p1a", "dispatch"):
        from private_runtime import install, SOURCES, NATIVE

        if native is None or not native.is_file():
            raise ValueError("Provide the compiled 612 planner binary for P0")
        checkout = Path(__file__).resolve().parents[2]
        install(runtime, checkout, native.resolve())
        binaries = [
            Path(subdir) / entry
            for subdir in [
                "devel/.private/egocentric_arm_planner/lib/egocentric_arm_planner",
                "devel/lib/egocentric_arm_planner",
            ]
            for entry in [NATIVE, "optimized_trajectory_continuity_node.py"]
        ]
        changed = [*SOURCES, *binaries, Path("devel/setup.bash")]
        if stage in ("p1a", "dispatch"):
            for name in (
                "vbc_blocker_aware_acquisition_impl.py",
                "vbc_multi_deadline_obligation_impl.py",
                "candidate_replacement_runtime.py",
                "replacement_execution_runtime.py",
            ):
                relative = Path("src/care_visibility_cdf/scripts") / name
                dest = runtime / relative
                # The frozen launcher starts the R1 Python entry from this private source tree.
                tmp = dest.with_suffix(".new")
                shutil.copy2(checkout / relative, tmp)
                os.replace(tmp, dest)
                if digest(dest) != digest(checkout / relative):
                    raise ValueError("Private R1 runtime source differs: " + name)
                changed.append(relative)
        base = Path("outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime")
        for group in ("files", "entry_files", "binaries"):
            records = deployment.get(group, [])
            if not isinstance(records, list):
                continue
            for item in records:
                if not isinstance(item, dict) or not "path" in item:
                    continue
                path = Path(item["path"])
                if base not in path.parents:
                    continue
                relative = path.relative_to(base)
                if relative in changed:
                    item.update(
                        path=str((runtime / relative).relative_to(workspace)),
                        sha256=digest(runtime / relative),
                    )
        deployment["handoff_612_changes"] = {
            str(rel): digest(runtime / rel) for rel in changed
        }
        save(folder / "deployment.json", deployment)
    return launch_diagnostic(folder, window, changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--scene", choices=["clutter", "empty"], required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--stage", choices=["baseline", "p0", "p1a", "dispatch"], default="baseline"
    )
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    if not args.tag.isalnum() or len(args.tag) > 26:
        parser.error("Use a short alphanumeric ROS run tag.")
    print(
        run(args.workspace.resolve(), args.tag, args.scene, args.stage, args.native),
        flush=True,
    )
