"""Register the original phase-E, 611 and round-ten comparisons from archived inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from run_round8_regression import STUDY, digest, immutable, load


SEED = 2026112620
BASE = "b52b998"
PHASE = Path("experiments/phase_e_static_baseline_20261030")
UNKNOWN = Path("outputs/r1_unknown_task_lookahead_20261117")
GROUPS = {
    "B0": ("phase_e", True),
    "B0s": ("phase_e", True),
    "B1": ("phase_e", False),
    "B2": ("611", False),
    "B3": ("611", True),
    "B4": ("F1_F2", False),
    "B5": ("G2_H1_cap", False),
    "B6": ("G2_H1_cap", True),
}
DEV_TASKS = (("010", "baseline"), ("007", "detour_box"))
GROUND_FILE = Path("src/egocentric_arm_planner/config/known_ground_geometry.json")
GROUND_FLAGS = ("CARE_KNOWN_GROUND_ENABLED", "CARE_ANALYTIC_GROUND_APPLY")
GROUND_PATHS = ("CARE_KNOWN_GROUND_FILE", "CARE_ANALYTIC_GROUND_FILE")


def contents(path):
    actual = path if path.is_file() else Path(str(path) + ".gz")
    raw = actual.read_bytes()
    data = gzip.decompress(raw) if actual.suffix == ".gz" else raw
    return data, dict(
        path=str(actual),
        stored_sha256=hashlib.sha256(raw).hexdigest(),
        uncompressed_sha256=hashlib.sha256(data).hexdigest(),
    )


def json_file(path):
    data, receipt = contents(path)
    return json.loads(data), receipt


def select_history(study, case, scene, expected_rows):
    obj, results = json_file(study / "results.json")
    matches = [
        r for r in obj["windows"] if (r["case"], r["configuration"]) == (case, scene)
    ]
    if len(matches) != expected_rows:
        raise ValueError(
            f"{case}/{scene} expected {expected_rows} records in {study}, got {len(matches)}"
        )
    records = []
    for r in matches:
        actual, source = json_file(study / "baseline/runs" / (r["tag"] + ".json"))
        result = actual["result"]
        if (
            r.get("status", "COMPLETE") != "COMPLETE"
            or r["returncode"] != 0
            or actual["status"] != "COMPLETE"
            or not result["valid_window"]
            or result["archive_sha256"] != r["result"]["archive_sha256"]
        ):
            raise ValueError(
                "Historical outcome cannot be tied to a valid archive " + r["tag"]
            )
        env = actual["actual_environment"]
        records.append(
            dict(
                tag=r["tag"],
                case=case,
                scene=scene,
                seed=r["seed"],
                strict_success=result["strict_success"],
                task_success=result["task_success"],
                archive_sha256=result["archive_sha256"],
                receipt=source,
                actual_ground={k: env.get(k) for k in (*GROUND_FLAGS, *GROUND_PATHS)},
                research_profile=env.get("CARE_RESEARCH_PROFILE"),
                tracking_wall_s=result.get("task_wall_budget_s"),
            )
        )
    if len({x["archive_sha256"] for x in records}) != len(records):
        raise ValueError("Repeated archive in historical enrollment")
    return dict(
        results=results,
        records=records,
        strict=sum(x["strict_success"] for x in records),
        total=len(records),
    )


def schedule(historical_seed):
    rows = []
    for repeat in (1, 2, 3):
        for group, (pipeline, ground) in GROUPS.items():
            rows.append(
                dict(
                    stage="b",
                    kind="main",
                    group=group,
                    case="014",
                    scene="baseline",
                    repeat=repeat,
                    seed=historical_seed if group == "B0s" else SEED,
                    pipeline=pipeline,
                    known_ground=ground,
                )
            )
        for case, scene in DEV_TASKS:
            for group in ("B0", "B5"):
                pipeline, ground = GROUPS[group]
                rows.append(
                    dict(
                        stage="b",
                        kind="development",
                        group=group,
                        case=case,
                        scene=scene,
                        repeat=repeat,
                        seed=SEED,
                        pipeline=pipeline,
                        known_ground=ground,
                    )
                )
        for scene in ("baseline", "height_clutter"):
            rows.append(
                dict(
                    stage="c5",
                    kind="liveness" if scene == "height_clutter" else "main",
                    group="C5",
                    case="014",
                    scene=scene,
                    repeat=repeat,
                    seed=SEED,
                    pipeline="G2_H1_cap_C",
                    known_ground=False,
                )
            )
    return rows


def verify_ground(env, enabled, expected_file):
    settings = dict((k, env.get(k)) for k in (*GROUND_FLAGS, *GROUND_PATHS))
    if any(settings[k] != str(enabled).lower() for k in GROUND_FLAGS):
        raise ValueError(
            "The actual child ground branches differ from their registration"
        )
    if enabled:
        for key in GROUND_PATHS:
            if not settings[key] or digest(Path(settings[key])) != digest(
                expected_file
            ):
                raise ValueError(f"Wrong active ground geometry supplied to {key}")
    else:
        # A disabled ground file can still be read and partition visibility in the mapper.
        if any(settings[k] for k in GROUND_PATHS):
            raise ValueError(
                "Disabled experiment still supplied an analytic ground geometry"
            )
    if env.get("CARE_RESEARCH_PROFILE") != "nominal_plane_point_v1":
        raise ValueError("Registered point geometry contract differs")
    return settings


def register(workspace, checkout):
    out = workspace / STUDY / "612_round11"
    near = workspace / "outputs/r1_near_prefix_observation_20261106"
    nov = workspace / "outputs/r1_full48_repaired_20261110"
    recent = workspace / UNKNOWN
    rt = recent / "baseline/fixed/runtime"
    phase = checkout / PHASE
    historical = select_history(nov, "014", "baseline", 1)
    historical_seed = historical["records"][0]["seed"]
    if historical_seed != 20267014:
        raise ValueError("Historical seed changed")
    tasks = dict(
        empty=select_history(near, *DEV_TASKS[0], 3),
        obstacle=select_history(nov, *DEV_TASKS[1], 3),
    )
    if any(3 * r["strict"] < 2 * r["total"] for r in tasks.values()):
        raise ValueError("Ineligible historical development task")
    geometry = rt / GROUND_FILE
    verify_ground(
        dict(
            historical["records"][0]["actual_ground"],
            CARE_RESEARCH_PROFILE=historical["records"][0]["research_profile"],
        ),
        True,
        geometry,
    )
    method = load(recent / "full48_sensing_arrival_611_method.json")
    archived = next(x for x in method["windows"] if x["tag"].endswith("_matched"))
    if (archived["case"], archived["seed"]) != ("014", SEED):
        raise ValueError("611 reference changed")
    native_files = [
        x
        for x in method["sources"]
        if x["path"].startswith(str((rt).relative_to(workspace)) + "/")
    ]
    for item in native_files:
        if digest(workspace / item["path"]) != item["sha256"]:
            raise ValueError("611 source drift: " + item["path"])
    r10 = workspace / STUDY / "612_round10/j1/i3a"
    deployment = load(r10 / "deployment.json")
    source = load(phase / "source_manifest.json")
    launch_files = {
        s: digest(phase / s)
        for s in (
            "source_manifest.json",
            "release_provenance.json",
            "demo/runtime.json",
            "template/fixed/run_study.py",
        )
    }
    native_ground = {}
    for rel in (
        "src/care_confidence_map/src/confidence_map_node.cpp",
        "src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp",
        "src/care_confidence_map/src/predicted_vbc_auditor_node.cpp",
        "src/egocentric_arm_planner/src/primitive_observation_guard.cpp",
        "src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py",
    ):
        native_ground[rel] = {
            "phase_e": next(s["sha256"] for s in source["files"] if s["path"] == rel),
            "611": digest(rt / rel),
        }
    base = subprocess.check_output(
        ["git", "rev-parse", BASE], cwd=checkout, text=True
    ).strip()
    hist = dict(
        base_revision=base,
        phase_e=dict(
            runtime_revision=source["runtime_revision"],
            publish_scope=source["scope"],
            files=launch_files,
        ),
        november_10=dict(
            study=str(nov),
            candidate=load(nov / "protocol.json")["candidate"],
            protocol_sha256=digest(nov / "protocol.json"),
            historical_014=historical,
        ),
        development=tasks,
        version_611=dict(
            source_count=len(native_files),
            source_manifest_sha256=digest(
                recent / "full48_sensing_arrival_611_method.json"
            ),
            original=archived,
            native_inputs=native_files,
        ),
        round10=dict(
            deployment_sha256=digest(r10 / "deployment.json"),
            runner_sha256=digest(r10 / "runner.json"),
            approved_model_sha256=deployment["approved_unified_sha256"],
            groups=deployment["groups"],
        ),
        geometry_sha256=digest(geometry),
        ground_consumer_sources=native_ground,
    )
    immutable(out / "b" / "historical_sources.json", hist)
    rows = schedule(historical_seed)
    for stage in ("b", "c5"):
        subset = [r for r in rows if r["stage"] == stage]
        immutable(
            out / stage / "preregistration.json",
            dict(
                history_sha256=digest(out / "b/historical_sources.json"),
                experiment_plan_sha256=digest(out / "round11_plan.md"),
                simulation_budget_s=60,
                minimum_rtf=0.9,
                full_world_contacts=True,
                rows=subset,
            ),
        )
    return hist


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    register(args.workspace.resolve(), Path(__file__).resolve().parents[2])
