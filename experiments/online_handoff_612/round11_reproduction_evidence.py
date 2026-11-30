"""Read the source, parameter, and live map receipts from the actual November 10 empty case014."""

import argparse
from pathlib import Path
import re
from zipfile import ZipFile

from round11_protocol import GROUND_FLAGS, GROUND_PATHS, json_file
from run_round8_regression import STUDY, digest, immutable


def recover(workspace):
    study = workspace / "outputs/r1_full48_repaired_20261110"
    tag = "v2_b48_1109_base_014"
    result, record = json_file(study / "baseline/runs" / (tag + ".json"))
    manifest, version = json_file(Path(result["runtime_manifest"]))
    archive = (
        study
        / "baseline/fixed/runtime"
        / ("CAREPlanner_C5_RESULT_phase_e_goal_014_live_" + tag + ".zip")
    )
    if digest(archive) != result["result"]["archive_sha256"]:
        raise ValueError("The original archive receipt no longer matches")
    with ZipFile(archive) as z:
        files = ("logs/controlled.log", "logs/common_runner.log")
        native = {}
        for name in files:
            rows = z.read(name).decode(errors="replace").splitlines()
            native[name] = [
                dict(line=i, text=re.sub(r"\x1b\[[0-9;]*m", "", s))
                for i, s in enumerate(rows, 1)
                if "INITIAL TRUSTED-FREE REGION LOCKED:" in s
                or "current_body_prior refreshed: reason=" in s
                or "ray_observation_topic: /care_planner/perception/tof_ray_observations"
                in s
                or "/confidence_map_node/current_body_prior/link_inflation_radius/" in s
                or "confidence_map_config=" in s
            ]
    locked = [
        x["text"]
        for x in native[files[0]]
        if "INITIAL TRUSTED-FREE REGION LOCKED" in x["text"]
    ]
    if len(locked) != 1:
        raise ValueError("Ambiguous initial robot prior")
    paths = (
        "scripts/run_phase_e_case001_r1_mainline.sh",
        "src/care_confidence_map/config/confidence_map_static_box_ray.yaml",
    )
    agreement = {}
    for rel in paths:
        orig = study / "baseline/fixed/runtime" / rel
        registered = manifest["runtime/" + rel]
        if (
            digest(orig) != registered
            or digest(
                workspace / ".runtime_tmp/c621_phasee_release/fixed/runtime" / rel
            )
            != registered
        ):
            raise ValueError("Source and parameter evidence no longer agree")
        agreement[rel] = registered
    out = dict(
        tag=tag,
        seed=20267014,
        archive=str(archive),
        archive_sha256=digest(archive),
        run_receipt=record,
        manifest=version,
        matched_publication_sources=agreement,
        actual_environment={
            k: result["actual_environment"][k] for k in (*GROUND_FLAGS, *GROUND_PATHS)
        },
        native_source_rows=native,
        initial_known_refresh_cells=int(
            re.search(r"updated_cells=(\d+)", locked[0])[1]
        ),
        point_update_topic="/care_planner/perception/tof_ray_observations",
        user_common_cold_start_cells=291,
        experimental_source_topic="/care_planner/perception/valid_interval_tof_rays",
    )
    immutable(workspace / STUDY / "612_round11/b/nov10_actual_map.json", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    recover(parser.parse_args().workspace.resolve())
