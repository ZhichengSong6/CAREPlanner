"""Pair the best certified view motion with each original G5 starting map, joint pose and raw packet clock."""

import argparse
from pathlib import Path
from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract
from h4_route_replay import verify
from h4_scene import Scene
from h4_view_search import MODES
from oracle_exploration import read


def run(scene, contract):
    folder = scene.out / scene.scene
    rows = []
    for m in MODES:
        moves = folder / (contract.name + "_" + m) / "fastest_first_write_moves.json"
        if not moves.exists():
            continue
        for entry in scene.map_info["source_windows"]:
            tag = entry["tag"]
            scene.load_source_clock(tag)
            p = (
                folder
                / "source_paired"
                / (contract.name + "_" + m + "_" + tag + ".json")
            )
            p.parent.mkdir(exist_ok=True, parents=True)
            report = verify(scene, contract, m, read(moves), p)
            rows.append(
                dict(
                    tag=tag,
                    mode=m,
                    q0=scene.q0.tolist(),
                    source_map_ns=entry["grid_header_ns"],
                    clock_sha256=sha(scene.clock_path),
                    first_external_free_s=report["first_external_target_free_s"],
                    first_fused_free_s=report["first_external_target_fused_s"],
                    all_head_physical_s=report["steps"][-1][
                        "all_heads_observed_at_end_s"
                    ],
                    all_head_settled_s=report["final_s"],
                    witness_file=str(p.relative_to(folder)),
                    witness_sha256=sha(p),
                )
            )
    save_json(folder / (contract.name + "_source_paired_free_writes.json"), rows)
    print(
        contract.name,
        [
            (r["tag"], r["mode"], r["first_external_free_s"], r["all_head_settled_s"])
            for r in rows
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--phase-table", type=Path)
    a = p.parse_args()
    s = Scene(a.workspace, "height_clutter")
    run(s, Contract(s, a.phase_table))
