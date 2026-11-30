"""Bind the frozen C5r binary to its source-only patch and original C5 wire replays."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

from c_intervention_provenance import file_hash
from c_stage_report import read, registered, STUDY
from run_round8_regression import immutable


CPP = Path("src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp")
HEADER = Path(
    "src/egocentric_arm_planner/include/egocentric_arm_planner/solver_margin_bounds.hpp"
)
REV = "c4a1cd5e2e2e3a0c93d943dfdaf98231f296c35e"
BINARY = "local_sparse_scp_planner_node"


def build_receipt(root, checkout, c4r):
    previous = root / ".runtime_tmp/c621_c4_compile"
    current = root / ".runtime_tmp/c621_c4r_compile"
    rels = [str(CPP), str(HEADER)]
    delta = subprocess.check_output(
        ["git", "diff", REV + "^", REV, "--", *rels], cwd=checkout
    )
    if delta != (current / "changes.patch").read_bytes():
        raise ValueError("Compiled patch differs from the committed C4 interval repair")
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        for name in rels:
            f = scratch / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes((previous / "tree" / name).read_bytes())
        subprocess.run(
            ["patch", "--batch", "--fuzz=0", "-p1"],
            cwd=temp,
            input=delta,
            stdout=subprocess.PIPE,
            check=True,
        )
        if any(file_hash(scratch / f) != file_hash(current / "tree" / f) for f in rels):
            raise ValueError(
                "Patched original source does not reproduce the actual compiled input"
            )
    info = read(current / "native" / (BINARY + ".json"))
    before = read(previous / "native" / (BINARY + ".json"))
    binary = current / "native" / BINARY
    if file_hash(binary) != info["sha256"] or info["sources"][str(CPP)] != file_hash(
        current / "tree" / CPP
    ):
        raise ValueError(
            "C4r compiler receipt differs from staged source or machine code"
        )
    if any(info[k] != before[k] for k in ("flags_sha256", "link_recipe_sha256")) or any(
        before["sources"].get(k) != v
        for k, v in info["sources"].items()
        if k != str(CPP)
    ):
        raise ValueError(
            "A compiler input other than the registered solver change differs"
        )
    sources = {
        name: dict(
            file=str(current / "tree" / name),
            sha256=file_hash(current / "tree" / name),
            previous_sha256=file_hash(previous / "tree" / name),
        )
        for name in rels
    }
    record = dict(
        revision=REV,
        sources=sources,
        binary=str(binary),
        binary_sha256=info["sha256"],
        original_native_binary_sha256=before["sha256"],
        compiler_sha256=file_hash(current / "native" / (BINARY + ".json")),
        flags_sha256=info["flags_sha256"],
        link_recipe_sha256=info["link_recipe_sha256"],
        patch_file=str(current / "changes.patch"),
        patch_sha256=file_hash(current / "changes.patch"),
    )
    file = c4r / "native_build.json"
    immutable(file, record)
    return file


def publish(root, checkout):
    directory = root / STUDY
    out = directory / "c/c4r"
    build = build_receipt(root, checkout, out)
    cases, _ = registered(directory)
    tags = [
        x["accepted"]["tag"]
        for x in cases
        if x["spec"]["group"] == "C5" and x["accepted"]
    ]
    if len(tags) != 6:
        raise ValueError("Original six registered, armed C5 windows required")
    counts = Counter()
    per_window = {}
    for tag in sorted(tags):
        file = directory / "c/c4_sample_comparison" / (tag + ".json")
        r = read(file)
        if (
            r["input_archive_sha256"]
            != read(directory / "c/inputs" / (tag + ".json"))["archive_sha256"]
        ):
            raise ValueError("Source arc identity differs for " + tag)
        counts.update(r["counts"])
        per_window[tag] = dict(sha256=file_hash(file), counts=r["counts"])
    geometry = {
        case: read(out / "geometry_validation" / (case + ".json"))
        for case in ("c620agempty1", "c620agclutter1retry1")
    }
    n = counts["refused"]
    exact = all(
        counts[k] == n
        for k in (
            "final_wire_pure_check_same_class",
            "reconstructed_native_interval_reserve_matches",
            "reconstructed_native_interval_stop_matches",
            "solver_knot_test",
        )
    )
    proved = all(
        j["signed_interval_initial_and_interior_crossing"]
        and j["max_production_distance_error_m"] < 1e-9
        for j in geometry.values()
    )
    gate = dict(
        qualified=bool(
            n
            and exact
            and proved
            and counts["terminal_witness_mixed_components_select_larger_bin"] > 0
        ),
        native_build_sha256=file_hash(build),
        source_revision=REV,
        original_windows=per_window,
        native_test_source_sha256=file_hash(
            checkout / "experiments/online_handoff_612/test_c4_solver_margin.cpp"
        ),
        original_terminal_wires=n,
        counts=dict(counts),
        geometry_crosscheck=geometry,
        gate_scope="Reconstruction of both calibrated stop distance and full reserve on every original C5 refusal, same native class, same adaptive geometry subinterval. Actual compiled QP inequalities bound initial and inner componentwise changing velocities. Old proposals may now be excluded; outcomes of a re-solve require field measurement.",
    )
    immutable(out / "replay_gate.json", gate)
    return gate


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    result = publish(p.parse_args().root, Path(__file__).resolve().parents[2])
    print(
        json.dumps(
            {
                "qualified": result["qualified"],
                "terminal_wires": result["original_terminal_wires"],
                "native_build_sha256": result["native_build_sha256"],
            },
            sort_keys=True,
        )
    )
