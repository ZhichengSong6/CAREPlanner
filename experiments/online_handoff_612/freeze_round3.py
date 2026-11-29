"""Freeze the exact branch sources paired with a compiled round-three diagnostic binary."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from private_runtime import PKG, SOURCES

VIS = Path("src/care_visibility_cdf/scripts")
HEADER = PKG / "include/egocentric_arm_planner"


def freeze(checkout, revision, folder, binary):
    revision = subprocess.check_output(
        ["git", "rev-parse", revision], cwd=checkout, text=True
    ).strip()
    changes = subprocess.check_output(
        ["git", "diff", "--name-only", "bfe255b", revision, "--", "src"],
        cwd=checkout,
        text=True,
    ).splitlines()
    extra = [Path(f) for f in changes if f.endswith((".hpp", ".cpp", ".py"))]
    from install_certified_path import SERVICE, GEOMETRY
    if str(SERVICE) in changes:
        extra.extend([SERVICE, *GEOMETRY])
    if Path("src/care_confidence_map/include/care_confidence_map/tracking_safety.hpp") in extra:
        # The tracker executable also embeds its unchanged entry translation unit.
        extra.append(PKG / "src/trajectory_execution_manager_node.cpp")
    common = [
        VIS / (s + ".py")
        for s in (
            "vbc_blocker_aware_acquisition_impl",
            "vbc_multi_deadline_obligation_impl",
            "candidate_replacement_runtime",
            "replacement_execution_runtime",
        )
    ]
    sources = {}
    for rel in dict.fromkeys([*SOURCES, *common, *extra]):
        value = subprocess.check_output(
            ["git", "show", f"{revision}:{rel}"], cwd=checkout
        )
        target = folder / rel
        if target.exists() and target.read_bytes() != value:
            raise ValueError("Conflicting frozen source " + str(rel))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(value)
        if rel.name == "optimized_trajectory_continuity_node.py":
            target.chmod(0o755)
        sources[str(rel)] = hashlib.sha256(value).hexdigest()
    cpp = (folder / PKG / "src/local_sparse_scp_planner.cpp").read_bytes()
    if cpp != (binary.parent / "local_sparse_scp_planner.cpp").read_bytes():
        raise ValueError("Compiled translation unit differs from the frozen revision")
    record = dict(
        revision=revision,
        files=sources,
        additional_files=[str(x) for x in extra if x not in SOURCES],
        native_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
    )
    dest = folder / "round3_sources.json"
    if dest.exists() and json.loads(dest.read_text()) != record:
        raise ValueError(
            "Use a different snapshot directory for a different deployment"
        )
    dest.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    a = p.parse_args()
    freeze(
        Path(__file__).resolve().parents[2],
        a.revision,
        a.output.resolve(),
        a.native.resolve(),
    )
