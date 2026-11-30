"""Prepare the published phase-E tree from checksum-matched sources, without starting ROS."""

import argparse
import gzip
import hashlib
import importlib.util
from pathlib import Path
import sys

from round11_protocol import PHASE
from run_round8_regression import STUDY, digest, immutable, load


def restore(workspace, checkout):
    package = checkout / PHASE
    output = workspace / ".runtime_tmp/c621_phasee_release"
    receipt = workspace / STUDY / "612_round11/b/phase_release.json"
    if receipt.exists():
        data = load(receipt)
        if data["prepared_sha256"] != digest(output / "preparation.json"):
            raise ValueError("Changed phase-E preparation receipt")
        return output
    sys.path.insert(0, str(package))
    spec = importlib.util.spec_from_file_location(
        "round11_frozen_phase_e_preparation", package / "prepare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.source_bytes
    archived = (
        workspace / "outputs/r1_near_prefix_observation_20261106/baseline/fixed/runtime"
    )
    recovered = {}

    def frozen(entry):
        try:
            return original(entry)
        except RuntimeError:
            for root in (archived, workspace):
                path = root / entry["path"]
                for p in (path, Path(str(path) + ".gz")):
                    if not p.is_file():
                        continue
                    value = p.read_bytes()
                    if p.suffix == ".gz":
                        value = gzip.decompress(value)
                    if hashlib.sha256(value).hexdigest() == entry["sha256"]:
                        recovered[entry["path"]] = dict(
                            source=str(p), sha256=entry["sha256"]
                        )
                        return value
            raise

    module.source_bytes = frozen
    argv = sys.argv[:]
    try:
        sys.argv = [
            str(package / "prepare.py"),
            "--output",
            str(output),
            "--assets-root",
            str(workspace),
            "--demo",
        ]
        module.main()
    finally:
        sys.argv = argv
        sys.path.remove(str(package))
    prepared = load(output / "preparation.json")
    if (
        prepared["source_manifest_sha256"] != digest(package / "source_manifest.json")
        or not prepared["models_attached"]
    ):
        raise ValueError(
            "Published preparation did not verify the frozen sources and models"
        )
    immutable(
        receipt,
        dict(
            published_manifest_sha256=prepared["source_manifest_sha256"],
            official_preparer_sha256=digest(package / "prepare.py"),
            prepared_sha256=digest(output / "preparation.json"),
            recovered_from_checksum_matched_archive=recovered,
            runtime=str(output / "fixed/runtime"),
            source_count=prepared["files"],
            simulation_started=False,
        ),
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    root = p.parse_args().workspace.resolve()
    print(restore(root, Path(__file__).resolve().parents[2]))
