"""Build the profile preview against the same kinematics ABI used by the native selector."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def build(workspace, checkout, destination):
    base = (
        workspace / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    )
    old = str(base).replace(
        "r1_unknown_task_lookahead_", "r1_unknown_task_continuation_"
    )
    build_dir = base / "build/care_confidence_map"
    recipe = build_dir / "CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir"
    var = dict(
        line.split(" = ", 1)
        for line in (recipe / "flags.make").read_text().splitlines()
        if " = " in line
    )
    flags = [
        word
        for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS")
        for word in shlex.split(var[key].replace(old, str(base)))
    ]
    dest = destination.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    package = checkout / "src/care_confidence_map"
    source = package / "src/certified_reference.cpp"
    link = shlex.split((recipe / "link.txt").read_text().replace(old, str(base)))
    tail = link[link.index("-o") + 2 :]
    cmd = [
        "/usr/bin/c++",
        "-I" + str(package / "include"),
        *flags,
        "-O2",
        "-fPIC",
        "-shared",
        str(source),
        "-o",
        str(dest),
        *tail,
        "-lcrypto",
    ]
    subprocess.run(cmd, cwd=build_dir, check=True)
    files = [source, *(package / "include/care_confidence_map").glob("*.hpp")]
    hashes = {
        str(p.relative_to(checkout)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    desc = dict(
        binary_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), sources=hashes
    )
    dest.with_suffix(".json").write_text(json.dumps(desc, indent=2) + "\n")
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build(args.workspace.resolve(), Path(__file__).resolve().parents[2], args.output)
