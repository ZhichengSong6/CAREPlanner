"""Evaluate the original one-retry H3 policy in a separate three-window 20623 cohort."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

from j1_directed_windows import HERE, prepare, score
from run_baseline import checked_snapshot
from run_round8_regression import digest, immutable, load
from run_round9_directed import run_one
from score_round8_regression import accepted

REVISION = "46f56e4"
EXECUTOR = "src/egocentric_arm_planner/scripts/certified_path_runtime.py"


def registration(root):
    j, original = prepare(root)
    source = j / "i3b"
    out = j / "i3b_recovery"
    out.mkdir(exist_ok=True)
    release = dict(original["b"])
    parent = Path(release["snapshot"])
    native = Path(release["planner"])
    reference = checked_snapshot(parent, native, digest)
    dst = root / ".runtime_tmp/c620_j1_recovered_path"
    repository = HERE.parents[1]
    rev = subprocess.check_output(
        ["git", "rev-parse", REVISION], cwd=repository, text=True
    ).strip()
    code = subprocess.check_output(
        ["git", "show", rev + ":" + EXECUTOR], cwd=repository
    )
    files = dict(reference["files"])
    files[EXECUTOR] = hashlib.sha256(code).hexdigest()
    if files[EXECUTOR] == reference["files"][EXECUTOR]:
        raise ValueError("Missing the audited-hold recovery change")
    for name, expected in files.items():
        path = dst / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == EXECUTOR:
                path.write_bytes(code)
            else:
                shutil.copy2(parent / name, path)
        if digest(path) != expected:
            raise ValueError("Different deployed source " + name)
    manifest = dict(
        reference,
        files=files,
        revision=rev,
        base_manifest_sha256=digest(parent / "round3_sources.json"),
        source_revision_override={EXECUTOR: rev},
    )
    immutable(dst / "round3_sources.json", manifest)
    checked_snapshot(dst, native, digest)
    for name in ("preregistration.json",):
        target = out / name
        if not target.exists():
            shutil.copy2(source / name, target)
        if digest(target) != digest(source / name):
            raise ValueError("Original predictions differ " + name)
    release.update(
        recover_registered=True,
        snapshot=str(dst),
        snapshot_revision=rev,
        source_manifest_sha256=digest(dst / "round3_sources.json"),
        original_j1_deployment_sha256=digest(source / "deployment_revision.json"),
    )
    immutable(out / "deployment_revision.json", release)
    blind = dict(
        load(source / "blind_protocol.json"),
        deployed_revision_sha256=digest(out / "deployment_revision.json"),
    )
    immutable(out / "blind_protocol.json", blind)
    immutable(
        out / "recovery_protocol.json",
        dict(
            repeats=[1, 2, 3],
            seed=2026112620,
            arm="20623",
            source_revision=rev,
            original_cohort=str(source),
            tag_prefix="c620rb",
            controls="unchanged",
            condition="One original H3 retry after a real certified hold, fresh stationary joints and current native map",
            precommit="Only the complete originally registered schedule, knots, prefix, brake and hold",
            later_motion="All physically owned motion in a successful trial must follow the same original path",
            frozen_forecasts_sha256=digest(source / "preregistration.json"),
            deployed_sha256=digest(out / "deployment_revision.json"),
            blind_protocol_sha256=digest(out / "blind_protocol.json"),
            no_pooling=True,
        ),
    )
    return j, out, release


def run(root, repeat):
    j, out, release = registration(root)
    if len(accepted(j / "i3b")) != 3 or len(accepted(j / "i3c")) != 3:
        raise ValueError("Finish all six originally registered windows first")
    for _ in range(3):
        r = run_one(
            root,
            "b",
            repeat,
            release=release,
            tag_prefix="c620r",
            full_path=True,
            contact_stage=j,
        )
        if r["valid"]:
            return r
        if r["armed"] and r["reason"] != "incomplete_physics_contact_capture":
            raise ValueError("Incomplete armed window " + r["tag"])
    raise ValueError("Inspect physical startup or journal " + str(repeat))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "collect", "score"))
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--repeat", type=int, choices=(1, 2, 3))
    a = p.parse_args()
    os.environ.update(CARE_J1_RESULTS="true", CARE_J1_RECOVERY_RESULTS="true")
    root = a.workspace.resolve()
    _, out, _ = registration(root)
    if a.action == "register":
        print(out)
    else:
        for repeat in [a.repeat] if a.repeat else [1, 2, 3]:
            x = (
                run(root, repeat)
                if a.action == "collect"
                else score(root, "b", repeat, output=out)
            )
            print(x["tag"], flush=True)
