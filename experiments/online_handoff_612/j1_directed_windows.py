"""Carry the six frozen round-nine path/ToF forecasts into J1's prospective windows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from freeze_round3 import freeze as snapshot
from run_baseline import checked_snapshot
from run_round8_regression import STUDY, digest, immutable, load
from run_round9_directed import TARGETS, run_one
from run_round9_regression import approved_table
from score_round8_regression import accepted

HERE = Path(__file__).resolve().parent
PRODUCTION = "14e5dd8"
NEW_FILES = {
    "src/care_visibility_cdf/scripts/viewpoint_goal.py",
    "src/egocentric_arm_planner/scripts/certified_path_runtime.py",
}


def freeze_scorer(out, contract):
    repository = HERE.parents[1]
    frozen = out / "registered_algorithm"
    for name, expected in contract["algorithm_files"].items():
        target = frozen / name
        source = repository / name
        if target.exists():
            if digest(target) != expected:
                raise ValueError("Changed registered scoring input " + name)
            continue
        data = source.read_bytes()
        # The only edit between the score-time buffer and its published Git blob
        # was the exception text on an invalid, non-advancing profile.
        if (
            name.endswith("/i4_replay_profile.py")
            and hashlib.sha256(data).hexdigest() != expected
        ):
            data = subprocess.check_output(
                ["git", "show", "a8accc1:" + name], cwd=repository
            ).replace(
                b"Empty or nonadvancing certified motion profiles",
                b"Empty or nonadvancing issued profiles",
            )
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(
                "Cannot reconstruct independently registered scorer " + name
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    native_helpers = {}
    for filename in ("h4_ray_traversal.cpp", "oracle_raster.cpp"):
        name = "experiments/online_handoff_612/" + filename
        data = subprocess.check_output(
            ["git", "show", "385f672:" + name], cwd=repository
        )
        target = frozen / name
        if target.exists() and target.read_bytes() != data:
            raise ValueError("Changed optical traversal helper " + name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(data)
        native_helpers[name] = digest(target)
    immutable(
        frozen / "native_helpers.json", dict(revision="385f672", files=native_helpers)
    )
    return frozen


def prepare(root):
    study = root / STUDY
    old = study / "612_round9"
    j = study / "612_round10/j1"
    qualified = approved_table(root, j / "v1_gate.json")
    implementation = HERE.parents[1]
    releases = {}
    for arm in TARGETS:
        source = old / ("i3" + arm)
        out = j / ("i3" + arm)
        out.mkdir(parents=True, exist_ok=True)
        prev = load(source / "preregistration.json")
        release = dict(load(source / "deployment_revision.json"))
        if digest(qualified) != prev["model_sha256"]:
            raise ValueError(
                "Changed V1 table needs a new independent I2 certificate for both original paths"
            )
        if not (out / "preregistration.json").exists():
            shutil.copyfile(
                source / "preregistration.json", out / "preregistration.json"
            )
        if digest(out / "preregistration.json") != digest(
            source / "preregistration.json"
        ):
            raise ValueError("Original pre-registration changed")
        for f in prev["forecasts"]:
            for key in ("profile", "prediction", "spec"):
                if digest(Path(f[key])) != f[key + "_sha256"]:
                    raise ValueError("Altered registered " + key)
        original = Path(release["snapshot"])
        native = Path(release["planner"])
        base = checked_snapshot(original, native, digest)
        if arm == "b":
            dst = root / ".runtime_tmp/c620_j1_registered_path"
            snapshot(implementation, PRODUCTION, dst, native)
            cur = checked_snapshot(dst, native, digest)
            delta = {
                k
                for k in base["files"].keys() | cur["files"].keys()
                if base["files"].get(k) != cur["files"].get(k)
            }
            if delta != NEW_FILES:
                raise ValueError(
                    "Unexpected directed production changes " + str(sorted(delta))
                )
            release.update(
                snapshot=str(dst),
                source_manifest_sha256=digest(dst / "round3_sources.json"),
                snapshot_revision=cur["revision"],
            )
        release.update(
            v1_gate_sha256=digest(j / "v1_gate.json"),
            original_round9_revision_sha256=digest(source / "deployment_revision.json"),
            finish_registered_path=(arm == "b"),
            geometry_and_blind_forecast_unchanged=True,
        )
        immutable(out / "deployment_revision.json", release)
        contract = load(source / "blind_protocol.json")
        frozen = freeze_scorer(j, contract)
        if any(
            digest(implementation / k) != v for k, v in contract["launch_files"].items()
        ):
            raise ValueError(
                "Directed launcher changed from the approved round-nine release"
            )
        contract.update(
            deployed_revision_sha256=digest(out / "deployment_revision.json"),
            original_round9_blind_protocol_sha256=digest(
                source / "blind_protocol.json"
            ),
            exact_scoring_sources=str(frozen),
        )
        immutable(out / "blind_protocol.json", contract)
        releases[arm] = release
    return j, releases


def score(root, arm, repeat, output=None):
    j, _ = prepare(root)
    inside = j / "registered_algorithm"
    base = HERE.parents[1]
    dirs = [
        inside / "experiments/online_handoff_612",
        inside / "src/egocentric_arm_planner/scripts",
        HERE,
        base / "src/egocentric_arm_planner/scripts",
        base / "src/care_visibility_cdf/scripts",
        root
        / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup",
    ]
    env = dict(
        os.environ,
        CARE_J1_RESULTS="true",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(
            [str(q) for q in dirs] + [os.environ.get("PYTHONPATH", "")]
        ),
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(dirs[0] / "score_round9_directed.py"),
            "--workspace",
            str(root),
            "--arm",
            arm,
            "--repeat",
            str(repeat),
        ],
        cwd=root,
        env=env,
        check=True,
    )
    from j1_handoff_score import assess

    return assess(root, arm, repeat, output=output)


def collect(root, arm, repeat):
    j, rels = prepare(root)
    if len(accepted(j / "i3a")) != 12:
        raise ValueError(
            "The 12 fully recorded task windows precede the 6 directed runs"
        )
    os.environ["CARE_J1_RESULTS"] = "true"
    for _ in range(3):
        entry = run_one(
            root,
            arm,
            repeat,
            release=rels[arm],
            tag_prefix="c620",
            full_path=arm == "b",
            contact_stage=j,
        )
        if entry["valid"]:
            return entry
        if entry["armed"] and entry["reason"] != "incomplete_physics_contact_capture":
            raise RuntimeError("Inspect armed interrupted episode " + entry["tag"])
    raise RuntimeError(
        "Repeated incomplete directed startup/recording: " + arm + str(repeat)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "collect", "score"))
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--arm", choices=tuple(TARGETS))
    p.add_argument("--repeat", type=int, choices=(1, 2, 3))
    a = p.parse_args()
    r = a.workspace.resolve()
    if a.action == "register":
        j, rels = prepare(r)
        print(j, sorted(rels))
    else:
        for arm in [a.arm] if a.arm else TARGETS:
            for rep in [a.repeat] if a.repeat else (1, 2, 3):
                report = (collect if a.action == "collect" else score)(r, arm, rep)
                print(
                    json.dumps(dict(arm=arm, repeat=rep, tag=report["tag"])), flush=True
                )
