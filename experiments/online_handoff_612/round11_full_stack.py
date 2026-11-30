"""Run one A1/A2 renderer contrast on the frozen J1 case014 G2 stack."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from run_round8_regression import STUDY, digest, load, save


def arguments(workspace, tag, renderer, enable_rgb, scene, destination):
    study = workspace / STUDY
    cfg = load(study / "612_round10/j1/i3a/deployment.json")
    group = cfg["groups"]["g2"]
    table = Path(cfg["approved_unified_file"])
    if digest(table) != cfg["approved_unified_sha256"]:
        raise ValueError("The frozen J1 envelope changed")
    directory = destination or study / "612_round11/a/layers" / tag
    env = {k: str(v).lower() for k, v in group["stage_switches"].items()}
    env.update(CARE_CALIBRATION_CONTROLLER="true", CARE_CALIBRATION_CONTROLLER_RECORD=str(table),
               CARE_FULL_WORLD_CONTACTS="true", CARE_WORLD_CONTACT_ROOT=str(study / "612_round11/contacts"),
               CARE_WORLD_CONTACT_PLUGIN=str(workspace / ".runtime_tmp/libc618_contact_journal.so"),
               CARE_WINDOW_CLOCK="sim", CARE_RENDERER=renderer, CARE_ENABLE_RGB=str(enable_rgb).lower(),
               CARE_WINDOW_CLOCK_DIRECTORY=str(directory), OPENBLAS_NUM_THREADS="1")
    for key in ("CARE_PHASE_ENVELOPE","CARE_CERTIFIED_PATH_EXEC","CARE_ORACLE_STEP","CARE_MONITOR_DUPLICATE_REPLAN"):
        env[key] = "false"
    script = Path(__file__).resolve().with_name("run_baseline.py")
    args = [sys.executable, "-B", str(script), "--workspace", str(workspace), "--tag", tag, "--scene", scene,
            "--stage", group["stage"], "--source-tree", group["source"], "--native", group["native"],
            "--safety-native", group["safety_native"], "--tracking-envelope", str(study / "612_round5/e1/tracking_envelope.json"),
            "--unified-envelope", str(table)]
    return directory, args, env


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--scene", choices=("clutter", "empty"), default="empty")
    parser.add_argument("--renderer", choices=("hardware", "software"), required=True)
    parser.add_argument("--rgb", choices=("on", "off"), required=True)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    a = parser.parse_args()
    dest, cmd, env = arguments(a.workspace.resolve(), a.tag, a.renderer, a.rgb == "on", a.scene, a.directory)
    save(dest / "renderer_trial.json", dict(argv=cmd, environment=env, case="014", seed=2026112620,
          stage="A_render_timing", runner_sha256=digest(Path(cmd[2]))))
    if not a.prepare_only:
        subprocess.run(cmd, env={**os.environ, **env}, check=True)
