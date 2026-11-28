"""Find historical candidate-number/observation-token intersections before expensive map replay."""

import argparse
from collections import Counter, deque
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from slow_motion_attribution import STUDY


def active_r1_receipt(stage, fields, previous):
    if stage == "scheduled":
        previous = fields.get("observation_token")
    elif stage == "acquisition_published":
        previous = fields.get("active_observation_token")
    token = fields.get("observation_token")
    return previous, bool(
        stage in ("scheduled", "seen_query")
        and token not in (None, "", "none")
        and token == previous
    )


def scan(root, output):
    base = root / STUDY
    roi = json.loads((base / "612_round5/e1/task_roi.json").read_bytes())
    origin = np.array([-0.95, -0.95, 0])
    start = np.array(roi["ee_start"])
    goal = np.array(roi["goal_xyz"])
    vec = goal - start

    def cells(pts):
        result = set()
        for p in pts:
            p = np.asarray(p)
            t = np.clip((p - start) @ vec / (vec @ vec), 0, 1)
            if (
                np.linalg.norm(p - (start + t * vec))
                <= roi["corridor_radius_m"] + roi["half_cell_diagonal_m"]
            ):
                result.add(tuple(np.rint((p - origin) / 0.05).astype(int)))
        return result

    stage_dirs = [
        base / "612_round2",
        base / "612_round3",
        base / "612_round4/d2",
        base / "612_round5/e1",
        base / "612_round5/e1r",
    ]
    results = []
    for stage in stage_dirs:
        for case in sorted((stage / "window_inputs").glob("*")):
            tag = case.name
            cfg = case / "baseline/runs" / (tag + ".json")
            if (
                not cfg.exists()
                or json.loads(cfg.read_bytes())["configuration"] != "height_clutter"
            ):
                continue
            runtime = case / "baseline/fixed/runtime"
            archives = list(runtime.glob("*live_" + tag + ".zip"))
            trace = runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
            if len(archives) != 1 or not trace.is_file():
                continue
            history = []
            all_cells = Counter()
            bound = Counter()
            with ZipFile(archives[0]) as z:
                mark = json.loads(z.read("run/goal_stop_status.json"))[
                    "benchmark_window"
                ]
                lo, hi = mark["start_ros_ns"], mark["end_ros_ns"]
                for line in (
                    z.read("run/candidate_vbc_active_set_bundle.csv")
                    .decode()
                    .splitlines()
                ):
                    if not line[:1].isdigit():
                        continue
                    v = line.split(",")
                    n = int(float(v[7]))
                    stamp = int(v[1].split("_")[-2])
                    t = int(v[0])
                    k = cells(
                        np.array(list(map(float, v[8 : 8 + 3 * n]))).reshape(-1, 3)
                    )
                    history.append((t, stamp, k))
                    if lo <= t <= hi:
                        all_cells.update(k)
            current_token = None
            window = deque(maxlen=8)
            i = 0
            seen_stamps = set()
            for line in trace.read_text().splitlines():
                j = json.loads(line)
                f = j["fields"]
                t = int(round(j["ros_s"] * 1e9))
                current_token, confirmed = active_r1_receipt(
                    j["stage"], f, current_token
                )
                while i < len(history) and history[i][0] <= t:
                    _, stamp, k = history[i]
                    i += 1
                    if stamp in seen_stamps:
                        continue
                    seen_stamps.add(stamp)
                    window.append(k)
                if not lo <= t <= hi or not confirmed:
                    continue
                if not f.get("observation_token") or not f.get("points") or not window:
                    continue
                matched = cells(f["points"]).intersection(set.union(*window))
                bound.update(matched)
            results.append(
                dict(
                    tag=tag,
                    stage=str(stage.relative_to(base)),
                    vbc={",".join(map(str, k)): v for k, v in all_cells.items()},
                    token={",".join(map(str, k)): v for k, v in bound.items()},
                )
            )
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    scan(a.root, a.output)
