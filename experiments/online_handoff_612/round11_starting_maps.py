"""Compare the real Nov-10 and modern cold-start maps against measured case014 refusals."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import RobotGeometry, distance, write_json
from round11_flange_audit import digest
from score_hard_floor import POINT_GRID, states_from_point_grid


def startup_maps(archive, arm_ns):
    """Pick the latest native point cloud at/before arm and the first after arm."""
    previous = following = None
    with ZipFile(archive) as z, open_bag(
        z.read("run/geometry_observations.bag")
    ) as bag:
        for _, msg, _ in bag.read_messages(topics=[POINT_GRID]):
            key = (msg.header.stamp.to_nsec(), msg.header.seq)
            if key[0] <= arm_ns and (previous is None or key > previous[0]):
                previous = (key, msg)
            elif key[0] > arm_ns and (following is None or key < following[0]):
                following = (key, msg)
        if previous is None or following is None:
            raise ValueError("No bracketing native point grids at task start")
        return [
            (key, states_from_point_grid(cloud)) for key, cloud in (previous, following)
        ]


def prior_slack(model, q, radii):
    poses = model.poses(model.geometry_by_link, np.asarray(q))
    lower = np.full(replay.N, np.inf)
    for p in model.primitives:
        pose = poses[p["link"]][0] @ p["origin"]
        d = distance(p, (replay.COORDS - pose[:3, 3]) @ pose[:3, :3])
        lower = np.minimum(lower, d - radii[p["link"]])
    return lower


def record_source(runtime, cfg, archive, origin, count):
    model = RobotGeometry(
        runtime / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    )
    radii = yaml.safe_load(cfg.read_bytes())["current_body_prior"][
        "link_inflation_radius"
    ]
    signed = prior_slack(model, origin["first_measured_q"], radii)
    # Match the actual primitive visitor in gcdf_primitive_anchors.hpp.
    mask = signed <= 1e-12
    if int(mask.sum()) != count:
        raise ValueError(
            "Reconstructed bootstrap count differs from actual native write receipt"
        )
    arm = origin["start_ros_ns"]
    grids = startup_maps(archive, arm)
    return dict(
        archive_sha256=digest(archive),
        source_archive=str(archive),
        arm_ros_ns=arm,
        measured_q=origin["first_measured_q"],
        urdf_sha256=model.sha,
        config_sha256=digest(cfg),
        prior_count=count,
        prior_ids=np.flatnonzero(mask).tolist(),
        near_prior_threshold_ids=np.flatnonzero(np.abs(signed) < 1e-6).tolist(),
        maps=[
            dict(
                stamp_ns=key[0],
                sequence=key[1],
                relative_to_arm_ms=(key[0] - arm) / 1e6,
                free_ids=np.flatnonzero(values == 1).tolist(),
                occupied_ids=np.flatnonzero(values == 2).tolist(),
                free_count=int((values == 1).sum()),
                occupied_count=int((values == 2).sum()),
            )
            for key, values in grids
        ],
    )


def summarize(workspace, study):
    b = study / "b"
    target = b / "starting_map_comparison"
    target.mkdir(parents=True, exist_ok=True)
    old = json.loads((b / "nov10_actual_map.json").read_bytes())
    modern_tag = "c621b2014e1retry1"
    modern = workspace / ".runtime_tmp" / modern_tag / "baseline"
    rt = modern / "fixed/runtime"
    actual = json.loads((modern / "runs" / (modern_tag + ".json")).read_bytes())[
        "result"
    ]
    task_clock = json.loads(
        (b / "timing" / modern_tag / "task_clock.json").read_bytes()
    )
    modern_window = dict(
        actual["benchmark_window"], start_ros_ns=task_clock["arm_clock_ns"]
    )
    old_runtime = workspace / ".runtime_tmp/c621_sources/phase_e"
    old_w = json.loads(gzip.open(old["run_receipt"]["path"]).read())["result"][
        "benchmark_window"
    ]
    specs = [
        (
            "phase_e_nov10",
            old_runtime,
            old_runtime
            / "src/care_confidence_map/config/confidence_map_static_box_ray.yaml",
            Path(old["archive"]),
            old_w,
            old["initial_known_refresh_cells"],
            old["archive_sha256"],
        ),
        (
            "modern_B2_first",
            rt,
            workspace
            / "outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml",
            next(rt.glob("*live_" + modern_tag + ".zip")),
            modern_window,
            291,
            actual["archive_sha256"],
        ),
    ]
    data = {}
    for name, runtime, cfg, archive, window, n, signature in specs:
        path = target / (name + ".json")
        if (
            not path.exists()
            or json.loads(path.read_bytes())["arm_ros_ns"] != window["start_ros_ns"]
        ):
            record = record_source(runtime, cfg, archive, window, n)
            if signature != record["archive_sha256"]:
                raise ValueError("Wrong archived source")
            write_json(path, record)
        rec = json.loads(path.read_bytes())
        if rec["archive_sha256"] != signature or rec["config_sha256"] != digest(cfg):
            raise ValueError("Stale startup comparison cache")
        data[name] = rec
    with np.load(
        b / "metrics" / modern_tag / (modern_tag + "_physical.npz")
    ) as measured:
        stamp = int(measured["map_stamp_ns"][0])
        if (
            stamp < data["modern_B2_first"]["arm_ros_ns"]
            and stamp != data["modern_B2_first"]["maps"][0]["stamp_ns"]
        ):
            raise ValueError(
                "First measured joint sample contradicts the latest map at the armed boundary"
            )
    sources = {
        s: {
            k: set(v)
            for k, v in (
                ("prior", r["prior_ids"]),
                ("border", r["near_prior_threshold_ids"]),
                ("free_at_arm", r["maps"][0]["free_ids"]),
                ("occupied_at_arm", r["maps"][0]["occupied_ids"]),
                ("free_after_arm", r["maps"][1]["free_ids"]),
            )
        }
        for s, r in data.items()
    }
    rows = []
    for path in sorted((b / "metrics").glob("*/*_review_cells.csv")):
        tag = path.parent.name
        score = path.parent / "metrics.json"
        if not score.exists():
            continue
        reg = json.loads(score.read_bytes())["registered"]
        if (reg["case"], reg["kind"], reg["known_ground"]) != ("014", "main", False):
            continue
        with path.open() as f:
            for entry in csv.DictReader(f):
                if entry["map_state"] != "UNKNOWN":
                    continue
                xyz = tuple(int(entry["cell_" + axis]) for axis in "xyz")
                cid = int(np.ravel_multi_index(xyz, replay.SHAPE))
                row = dict(
                    group=reg["group"],
                    tag=tag,
                    raw=entry["raw_stamp_ns"],
                    audit=entry["audited_stamp_ns"],
                    cell=cid,
                    z_m=entry["z_m"],
                )
                for name, ss in sources.items():
                    row.update(
                        {name + "_" + key: cid in ids for key, ids in ss.items()}
                    )
                rows.append(row)
    if rows:
        with (target / "contemporary_veto_cells.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    result = dict(
        measurement="Two actual case014 initial maps at their respective task starts; reconstructed bootstrap uses measured q0 and is cross-checked against native updated_cells. Full native grids include returns acquired before arm. Historical eligibility alone cannot establish a trajectory would pass all later safety checks.",
        examples={
            k: dict(
                prior=v["prior_count"],
                snapshots=[
                    {
                        i: s[i]
                        for i in (
                            "stamp_ns",
                            "relative_to_arm_ms",
                            "free_count",
                            "occupied_count",
                        )
                    }
                    for s in v["maps"]
                ],
            )
            for k, v in data.items()
        },
        modern_prior_outside_old_prior=len(
            sources["modern_B2_first"]["prior"] - sources["phase_e_nov10"]["prior"]
        ),
        old_prior_outside_modern_prior=len(
            sources["phase_e_nov10"]["prior"] - sources["modern_B2_first"]["prior"]
        ),
        groups={},
    )
    for group in sorted({r["group"] for r in rows}):
        group_rows = [r for r in rows if r["group"] == group]
        result["groups"][group] = dict(
            windows=len({r["tag"] for r in group_rows}),
            native_witnesses=len(group_rows),
            unique_cells=len({r["cell"] for r in group_rows}),
            membership={
                name + "_" + key: dict(
                    witnesses=sum(r[name + "_" + key] for r in group_rows),
                    unique_cells=len(
                        {r["cell"] for r in group_rows if r[name + "_" + key]}
                    ),
                )
                for name, ss in sources.items()
                for key in ss
            },
        )
    write_json(target / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.workspace, args.study)["examples"]))
