"""Independent final-node check for J3's explicitly counterfactual B1/B2 maps."""

import argparse
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from h4_scene import replay
from monitor_grid_replay import states_from_grid
from oracle_exploration import STUDY, read
from slow_motion_attribution import archive_case


def tracking_cloud(state, stamp):
    from genpy import Time
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header

    nx, ny, nz = map(int, replay.SHAPE)
    raw = np.zeros((nx, ny, 32 + nz), np.uint8)
    meta = np.empty((nx, ny, 4), "<f8")
    meta[:, :, 0] = (replay.LO[0] + np.arange(nx) * replay.RES)[:, None]
    meta[:, :, 1] = (replay.LO[1] + np.arange(ny) * replay.RES)[None, :]
    meta[:, :, 2:] = [replay.LO[2], replay.RES]
    raw[:, :, :32] = meta.view(np.uint8)
    raw[:, :, 32:] = state.reshape(nx, ny, nz)
    cloud = PointCloud2(
        header=Header(frame_id="base_link", stamp=Time(stamp // 10**9, stamp % 10**9)),
        height=nx,
        width=ny,
        is_bigendian=False,
        is_dense=True,
        point_step=32 + nz,
        row_step=ny * (32 + nz),
        data=raw.tobytes(),
        fields=[
            PointField(
                name=name,
                offset=8 * i,
                datatype=PointField.UINT8 if i == 4 else PointField.FLOAT64,
                count=nz if i == 4 else 1,
            )
            for i, name in enumerate(("x", "y", "z", "resolution", "state"))
        ],
    )
    if not np.array_equal(states_from_grid(cloud), state):
        raise ValueError("Map and native tracking cloud disagree")
    return cloud


def main(root, directory, output, selector, historical=False):
    from observation_native_replay import OfflineGates

    meta = read(directory / "metadata.json")
    if meta["map"] not in ("B1", "B2"):
        raise ValueError("A measured UNKNOWN map requires time-resolved provenance")
    tag = meta["tag"]
    store = root / STUDY / "612_round9"
    rt, arc, _ = archive_case(root, tag)
    rtenv = read(rt / "baseline/runs" / (tag + ".json"))["actual_environment"]
    rt = rt / "baseline/fixed/runtime"
    urdf = rt / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    env = dict(
        CARE_TRACKING_SAFETY_MARGIN="true",
        CARE_UNIFIED_MARGIN="true",
        CARE_PHASE_ENVELOPE="false",
        CARE_SPEED_CAP_FROM_ENVELOPE="true",
        CARE_UNKNOWN_HARD_FLOOR_M="0.005",
        CARE_BRAKE_START_ENVELOPE_FILE=str(
            store / "i1/g2_measured_brake_envelope.json"
        ),
        CARE_TRACKING_ENVELOPE_FILE=str(
            store.parent / "612_round5/e1/tracking_envelope.json"
        ),
    )
    if sha(urdf) != meta["collision_urdf_sha256"]:
        raise ValueError("Wrong source geometry")
    py = rt / "devel/lib/python3/dist-packages"
    sys.path.insert(0, str(py))
    for key, prefix in (
        ("CMAKE_PREFIX_PATH", rt / "devel"),
        ("ROS_PACKAGE_PATH", rt / "src"),
        ("PYTHONPATH", py),
        ("LD_LIBRARY_PATH", rt / "devel/lib"),
    ):
        os.environ[key] = str(prefix) + ":" + os.environ.get(key, "")
    from care_confidence_map.srv import QueryConfidence

    if QueryConfidence._md5sum != "e87edd10b8970d058d4a3666f8409c0e":
        raise ValueError("ROS query service type differs from the native auditor")
    map_file = directory / "map.npz"
    map_file_sha = sha(map_file)
    if map_file_sha != meta["map_npz_sha256"]:
        raise ValueError("Map input archive differs from the registered J3 world map")
    with np.load(map_file) as f:
        state = f["state"]
        start = f["q_start"]
        prior = (
            f["prior"].astype(float) if meta["map"] == "B2" else np.zeros(len(state))
        )
    source = meta["source"]
    stamp = next(
        source[k]
        for k in ("last_fusion_ros_ns", "grid_header_ns", "native_grid_stamp_ns")
        if k in source
    )
    fname = directory / "best_trajectory.json.gz"
    profile_counterfactual = "J3 " + meta["map"]
    if historical:
        if meta["map"] != "B2" or meta["scene"] != "height_clutter":
            raise ValueError(
                "Historical reconstruction needs the original clutter archive and prior"
            )
        old = store / "i4/post_observation_reroute/expanded/state.npz"
        with np.load(old) as f:
            state, start = f["state"].copy(), f["anchor"]
        state[state == 0] = 1
        historical_dir = store.parent / "612_round10/j2/historical"
        fname = historical_dir / "refused_candidates/historical_historical.json"
        timing = read(historical_dir.parent / "diagnosis.json")
        stamp = source["original_grid_stamp_ns"] + round(
            timing["earlier_observation_s"] * 1e9
        )
        profile_counterfactual = "Frozen R9 historical reroute after five actions, remaining UNKNOWN assumed FREE"
    digest = hashlib.sha256(state.tobytes()).hexdigest()
    scene = SimpleNamespace(
        runtime=rt,
        row=dict(tag=tag, at_ns=stamp),
        archive=arc,
        grid_sha=digest,
        grid=np.choose(state, [1, 0, 2]),
        q0=start,
        dq=np.zeros(7),
        body=RobotGeometry(urdf),
    )
    if not np.isin(state, [1, 2]).all():
        raise ValueError("Optimistic/all-known maps must not contain interior UNKNOWNs")
    cloud = tracking_cloud(state, stamp)
    sources = (prior, np.zeros(len(state)), np.ones(len(state)))
    # A scheduled hold is an independent input to compare with production's all-points
    # occupied precheck. Its final-node outcome does not sign a moving trajectory.
    z = np.zeros(7).tolist()
    parts = [
        (
            "start_hold",
            dict(index=0, points=[(t, start.tolist(), z, z) for t in (0.0, 0.15, 0.3)]),
        )
    ]
    path_sha = None
    if fname.exists():
        with gzip.open(fname, "rt") if fname.suffix == ".gz" else fname.open() as f:
            record = json.load(f)
        # J3 registered the complete NPZ (grid, q, mask and prior). The R9
        # historical offer registered the materialized voxel-state byte array.
        expected_sha = digest if historical else map_file_sha
        if expected_sha != record["map_sha256"]:
            raise ValueError("Supplied path and scenario grid differ")
        path_sha = sha(fname)
        parts += [("moving_path", p) for p in record["segments"]]
    output.mkdir(parents=True, exist_ok=True)
    gate_hash = sha(Path(env["CARE_BRAKE_START_ENVELOPE_FILE"]))
    rows = []
    with contextlib.ExitStack() as stack:
        scratch = Path(
            stack.enter_context(tempfile.TemporaryDirectory(prefix="c620verify_"))
        )

        def copy_logs():
            for f in scratch.glob("*.log"):
                shutil.copyfile(f, output / f.name)

        stack.callback(copy_logs)
        gates = OfflineGates(
            scene,
            root,
            output,
            scratch,
            stack,
            source_environment=rtenv,
            frozen_evidence=sources,
            tracking_grid=cloud,
            selector=selector,
            overrides=env,
        )
        gates.u0 = np.zeros(7)
        with (output / "segments.jsonl").open("w", buffering=1) as f:
            for role, part in parts:
                result = gates.evaluate(
                    tuple(np.array(v) for v in zip(*part["points"]))
                )
                vbc = result["vbc"]
                if vbc.get("unified_envelope_sha256") != gate_hash:
                    raise ValueError(
                        f"Native VBC envelope identity differs for {role} {part['index']}: {vbc}"
                    )
                wrist_xyz = np.asarray(result["wrist_occupied_cells"]).reshape(-1, 3)
                wrist_ijk = np.rint((wrist_xyz - replay.LO) / replay.RES).astype(int)
                row = dict(
                    role=role,
                    index=part["index"],
                    pass_final=bool(
                        result["passed"] and vbc["unified_check"] == "pass"
                    ),
                    gcdf=bool(result["final_gcdf_pass"]),
                    learned_min=result["hard_learned_min"],
                    occupied_geometry_min_m=result["occupied_volume_min_m"],
                    occupied_volume_rejects=result["occupied_volume_rejects"],
                    wrist_occupied_xyz_m=wrist_xyz.tolist(),
                    wrist_occupied_cell_ids=np.ravel_multi_index(
                        wrist_ijk.T, tuple(replay.SHAPE)
                    ).tolist(),
                    vbc=vbc,
                    stamp=result["stamp"],
                )
                rows.append(row)
                f.write(json.dumps(row) + "\n")
    travel = [r for r in rows if r["role"] == "moving_path"]
    provenance = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in gates.provenance.items()
    }
    provenance["learned_occupied_score_threshold"] = provenance.pop(
        "occupied_gcdf_margin_m"
    )
    save_json(
        output / "result.json",
        dict(
            input_map=digest,
            registered_j3_input_archive_sha256=map_file_sha,
            map_scope=profile_counterfactual,
            trajectory_file_sha256=path_sha,
            native_selector_sha256=sha(selector),
            envelope_sha256=gate_hash,
            collision_urdf_sha256=sha(urdf),
            source_map_stamp_ns=stamp,
            evidence="Offline all-known/fill-free counterfactual map; fresh hypothetical state at each handoff",
            start_hold=rows[0],
            path_segments=len(travel),
            path_pass=sum(r["pass_final"] for r in travel),
            first_failed=next((r for r in travel if not r["pass_final"]), None),
            learned_threshold=gates.learned_margin,
            provenance=provenance,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("workspace", "directory", "output", "selector"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--historical",
        action="store_true",
        help="Use the separate R9 optimistic reroute map and rejected J2 curve",
    )
    args = p.parse_args()
    main(
        args.workspace.resolve(),
        args.directory,
        args.output,
        args.selector,
        args.historical,
    )
