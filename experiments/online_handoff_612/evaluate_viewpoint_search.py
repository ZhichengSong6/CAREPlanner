"""Freeze historical task frontiers and evaluate the online viewpoint search on the real device."""

import argparse
from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / "src/care_visibility_cdf/scripts"))
TAGS = ["c614d2clutter1", "c614d2clutter2", "c614d2clutter3"]
STUDY = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for batch in iter(lambda: stream.read(8 << 20), b""):
            h.update(batch)
    return h.hexdigest()


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def freeze(root, tag, output):
    from audit_mount_envelope import open_bag, replay
    from calibrate_tracking_envelope import resolve
    from compute_fixed_mount_mask import RobotGeometry, ORIGIN, RESOLUTION
    from slow_motion_attribution import rows, messages
    from unknown_distance_tracking import (
        measured_evidence,
        endpoint_transform,
        JOINT_TOPIC,
        PRIOR_TOPIC,
    )
    from local_chain_rays import cell_key, cell_center
    from viewpoint_goal import frontier_cell
    from scan_viewpoint_frontiers import active_r1_receipt

    stages = [
        "612_round5/e1r",
        "612_round5/e1",
        "612_round4/d2",
        "612_round3",
        "612_round2",
    ]
    stage = next(
        (
            root / STUDY / name
            for name in stages
            if (root / STUDY / name / "a2" / (tag + ".json")).is_file()
        ),
        None,
    )
    if stage is None:
        raise FileNotFoundError(
            "No original, geometry-audited obstacle recording for " + tag
        )
    case, archive, rec, model = resolve(root, tag, stage / "window_inputs")
    geo = RobotGeometry(model)
    d2 = stage
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((d2 / "a2" / (tag + ".json")).read_bytes())
    body = json.loads((d2 / "repeated_body" / (tag + "_whole_body.json")).read_bytes())
    ori = np.array(ORIGIN)
    ids = np.arange(len(replay.COORDS))
    with ZipFile(archive) as z:
        mark = json.loads(z.read("run/goal_stop_status.json"))["benchmark_window"]
        lo, hi = mark["start_ros_ns"], mark["end_ros_ns"]
        ev, _, _, sources = measured_evidence(
            z,
            body,
            audit,
            d2 / "repeated_body" / (tag + "_first_free.npz"),
            geo,
            lo,
            hi,
        )
        prior_hits = np.zeros(len(ids), bool)
        q_records = []
        with open_bag(z.read(body["raw_bag_source"]["archive_member"])) as bag:
            for topic, msg, receipt in bag.read_messages(
                topics=[JOINT_TOPIC, PRIOR_TOPIC]
            ):
                at = max(msg.header.stamp.to_nsec(), receipt.to_nsec())
                if topic == JOINT_TOPIC:
                    names = dict(zip(msg.name, msg.position))
                    q_records.append(
                        (at, msg.header.stamp.to_nsec(), [names[j] for j in geo.joints])
                    )
                else:
                    pts = replay.array(msg)
                    ii = replay.indices(np.column_stack([pts[k] for k in "xyz"]))
                    prior_hits[ii[pts["occupancy"] > 0.5]] = True
        q_records.sort(key=lambda entry: entry[0])
        q_times = np.array([x[0] for x in q_records])
        xyz0 = np.array([x[2] for x in q_records])

        def q_index(t):
            return max(0, int(np.searchsorted(q_times, t, side="right")) - 1)

        wrist, ext, _ = endpoint_transform(geo)

        def ee(q):
            return (geo.poses([wrist], q)[wrist][0] @ ext)[:3, 3]

        start_ee = ee(xyz0[q_index(lo)])
        goal_rows = list(rows(z, "ee_target_pose"))
        goal = np.array(
            [float(goal_rows[0]["field.pose.position." + k]) for k in "xyz"]
        )
        bundles = []
        for line in (
            z.read("run/candidate_vbc_active_set_bundle.csv").decode().splitlines()
        ):
            if not line[:1].isdigit():
                continue
            v = line.split(",")
            n = int(float(v[7]))
            pts = np.array(list(map(float, v[8 : 8 + 3 * n]))).reshape(-1, 3)
            if len(pts) != n:
                raise ValueError("Incomplete source VBC bundle")
            bundles.append(
                (int(v[0]), int(v[1].split("_")[-2]), set(cell_key(p) for p in pts))
            )
        obligations = {}
        for ln in z.read(
            "run/projector_traces/candidate_replacement.jsonl"
        ).splitlines():
            j = json.loads(ln)
            if j.get("old_token") and j.get("full_points"):
                obligations[j["old_token"]] = (
                    set(map(cell_key, j["full_points"])),
                    "original_replacement_full_points",
                )
        for name in (n for n in z.namelist() if "/c46_obligation_" in n):
            j = json.loads(z.read(name))
            token = j.get("observation_token")
            if not token or token in obligations:
                continue
            matches = []
            for _, _, pts in bundles:
                if len(pts) != j["c4_6_q_vis_source_point_count"]:
                    continue
                pp = np.array([cell_center(k) for k in pts])
                if (
                    np.allclose(pp.min(0), j["c4_6_q_vis_source_xyz_min"])
                    and np.allclose(pp.max(0), j["c4_6_q_vis_source_xyz_max"])
                    and np.allclose(pp.mean(0), j["c4_6_q_vis_source_centroid"])
                ):
                    matches.append(frozenset(pts))
            if len(set(matches)) == 1:
                obligations[token] = (
                    set(matches[0]),
                    "source_bundle_exact_count_bounds_centroid_unique",
                )
        trace_path = (
            case
            / "baseline/fixed/runtime/outputs/cdf_model_ab"
            / (tag + "_observation.jsonl")
        )
        source_events = []
        published = None
        for line in trace_path.read_text().splitlines():
            j = json.loads(line)
            f = j["fields"]
            event = j["stage"]
            t = int(round(j["ros_s"] * 1e9))
            published, confirmed = active_r1_receipt(event, f, published)
            if (
                event in ("generated", "scheduled", "seen_query")
                and f.get("observation_token")
                and f.get("points")
            ):
                key = f["observation_token"]
                cells = set(map(cell_key, f["points"]))
                if confirmed:
                    source_events.append((t, key, cells, event))
                obligations[key] = (cells, "r1_" + event + "_actual_points")
        # Evaluate when the original R1 actively scheduled or queried its
        # token, in addition to the native planner's reports. The optical
        # solver may independently screen a real VBC source even if the old
        # R1 never opened a token for it; label those as non-release evidence.
        checks = [
            (t, plan.get("observation_token"), None, "planner_current_token")
            for t, plan in messages(z, "local_planner_summary")
        ]
        checks += source_events
        checks += [(t, None, pts, "vbc_frontier_only") for t, _, pts in bundles if pts]
        checks.sort(key=lambda row: row[0])
        history = OrderedDict()
        seen_bundle_stamps = set()
        bi = 0
        last = 0
        selected = {}
        records = []
        for t, token, direct, trigger in checks:
            if not lo <= t <= hi or (direct is None and token not in obligations):
                continue
            while bi < len(bundles) and bundles[bi][0] <= t:
                stamp, key, pts = bundles[bi]
                bi += 1
                if key in seen_bundle_stamps:
                    continue
                seen_bundle_stamps.add(key)
                history[key] = pts
                history.move_to_end(key)
                if len(history) > 8:
                    history.popitem(last=False)
            qs = q_index(t)
            if t - q_records[qs][1] > 150000000:
                continue
            if direct is None:
                obs, source = obligations[token]
            else:
                obs, source = direct, trigger
            if not history or not set.union(*history.values()).intersection(obs):
                continue
            last = t
            state = np.where(ev.unknown(np.array([t]), ids)[0], 0, 1).astype(np.uint8)
            state[prior_hits | (ev.first_hit <= t)] = 2
            state = state.reshape(replay.SHAPE)
            snap = dict(state=state)
            current = ee(xyz0[qs])
            for key in sorted(obs):
                if (
                    frontier_cell(
                        list(history.values()),
                        obs,
                        snap,
                        start_ee,
                        goal,
                        current,
                        requested=key,
                    )
                    is None
                ):
                    continue
                pair = (token, key)
                last_t, count = selected.get(pair, (0, 0))
                if count >= 2 or t - last_t < 2000000000:
                    continue
                selected[pair] = (t, count + 1)
                ij = np.asarray(key)
                adjacent = [
                    tuple((ij + sgn * step).tolist())
                    for step in np.eye(3, dtype=int)
                    for sgn in (-1, 1)
                ]
                faces = sum(
                    all(0 <= v < n for v, n in zip(k, state.shape)) and state[k] == 1
                    for k in adjacent
                )
                c = cell_center(key)
                delta = goal - start_ee
                off = np.linalg.norm(
                    c
                    - (
                        start_ee
                        + np.clip(
                            np.dot(c - start_ee, delta) / np.dot(delta, delta), 0, 1
                        )
                        * delta
                    )
                )
                out = output / (tag + "_" + str(t) + ".npz")
                if not out.exists():
                    np.savez_compressed(
                        out,
                        state=state,
                        q=xyz0[qs],
                        origin=ori,
                        resolution=RESOLUTION,
                        stamp_ns=t,
                    )
                records.append(
                    dict(
                        tag=tag,
                        snapshot=out.name,
                        snapshot_sha256=sha(out),
                        ros_ns=t,
                        measured_q_header_ns=q_records[qs][1],
                        measured_q_available_ns=q_records[qs][0],
                        target_cell=list(key),
                        target_xyz_m=c.tolist(),
                        observed_free_face_neighbours=int(faces),
                        closed_cell_task_corridor_distance_m=float(off),
                        goal_m=goal.tolist(),
                        start_ee_m=start_ee.tolist(),
                        current_ee_m=current.tolist(),
                        token=token,
                        token_bound=token is not None,
                        frontier_evidence=trigger,
                        owner_evidence=source,
                        supporting_last_eight_bundle_stamps=[
                            int(k) for k in history if key in history[k]
                        ],
                        occupied_count=int(np.sum(state == 2)),
                        archive_sha256=rec["result"]["archive_sha256"],
                    )
                )
    save(
        output / (tag + ".json"),
        dict(
            inputs=sources,
            records=records,
            optical_model=str(model.with_name("Arm.urdf")),
            collision_model=str(model),
        ),
    )
    return len(records)


def offline_runtime(meta):
    import torch
    from urdf_parser_py.urdf import URDF
    from check_visibility_self_occlusion import load_collision_primitives
    from validate_visibility_oracle import (
        DEFAULT_SENSOR_FRAMES,
        DEFAULT_JOINT_NAMES,
        find_chain_joints,
    )

    src = URDF.from_xml_file(meta["optical_model"])
    solid = URDF.from_xml_file(meta["collision_model"])
    parts = load_collision_primitives(solid)
    # ROM is the deployed opt-in sweep configuration (same as the visibility
    # node defaults); intersect with the pinned URDF's mechanical limits.
    lo = np.array([-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20])
    hi = -lo
    lo = np.maximum(lo, [src.joint_map[k].limit.lower for k in DEFAULT_JOINT_NAMES])
    hi = np.minimum(hi, [src.joint_map[k].limit.upper for k in DEFAULT_JOINT_NAMES])
    return SimpleNamespace(
        device=torch.device("cuda"),
        q_min_np=lo,
        q_max_np=hi,
        reference_urdf_path=meta["optical_model"],
        self_filter_urdf_path=meta["collision_model"],
        sensor_chains=[
            find_chain_joints(src, "base_link", f) for f in DEFAULT_SENSOR_FRAMES
        ],
        primitives=parts,
        collision_chains=[
            find_chain_joints(solid, "base_link", p["link"]) for p in parts
        ],
        cons_hfov=50.0,
        cons_vfov=66.0,
        cons_z_min=0.20,
        cons_z_max=0.70,
        cons_delta=0.01,
    )


def measure(root, output, tags):
    import torch
    from viewpoint_search import ViewpointSearch

    torch.set_num_threads(1)
    env = root / STUDY / "612_round5/e1/tracking_envelope.json"
    result = []
    records = [json.loads((output / (tag + ".json")).read_text()) for tag in tags]
    search = ViewpointSearch(
        offline_runtime(records[0]), env, original_unknown_m=0.00075
    )
    for meta in records:
        for rec in meta["records"]:
            path = output / rec["snapshot"]
            if sha(path) != rec["snapshot_sha256"]:
                raise ValueError("Frozen packet SHA changed")
            with np.load(path) as f:
                snap = dict(
                    origin=f["origin"],
                    resolution=float(f["resolution"]),
                    state=f["state"],
                    stamp_ns=int(f["stamp_ns"]),
                    frame="base_link",
                )
                q = f["q"]
            answer = search.search(snap, q, rec["target_cell"])
            while search.lock.locked():
                time.sleep(0.005)
            result.append(dict(**rec, search=answer))
    save(
        output / "gpu_results.json",
        dict(
            device=torch.cuda.get_device_name(),
            source_sha256=sha(
                SRC / "src/care_visibility_cdf/scripts/viewpoint_search.py"
            ),
            clearance_envelope_sha256=sha(env),
            actual_ray_measurement=False,
            records=result,
        ),
    )
    from collections import Counter

    print(Counter(x["search"]["status"] for x in result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "gpu"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tags", nargs="+", default=TAGS)
    args = p.parse_args()
    if args.mode == "freeze":
        for tag in args.tags:
            print(tag, freeze(args.root, tag, args.output), flush=True)
    else:
        measure(args.root, args.output, args.tags)
