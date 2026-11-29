"""Export one already-certified native-25 H4 objective with a complete, independently traced predicted cell ledger."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract, Motion
from h4_route_replay import before_target_cells
from h4_scene import Scene, TARGET, W, replay
from oracle_exploration import read
from oracle_first_step import ray_record
from slow_motion_attribution import archive_case


def zipper_sha(archive, name):
    h = hashlib.sha256()
    with ZipFile(archive) as z, z.open(name) as stream:
        for buf in iter(lambda: stream.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def export(scene, c, dest, tag):
    base = scene.out / scene.scene
    source = base / "source_paired" / (c.name + "_native25_" + tag + ".json")
    doc = read(source)
    step = doc["steps"][0]
    scene.load_source_clock(tag)
    if (
        doc["mode"] != "native25"
        or len(doc["steps"]) != 1
        or doc["table_sha256"] != c.table.sha256
        or doc["source_clock_sha256"] != sha(scene.clock_path)
        or doc["final_s"] > 20.0
        or step["post_target_state"] != 1
        or not step["before"]["passes"]
        or not step["after"]["passes"]
    ):
        raise ValueError("Eligible frozen 20s single-step witness required")
    if not np.allclose(scene.q0, step["q_start"], atol=1e-12, rtol=0):
        raise ValueError("Start differs")
    qstar = step["q_end"]
    peak = step["controller_joint_speed_rad_s"]
    move = Motion(scene.q0, np.asarray(qstar), peak)
    native = next(r for r in scene.map_info["source_windows"] if r["tag"] == tag)
    with np.load(scene.old / "c616f2clutter1/cells.npz") as data:
        roi = data["roi"].astype(bool)
    with np.load(source.with_suffix(".map.npz")) as data:
        expected = data["final"].copy()
    groups = defaultdict(list)
    with gzip.open(source.parent / doc["predicted_packet_file"], "rt") as stream:
        for packet in json.load(stream)[0]:
            ident = packet["archived_clock_frame"]
            key = (packet["earliest_fused_rel_s"], ident["input_sha256"])
            groups[key].append(packet)
    initial = scene.grid.copy()
    state = initial.copy()
    timeline = {}
    for (t, fused_hash), packets in sorted(groups.items()):
        rays = []
        joint = np.zeros_like(state)
        for rec in packets:
            q = move.sample(rec["predicted_rel_s"])[0]
            body, heads = scene.optics.frames(np.atleast_2d(q))
            headid = rec["head"]
            head = heads[0, headid]
            raw = scene.optics.rays(body[0], head)
            image, pixel, surface = scene.optics.map_rays(head, raw)
            np.maximum(joint, image, out=joint)
            rays.append((rec, q, head, headid, image, pixel, surface, raw))
        for flat in np.flatnonzero((state == 0) & (joint != 0)):
            flat = int(flat)
            found = []
            for rec, q, head, h, img, px, sf, raw in rays:
                if not img[flat]:
                    continue
                rr = ray_record(scene.optics, head, h, img, px, sf, raw, flat)
                rr.update(
                    q_at_exposure=q.tolist(),
                    source_clock=rec["archived_clock_frame"],
                    predicted_exposure_s=rec["predicted_rel_s"],
                )
                found.append(rr)
            order = sorted(
                found,
                key=lambda r: (
                    -int(r["mapped_evidence"] == "occupied_endpoint"),
                    r["predicted_exposure_s"],
                ),
            )
            timeline[flat] = dict(
                flat=flat,
                time_since_start_s=t,
                historical_clock_stamp_ns=order[0]["source_clock"]["physical_stamp_ns"],
                q=order[0]["q_at_exposure"],
                state=int(joint[flat]),
                within_roi=bool(roi[flat]),
                simultaneous_head_witnesses=order,
            )
        np.maximum(state, joint, out=state)
    if (
        not np.array_equal(state, expected)
        or state[TARGET] != 1
        or TARGET not in timeline
    ):
        raise ValueError(
            "Independent native renderer does not recover every predicted map cell"
        )
    terminal, rays = scene.full_image(qstar, "native25")
    qualified = []
    for row in rays:
        if row["physical_hit"] != 1 or row["mapped"] != 1:
            continue
        if np.any(expected[before_target_cells(row)] == 2):
            continue
        idx = np.floor(
            (np.asarray(row["endpoint_m"]) - replay.LO) / replay.RES + 0.5
        ).astype(int)
        endpoint = (
            int(np.ravel_multi_index(idx, replay.SHAPE))
            if np.all((idx >= 0) & (idx < replay.SHAPE))
            else -1
        )
        qualified.append(
            dict(
                head=row["head"],
                pixel_uv=row["pixel"],
                source_surface=row["surface"],
                raw_endpoint_m=row["endpoint_m"],
                raw_endpoint_flat=endpoint,
                raw_endpoint_in_selected_cell=endpoint == TARGET,
                return_kind="environment_hit",
                finite_depth_m=row["depth_m"],
                evidence="observed_free_segment",
                valid_interval_origin_m=row["origin_m"],
                free_sample_m=row["free_sample_m"],
            )
        )
    if not qualified:
        raise ValueError("Endpoint lacks a physical external free writer")
    strength = Counter(r["head"] for r in qualified)
    qualified.sort(key=lambda r: (-strength[r["head"]], r["head"], r["pixel_uv"]))
    ids = np.flatnonzero((initial == 0) & (terminal != 0)).tolist()
    # Compatible canonical geometry identity with the native certified-path request.
    geom = dict(
        vertices=[scene.q0.tolist(), qstar],
        map_ns=native["grid_header_ns"],
        map_sha256=native["map_state_sha256"],
        envelope_sha256=c.table.sha256,
    )
    geom["path_id"] = hashlib.sha256(
        json.dumps(
            geom, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    spec = dict(
        experiment="target_sequence",
        scene="height_clutter",
        seed=2026112620,
        selection_source="H4 first native guarded FREE write to flat 20623, duration-ordered bounded speed search, original height_clutter G5 map.",
        q1_star=qstar,
        certified_joint_speed=peak,
        certified_joint_acceleration=move.accel,
        offline_endpoint_reached=True,
        gain_end_view_vs_previous_known=len(ids),
        newly_known_end_view_cells=ids,
        suggested_cell=dict(
            flat=TARGET,
            index=np.array(np.unravel_index(TARGET, replay.SHAPE)).tolist(),
            center_m=replay.COORDS[TARGET].tolist(),
            within_roi=bool(roi[TARGET]),
            accumulated_state_after_arrival=int(state[TARGET]),
            end_view_predicted_state=int(terminal[TARGET]),
            predicted_source_rays=qualified,
        ),
        source_native_grid=native,
        geometry_path=geom,
        calibration_sha256=c.table.sha256,
        contract=c.name,
        physical_witness_file=str(source),
        physical_witness_sha256=sha(source),
        source_clock_sha256=sha(scene.clock_path),
        world_sha256=scene.meta["world_sha256"],
        collision_sha256=scene.meta["collision_sha256"],
        whole_path_duration_s=step["motion_end_s"],
        first_valid_exposure_s=doc["first_external_target_free_s"],
        first_valid_fused_s=doc["first_external_target_fused_s"],
        all_required_exposures_fused_s=doc["final_s"],
        full_speed_H3_authorization=False,
        meaning="Prospective target offer. Native path, live map, trajectory and execution checks apply before any command.",
    )
    if c.name == "h2":
        freeze = scene.out.parent / "h2/freeze.json"
        if read(freeze)["model_sha256"] != c.table.sha256:
            raise ValueError("H2 source is not the frozen physical training table")
        spec["frozen_training_receipt_sha256"] = sha(freeze)
        spec["independent_physical_validation"] = (
            "Separate from the offline certificate; see 612_round8/h2/independent_validation.json and H3 full-domain admission."
        )
    _, arc, _ = archive_case(scene.root, tag)
    truth = dict(
        scene=scene.scene,
        seed=2026112620,
        q1_star=qstar,
        target_flat=TARGET,
        source_semantics="Measured original head clocks and packet fusion timestamps, re-rendered finite case014 world surfaces at the new measured-start path, native 25mm sampling and original endpoint guard.",
        historical_clock_source=tag,
        bag_sha256=zipper_sha(arc, "run/geometry_observations.bag"),
        archive_sha256=native["archive_sha256"],
        native_start_grid_ns=native["grid_header_ns"],
        native_start_grid_sha256=native["map_state_sha256"],
        motion_start_time_s=0.0,
        first_step_end_time_s=doc["final_s"],
        target_before_motion=int(initial[TARGET]),
        known_before_motion=int(np.count_nonzero(initial)),
        known_after_first_step=int(np.count_nonzero(state)),
        target_after_first_step=int(state[TARGET]),
        endpoint_view_gain=len(ids),
        endpoint_view_new_cells=ids,
        full_motion_gain=len(timeline),
        full_motion_new_cells=sorted(timeline),
        full_motion_new_roi_cells=sorted(k for k in timeline if roi[k]),
        target_first_known=timeline[TARGET],
        target_first_mapped_environment_endpoint=None,
        per_cell_first_sources=sorted(
            timeline.values(), key=lambda r: (r["time_since_start_s"], r["flat"])
        ),
        predicted_packet_sha256=doc["predicted_packet_sha256"],
        geometry_path_sha256=geom["path_id"],
    )
    dest.mkdir(exist_ok=True, parents=True)
    save_json(dest / "q1_step_first_sources.json", truth)
    spec["first_sources_sha256"] = sha(dest / "q1_step_first_sources.json")
    save_json(dest / "q1_star.json", spec)
    sys.path.insert(0, str(W / "src/care_visibility_cdf/scripts"))
    from viewpoint_goal import read_oracle_step

    actual = read_oracle_step(dest / "q1_star.json", sha(dest / "q1_star.json"))
    if (
        actual["cell"] != tuple(spec["suggested_cell"]["index"])
        or actual["sensor"] != qualified[0]["head"]
        or actual["speed"] != peak
        or actual["experiment"] != "target_sequence"
    ):
        raise ValueError("Retained objective fails the actual online Python loader")
    print(
        dest,
        sha(dest / "q1_star.json"),
        sha(dest / "q1_step_first_sources.json"),
        len(timeline),
        strength,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--tag", default="c617g5finalclutter1")
    a = p.parse_args()
    s = Scene(a.workspace, "height_clutter")
    export(s, Contract(s, a.phase_table), a.out, a.tag)
