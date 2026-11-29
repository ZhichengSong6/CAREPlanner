#!/usr/bin/env python3
"""Replay q1 on the physical exposure clock and locate each new voxel's first simulated source."""

import argparse
from pathlib import Path

import numpy as np

from oracle_exploration import STUDY, read, write
from oracle_path import motion_samples
from oracle_ray_model import DepthOracle, raw_world_endpoint
from oracle_source_clock import ExposureClock


def ray_record(optics, head, sid, image, pixel, surface, rays, flat):
    px = int(pixel[flat])
    depth = float(rays[0][px])
    xyz, endpoint = raw_world_endpoint(head, optics.pixels[px], depth)
    return dict(
        head=sid,
        pixel_uv=optics.uv[px].tolist(),
        finite_depth_m=depth,
        source_surface=optics.names[surface[flat]],
        raw_endpoint_m=xyz.tolist(),
        raw_endpoint_flat=endpoint,
        endpoint_in_cell=endpoint == flat,
        return_kind="environment_hit" if rays[2][px] == 1 else "self_clipped_hit",
        mapped_evidence="occupied_endpoint" if image[flat] == 2 else "free_segment",
    )


def first_step(root, out, scene, seed):
    run = out / "exploration" / (scene + "_" + str(seed))
    one = read(run / "q1_star.json")
    selection = next(s for s in read(run / "selections.json") if "execution" in s)
    if not np.allclose(selection["start_q"], np.zeros(7)) or not np.allclose(
        selection["q"], one["q1_star"]
    ):
        raise ValueError(
            "The first reached selection must start at the original idle pose"
        )
    tag = "c616f2empty1" if scene == "baseline" else "c616f2clutter1"
    meta = read(out / tag / "validation.json")
    receipt = read(out / tag / "exposure_clock.json")
    folder = (
        root / ".runtime_tmp" / tag / "baseline/fixed/runtime/src/arm_description/urdf"
    )
    optics = DepthOracle(
        folder / "Arm.urdf",
        folder / "Arm_with_self_filter_collision.urdf",
        meta["world"],
        8,
    )
    clock = ExposureClock(receipt["cycle_seconds"], receipt["head_exposure_seconds"])
    with np.load(out / tag / "cells.npz") as original:
        state = original["initial_prior"].astype(np.uint8)
        roi = original["roi"]
    target = one["suggested_cell"]["flat"]
    timeline = {}
    target_first_occupied = []

    def exposure(t, q, bodies, cameras, ids, record):
        predictions = []
        merged = np.zeros_like(state)
        for sid in ids:
            head = cameras[sid]
            rays = optics.rays(bodies, head)
            image, px, surf = optics.map_rays(head, rays)
            np.maximum(merged, image, out=merged)
            predictions.append((head, sid, image, px, surf, rays))
        if record:
            stamp = int(
                receipt["source_window_ros_ns"][0] + round((t % clock.duration) * 1e9)
            )
            for flat in np.flatnonzero((state == 0) & (merged != 0)):
                flat = int(flat)
                sources = [
                    ray_record(optics, *p, flat) for p in predictions if p[2][flat]
                ]
                timeline[flat] = dict(
                    flat=flat,
                    time_since_start_s=t,
                    historical_clock_stamp_ns=stamp,
                    q=q.tolist(),
                    state=int(merged[flat]),
                    within_roi=bool(roi[flat]),
                    simultaneous_head_witnesses=sources,
                )
            if merged[target] == 2 and not target_first_occupied:
                target_first_occupied.append(
                    dict(
                        time_since_start_s=t,
                        historical_clock_stamp_ns=stamp,
                        q=q.tolist(),
                        sources=[
                            ray_record(optics, *p, target)
                            for p in predictions
                            if p[2][target] == 2
                        ],
                    )
                )
        np.maximum(state, merged, out=state)

    q0 = np.zeros(7)
    bodies, heads = optics.frames(q0)
    now = clock.settle_until(0.0)
    for t, ids in sorted(clock.events(0.0, now).items()):
        exposure(t, q0, bodies[0], heads[0], ids, False)
    initial = state.copy()
    motion_start = now
    for edge in selection["execution"]:
        if edge.get("action") == "certified_endpoint_hold":
            q = np.asarray(edge["q"])
            b, h = optics.frames(q)
            if not np.isclose(edge["start_s"], now, atol=1e-9):
                raise ValueError("Endpoint clock differs")
            for t, ids in sorted(clock.events(now, edge["end_s"]).items()):
                exposure(t, q, b[0], h[0], ids, True)
            now = edge["end_s"]
            continue
        a, b = np.asarray(edge["start_q"]), np.asarray(edge["end_q"])
        epochs = clock.events(now, now + edge["time_s"])
        keys = sorted(epochs)
        qs, _, capture = motion_samples(a, b, now, keys)
        qs = qs[capture]
        bs, hs = optics.frames(qs)
        for t, q, body, heads in zip(keys, qs, bs, hs):
            exposure(t, q, body, heads, epochs[t], True)
        now += edge["time_s"]
    if sorted(timeline) != sorted(selection["acquired_cells"]):
        raise ValueError(
            "Independent first-source replay differs from the selected route"
        )
    elapsed = sorted(
        timeline.values(), key=lambda r: (r["time_since_start_s"], r["flat"])
    )
    result = dict(
        scene=scene,
        seed=seed,
        q1_star=one["q1_star"],
        target_flat=target,
        source_semantics="Actual historical sensor-head exposure schedule; analytically rendered case014 depths at the new offline pose. No raw depth or online first-known mark was used as a prediction.",
        historical_clock_source=tag,
        bag_sha256=receipt["bag_sha256"],
        motion_start_time_s=motion_start,
        first_step_end_time_s=now,
        known_before_motion=int(np.sum(initial != 0)),
        target_before_motion=int(initial[target]),
        known_after_first_step=int(np.sum(state != 0)),
        target_after_first_step=int(state[target]),
        endpoint_view_gain=one["gain_end_view_vs_previous_known"],
        endpoint_view_new_cells=sorted(one["newly_known_end_view_cells"]),
        full_motion_gain=len(timeline),
        full_motion_new_cells=sorted(timeline),
        full_motion_new_roi_cells=sorted(k for k in timeline if roi[k]),
        target_first_known=timeline[target],
        target_first_mapped_environment_endpoint=next(
            iter(target_first_occupied), None
        ),
        per_cell_first_sources=elapsed,
    )
    write(run / "q1_step_first_sources.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", choices=("baseline", "height_clutter"), required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    root = args.workspace.resolve()
    result = first_step(root, root / STUDY / "612_round7/g4", args.scene, args.seed)
    print(
        result["scene"],
        result["seed"],
        result["full_motion_gain"],
        result["target_first_known"],
        flush=True,
    )
