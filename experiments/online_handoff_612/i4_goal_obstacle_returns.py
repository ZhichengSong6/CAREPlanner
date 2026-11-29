"""Trace the first simulated occupied writes on the selected path to native pixels and world surfaces."""

import argparse
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import advance
from i4_replay_profile import Curve, writing_rows
from i5_free_grid import RULES
from oracle_exploration import STUDY, read


def centre_to_surface(optics, surface, point):
    index = optics.names.index(surface)
    pose = optics.env[index - optics.nbody]
    p = pose[:3, :3].T @ (point - pose[:3, 3])
    half = optics.sizes[index]
    if optics.kinds[index] == 1:
        d = abs(p) - half
    elif optics.kinds[index] == 2:
        d = np.array([np.linalg.norm(p[:2]) - half[0], abs(p[2]) - half[2]])
    else:
        return float(p[2])
    return float(np.linalg.norm(np.maximum(d, 0)) + min(0, d.max()))


def first_packet(scene, curve, start, end, fused, flat):
    lag = max(
        (j["fused_stamp_ns"] - j["physical_stamp_ns"]) * 1e-9
        for j in scene.clock_identity.values()
    )
    events = scene.clock.events(
        max(0.0, fused - lag - 1e-7), min(end + 1e-7, fused + 1e-7)
    )
    events_at_stamp = []
    for t, heads in events.items():
        cycle = int(t // scene.clock.duration)
        key = round((t - cycle * scene.clock.duration) * 1e9)
        for head in heads:
            src = scene.clock_identity[(head, key)]
            ft = t + (src["fused_stamp_ns"] - src["physical_stamp_ns"]) * 1e-9
            if abs(ft - fused) < 5e-10:
                events_at_stamp.append((src["input_sha256"], t, head, cycle, src))
    for _, t, head, cycle, src in sorted(events_at_stamp):
        q = curve.sample(np.array([t - start]))[0]
        b, h = scene.optics.frames(q)
        rays = writing_rows(scene, b[0], h[0, head], flat)
        hits = [row for row in rays if row["occupied"] and row["physical_hit"] == 1]
        if hits:
            for row in hits:
                end_point = np.array(row["adapted_end_m"])
                if list(replay.indices(end_point[None, :])) != [flat]:
                    raise ValueError(
                        "Optical endpoint does not lie in the native occupied cell"
                    )
                row["actual_hit_offset_from_cell_centre_m"] = float(
                    np.linalg.norm(end_point - replay.COORDS[flat])
                )
                row["cell_centre_signed_distance_to_hit_solid_m"] = centre_to_surface(
                    scene.optics, row["surface"], replay.COORDS[flat]
                )
            return dict(
                flat=flat,
                centre_m=replay.COORDS[flat].tolist(),
                head=head,
                fused_s=fused,
                exposure_s=t,
                clock_cycle=cycle,
                archived_clock_sha256=src["input_sha256"],
                archived_exposure_ns=src["physical_stamp_ns"],
                archived_fused_ns=src["fused_stamp_ns"],
                q_at_exposure=q[0].tolist(),
                occupied_writers=hits,
            )
    raise ValueError(
        "Native occupied transition lacked a physical pixel at its fusion time"
    )


def run(root):
    stage = root / STUDY / "612_round9"
    pack = stage / "i4/height_clutter/g2/native25"
    input_path = pack / "cross_checked_search.json"
    search = read(input_path)["best_validated"]
    cells = np.array(search["after"]["native25"]["occupied_ids"], dtype=int)
    scene = Scene(root, "height_clutter")
    model = stage / "i1/g2_measured_brake_envelope.json"
    profile = ProfileAudit(scene, model, "g2")
    if profile.library_sha != read(stage / "i2/gate.json")["reference_library_sha256"]:
        raise ValueError(
            "Selected path and production certifier must use the same native library"
        )
    first = read(stage / "i2/final/profiles/c617g5finalclutter1_20623.json")
    ages = np.broadcast_to(
        initial_last_seen(scene), (len(RULES), len(scene.grid))
    ).copy()
    grids = np.broadcast_to(scene.grid, ages.shape).copy()
    if (grids[0, cells] != 0).any():
        raise ValueError("Source grid already contained a targeted obstacle")
    t = 0.0
    rows = {}
    q = np.asarray(first["vertices"][0])
    for step, target in enumerate(
        [first["vertices"][-1]] + [s["q"] for s in search["steps"]]
    ):
        if step == 0:
            parts = first["segments"]
        else:
            parts, failure = profile.certificate(
                [q, target], grids[0], max_evaluated_s=120.0
            )
            if not parts:
                raise ValueError(failure)
        curve = Curve(dict(segments=parts))
        grids, ages, end, receipts = advance(scene, curve, t, grids, ages, cells)
        for fused, ids, states in receipts["transitions"]:
            for flat in cells:
                is_cell = ids == flat
                if flat in rows or not (is_cell & (states == 2)).any():
                    continue
                witness = first_packet(scene, curve, t, end, fused, int(flat))
                rows[int(flat)] = dict(step_including_anchor=step + 1, **witness)
        t, q = end, np.asarray(target)
        if len(rows) == len(cells):
            break
    if len(rows) != len(cells):
        raise ValueError("Missing a causal occupied transition")
    save_json(
        pack / "occupied_source_pixels.json",
        dict(
            source_search_sha256=sha(input_path),
            envelope_sha256=sha(model),
            native_library_sha256=profile.library_sha,
            world_sha256=scene.meta["world_sha256"],
            occupied_source_pixels=list(rows.values()),
            provenance="Offline Gazebo-world geometry rendered on original sensor timestamps. No live case014 packet was acquired.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    run(p.parse_args().workspace.resolve())
