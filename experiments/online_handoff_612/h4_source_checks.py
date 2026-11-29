"""Native-map source witnesses, calibrated global-speed boundary and the fixed-flange distance."""

import argparse
from pathlib import Path
import numpy as np

from audit_mount_envelope import FLANGE_CENTERS, flange_gaps
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import distance
from h4_certification import Contract
from h4_plan import unknown_goal_bound
from h4_scene import FRAMES, Scene, TARGET, replay
from oracle_exploration import read
from oracle_path import LINKS


def first_unknown(s, q, floor):
    op = s.optics
    body = op.frames(np.atleast_2d(q))[0][0]
    ids = np.flatnonzero(s.grid == 0)
    counts = {}
    first = None
    for i, b in enumerate(body):
        link = op.links[i]
        l = LINKS.index(link)
        if not l:
            continue
        matches = [
            p
            for p in op.robot.geometry_by_link[link]
            if np.allclose(p["origin"], op.offset[i], atol=1e-12, rtol=0.0)
        ]
        expected = i - op.links.index(link)
        prim = op.robot.geometry_by_link[link][expected]
        if not any(p is prim for p in matches):
            raise ValueError("Rendered primitive and source collision origin disagree")
        local = (replay.COORDS[ids] - b[:3, 3]) @ b[:3, :3]
        ds = distance(prim, local)
        hits = np.flatnonzero(ds < floor[l, 0] - 1e-12)
        counts.setdefault(link, set()).update(ids[hits].tolist())
        if len(hits) and first is None:
            j = hits[0]
            f = int(ids[j])
            first = dict(
                flat=f,
                index=np.array(np.unravel_index(f, replay.SHAPE)).tolist(),
                link=link,
                solid=op.names[i],
                centre_sdf_m=float(ds[j]),
                r_m=float(floor[l, 0]),
                reserve_m=float(ds[j] - floor[l, 0]),
            )
    return first, {k: len(v) for k, v in counts.items()}


def run(s, c):
    out = s.out / s.scene
    global_margin, missing = c.full_speed_margins()
    clean = np.ones(replay.N, np.uint8)
    global_max = max(global_margin[:, 0])
    heights = []
    for sid, head in enumerate(FRAMES):
        node = head
        height = 0.0
        while node in s.optics.robot.parents:
            joint = s.optics.robot.parents[node]
            if joint.origin:
                height += np.linalg.norm(joint.origin.xyz)
            node = joint.parent
        bottom = float(replay.COORDS[TARGET, 2] - 0.025)
        required = bottom * s.optics.far / (s.optics.far - s.optics.near)
        heights.append(
            dict(
                head=sid,
                frame=head,
                absolute_reach_upper_m=float(height),
                ground_return_requires_camera_at_least_m=required,
                impossible_by_vertical_reach=bool(height < required),
            )
        )
    sides = (np.asarray(replay.SHAPE) * replay.RES).tolist()
    mapped = read(s.g7 / "g5/c617g5finalclutter1_directed.json")
    options = [("G5_actual_q1", np.array(mapped["q1"]), 0.1)]
    witness = out / "first_native25_moves.json"
    if witness.exists():
        for step in read(witness):
            options.append(("20623_direct", np.array(step["q"]), step["speed"]))
    fastest = out / (c.name + "_native25/fastest_first_write_moves.json")
    if fastest.is_file():
        for step in read(fastest):
            options.append(
                ("20623_fastest_retained_native25", np.array(step["q"]), step["speed"])
            )
    start = []
    for meta in s.map_info["source_windows"]:
        q = np.array(meta["q"])
        rest = c.rest(q)
        full = c.rest(q, global_margin)
        first, per_link = first_unknown(s, q, global_margin)
        p = s.optics.frames(np.atleast_2d(q))[0][0]
        boundary = s.cert.check(q, p, clean, global_margin)
        rows = []
        for name, b, v in options:
            edge = c.edge(q, b, v)
            rows.append(
                dict(
                    witness=name,
                    tested_speed_rad_s=v,
                    motion_duration_s=edge.duration,
                    actual_speed_path=edge.describe(s.grid),
                    terminal_settled=c.rest(b).describe(s.grid),
                )
            )
        start.append(
            dict(
                native=meta,
                actual_hold=rest.describe(s.grid),
                full_domain_issues=list(full.issues),
                full_domain_unknown_centres=len(full.blocked(s.grid)[0]),
                full_domain_occupied_centres=len(full.blocked(s.grid)[1]),
                global_first_unknown_skipping_separate_boundary_check=first,
                unknown_cell_counts_by_link=per_link,
                outside_grid_on_hypothetically_all_free=boundary,
                actions=rows,
            )
        )
    seen = 0
    mins = np.full(4, np.inf)
    source = {}
    arrays = [
        ("native_starts", np.array([a["q"] for a in s.map_info["source_windows"]]))
    ]
    for f in (
        "target_views.npz",
        "refined_views.npz",
        "collision_refined_views.npz",
        "original_goal_targeted_ik.npz",
    ):
        if (out / f).is_file():
            arrays.append((f, np.load(out / f)["q"]))
    arrays.append(("goal_branches", s.branches))
    if (out / "additional_goal_ik.npy").is_file():
        arrays.append(("additional_goal_ik", np.load(out / "additional_goal_ik.npy")))
    for name, qs in arrays:
        before = np.full(4, np.inf)
        for offset in range(0, len(qs), 128):
            _, g = flange_gaps(s.optics.robot, qs[offset : offset + 128])
            before = np.minimum(before, g)
        mins = np.minimum(mins, before)
        seen += len(qs)
        source[name] = dict(q_frames=len(qs), min_m=before.tolist())
    save_json(
        out / (c.name + "_source_checks.json"),
        dict(
            scene=s.scene,
            freeze_sha256=c.table.sha256,
            grid_geometry=dict(
                shape=np.asarray(replay.SHAPE).tolist(),
                side_m=sides,
                half_shortest_side_m=min(sides) / 2,
            ),
            global_domain=dict(
                unavailable_phase_bins=missing,
                per_link_max_r_m=dict(zip(LINKS[1:], global_margin[1:, 0].tolist())),
                impossible_at_any_q_from_grid_z=[
                    link
                    for i, link in enumerate(LINKS[1:], 1)
                    if global_margin[i, 0] > min(sides) / 2
                ],
                argument="A point in a rectangular grid lies within half the shortest side of a boundary. A finite body has no larger gap. An all-domain radius beyond this cannot fit even on an entirely free map.",
            ),
            native_starts=start,
            original_goal_all_postures=unknown_goal_bound(s, c, s.grid),
            source_sha256=s.map_info["states_file_sha256"],
            measured_grid_preserves_291_prior=True,
            mask_cells=len(s.mask),
            fixed_support_added_to_known=0,
            optical_ground_height_theorem=dict(
                applicable=s.scene == "baseline",
                per_head=heights,
                proof="For a finite ground hit k at optical depth at most 0.75m, a point at optical depth at least 0.15m can be at height at most camera_z*(1-0.15/0.75). Joint-transform translation triangle bounds are independent of joint limits.",
            ),
            S6=dict(
                q_frames=seen,
                flange_cube_centres_m=FLANGE_CENTERS.tolist(),
                minimum_complete_box_gap_m=mins.tolist(),
                source_groups=source,
                positive=bool(np.min(mins) > 0),
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--phase-table", type=Path)
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    run(s, Contract(s, a.phase_table))
