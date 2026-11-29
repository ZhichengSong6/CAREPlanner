"""Recompute H4 from retained source archives and a frozen G2 or phase table, without services or a simulator."""

import argparse
from pathlib import Path
import numpy as np

from calibrate_tracking_envelope import save_json
from h4_blocker_receipts import run as receipts
from h4_certification import Contract
from h4_dependencies import run as dependencies
from h4_fast_profiles import run as fast
from h4_goal_approach import audit as goal_approach
from h4_optical_ledger import read_view_bank
from h4_paired_witness import run as pair
from h4_plan import Search
from h4_route_replay import verify
from h4_residual_views import audit as residual_routes, make_bank as residual_ik
from h4_scene import Scene
from h4_source_checks import run as checks
from h4_start_phase import audit as reference_history
from h4_view_search import MODES


def first_geometry(scene, c):
    folder = scene.out / scene.scene
    q, why, physical = read_view_bank(scene, "refined_views.npz")
    ids = np.flatnonzero(
        np.any(why[:, :, 0] == 0, axis=1) & (physical if physical is not None else True)
    )
    for i in sorted(ids, key=lambda k: np.linalg.norm(q[k] - scene.q0)):
        if not c.rest(q[i]).allowed(scene.grid):
            continue
        sparse = c.edge(scene.q0, q[i], 0.025)
        if not sparse.allowed(scene.grid):
            continue
        name = (
            "first_certified_direct.json"
            if c.name == "g2"
            else "h2_first_certified_direct.json"
        )
        _, rays = scene.full_image(q[i], "native25")
        save_json(
            folder / name,
            dict(
                q=q[i].tolist(),
                view=int(i),
                speed=0.025,
                req=sparse.describe(scene.grid),
                source="refined_views.npz",
                rays=rays,
            ),
        )
        for v in (
            1.0,
            0.8,
            0.65,
            0.55,
            0.45,
            0.4,
            0.35,
            0.3,
            0.25,
            0.2,
            0.175,
            0.15,
            0.1,
            0.025,
        ):
            if not c.edge(scene.q0, q[i], v).allowed(scene.grid):
                continue
            moves = [dict(q=q[i].tolist(), speed=v)]
            try:
                proof = verify(
                    scene,
                    c,
                    "native25",
                    moves,
                    folder / (c.name + "_native25_first_witness.json"),
                )
            except ValueError:
                continue
            if proof["first_external_target_fused_s"] is None:
                continue
            if c.name == "g2":
                save_json(folder / "first_native25_moves.json", moves)
            return proof
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--scene", required=True, choices=["baseline", "height_clutter"])
    p.add_argument("--mode", choices=MODES, default="native25")
    p.add_argument(
        "--stage",
        required=True,
        choices=[
            "seed",
            "fast",
            "dependency",
            "graph",
            "source",
            "receipts",
            "paired",
            "goal",
            "residual-ik",
            "residual-routes",
            "reference-history",
        ],
    )
    p.add_argument("--expanded-limit", type=int, default=30)
    p.add_argument("--degree", type=int, default=8)
    p.add_argument("--held-budget", type=int, default=1500)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1000000)
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    c = Contract(s, a.phase_table)
    if not s.clock_identity:
        raise ValueError("Rebuild authenticated source clocks before the frozen study")
    if a.stage == "seed":
        first_geometry(s, c)
    elif a.stage == "fast":
        fast(s, c, 120)
    elif a.stage == "paired":
        pair(s, c)
    elif a.stage == "dependency":
        dependencies(s, c, a.mode, a.held_budget)
    elif a.stage == "graph":
        Search(s, c, a.mode, "certified_graph").run(a.expanded_limit, a.degree)
    elif a.stage == "source":
        checks(s, c)
    elif a.stage == "goal":
        goal_approach(s, c, a.mode, "certified_graph")
    elif a.stage == "residual-ik":
        residual_ik(s, 96)
    elif a.stage == "residual-routes":
        residual_routes(s, c, a.mode, 32)
    elif a.stage == "reference-history":
        if not a.phase_table:
            p.error("reference-history requires the frozen phase durations")
        reference_history(s, a.phase_table)
    else:
        receipts(s, c, 0.1, a.start, a.stop)
