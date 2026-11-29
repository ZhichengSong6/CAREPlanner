"""Associate each retained optical witness with its held and straight approach map prerequisites."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_joint_gap import edge
from oracle_exploration import read


def run(scene, package, table, kind):
    dy = read(package / "dynamic_union.json")
    au = ProfileAudit(scene, table, kind)
    with np.load(package / "state.npz") as z:
        state, anchor = z["state"], z["anchor"]
    cache = {}
    rows = []
    for gid in dy["hypothetically_free"]:
        v = read(package / "views" / (str(gid) + ".json"))
        selected = v["best_views"][:1]
        if not selected:
            rows.append(dict(flat=gid, has_optical_witness=False))
            continue
        s = selected[0]
        q = np.array(s["q"])
        key = tuple(np.round(q, 10))
        if key not in cache:
            req = edge(au.c, au.hold, anchor, q, 0.004)
            u, o = req.blocked(state)
            if req.issues or len(o):
                req = edge(au.c, au.hold, anchor, q, 0.001)
                u, o = req.blocked(state)
            if np.max(abs(anchor - q)) < 1e-7:
                parts = []
                why = None
                secs = 0.0
                certified = True
            elif not len(u) and not len(o) and not req.issues:
                parts, why = au.certificate([anchor, q], state, max_evaluated_s=120.0)
                secs = sum(p["prefix_s"] for p in parts) if parts else None
                certified = parts is not None
            else:
                parts = None
                why = "independent_physical_or_static_centre_constraint"
                secs = None
                certified = False
            cache[key] = dict(
                q=q.tolist(),
                unknown_static_swept_by_link=req.describe(state)[
                    "unknown_cells_and_link_bits"
                ],
                occupied_static_swept_by_link=req.describe(state)[
                    "occupied_cells_and_link_bits"
                ],
                physical_or_domain_flags=list(req.issues),
                speed_profile_and_fallbacks_accepted=certified,
                profile_s=secs,
                refusal=why,
            )
        rows.append(
            dict(
                flat=gid,
                has_optical_witness=True,
                best_hold_prerequisites=s["unknown_at_hold"],
                optical_heads=[m["head"] for m in s["measurement"]],
                straight_approach=cache[key],
            )
        )
    save_json(
        package / "view_approaches.json",
        dict(
            dynamic_gap_sha256=sha(package / "dynamic_union.json"),
            source_table_sha256=sha(table),
            role="Direct path from the post-20623 anchor or actual empty-scene native start. Missing-centre sweeps include conservative continuous bounds. Other routes may exist.",
            cells=rows,
        ),
    )
    print(scene.scene, kind, "unique_view_approaches", len(cache), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--kind", default="g2")
    a = p.parse_args()
    run(Scene(a.workspace, a.scene), a.directory, a.table, a.kind)
