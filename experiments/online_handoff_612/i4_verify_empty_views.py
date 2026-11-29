"""Check explicit empty-world ground-ray candidates against the actual camera, FCL solids and two approach maps."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from h4_view_search import inspect, REASONS
from i4_joint_gap import static_contract, edge
from i4_replay_profile import writing_rows
from i5_free_grid import head_image
from oracle_exploration import STUDY, read


def measure(root, files):
    scene = Scene(root, "baseline")
    d = root / STUDY / "612_round9"
    dirs = d / "i4/empty_directed_geometry"
    dirs.mkdir(parents=True, exist_ok=True)
    op = scene.optics
    for path in files:
        raw = read(path)
        q = np.asarray(raw["q"])
        sid = int(raw["head"])
        uv = raw["pixel"]
        b, hh = op.frames(q[None])
        b = b[0]
        hh = hh[0]
        head = hh[sid]
        ray = op.rays(b, head)
        idx = int(np.flatnonzero(np.all(op.uv == uv, axis=1))[0])
        why, _, _, _, _, _ = inspect(op, b, hh, 20623, scene.grid)
        status, _ = head_image(scene, b, head, sid, [20623])
        writers = writing_rows(scene, b, head, 20623)
        wire = next((v for v in writers if v["pixel_uv"] == uv), None)
        held = {}
        collision = []
        for typ, src in [
            ("g2", "i1/g2_measured_brake_envelope.json"),
            ("two_dimensional", "i5/measured_reference_envelope.json"),
        ]:
            c, r = static_contract(scene, d / src, typ)
            st = c.rest(q, r)
            move = edge(c, r, scene.q0, q, 0.003)
            held[typ] = dict(
                table_sha256=sha(d / src),
                terminal=st.describe(scene.grid),
                direct_approach=move.describe(scene.grid),
            )
            if typ == "g2":
                for x in range(len(b)):
                    for y in range(x + 1, len(b)):
                        ix = [x, y]
                        pair = np.zeros(2, np.int32)
                        if (
                            abs(int(scene.cert.owners[x]) - int(scene.cert.owners[y]))
                            <= 1
                        ):
                            continue
                        depth = c.sdf.self_overlap(
                            np.ascontiguousarray(b[ix]),
                            op.kinds[ix],
                            op.sizes[ix],
                            scene.cert.owners[ix],
                            2,
                            pair,
                        )
                        if depth > 0:
                            collision.append(
                                dict(
                                    a=op.names[x],
                                    b=op.names[y],
                                    link_a=op.links[x],
                                    link_b=op.links[y],
                                    penetration_m=depth,
                                )
                            )
        collision.sort(key=lambda x: -x["penetration_m"])
        result = dict(
            input=raw,
            input_sha256=sha(path),
            collision_sha256=sha(scene.collision),
            world_sha256=scene.meta["world_sha256"],
            reached_target_pixel=wire is not None and wire["free"],
            named_pixel=wire,
            physical_hit_kind=int(ray[2][idx]),
            optical_depth_m=float(ray[0][idx]),
            surface=op.names[int(ray[1][idx])],
            first_reasons_all_8_heads=[REASONS[i] for i in why[:, 0]],
            all_native_writers=writers,
            native_and_four_thresholds=status[:, 20623].tolist(),
            nonadjacent_positive_volume_pairs=collision,
            contracts=held,
            geometry_accepted=not collision and not st.issues,
        )
        save_json(dirs / (path.stem + ".json"), result)
        print(path.name, sid, result["reached_target_pixel"], collision[:1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--files", nargs="+", type=Path, required=True)
    a = p.parse_args()
    measure(a.workspace, a.files)
