"""Build the three case014 maps with closed cube–Gazebo collision-solid intersection and native observation provenance."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from audit_mount_envelope import FLANGE_CENTERS, flange_gaps
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from oracle_exploration import read, STUDY
from oracle_ray_model import sdf_pose


def box_overlap(centres, half, tf, size):
    """Closed AABB versus OBB by the three face axes of each box and all nine edge cross products."""
    axes = np.eye(3)
    r = tf[:3, :3]
    delta = np.asarray(centres) - tf[:3, 3]
    directions = np.vstack(
        [axes, r.T, np.cross(axes[:, None, :], r.T[None, :, :]).reshape(-1, 3)]
    )
    directions = directions[np.linalg.norm(directions, axis=1) > 1e-12]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = half * np.sum(abs(directions), axis=1) + abs(directions @ r) @ (
        np.asarray(size) / 2
    )
    return np.all(abs(delta @ directions.T) <= radii + 1e-12, axis=1)


def cylinder_overlap(centres, half, tf, radius, length):
    if np.linalg.norm(np.cross(tf[:3, 2], [0, 0, 1])) > 1e-10:
        raise ValueError("Archived world does not have an upright collision cylinder")
    d = abs(np.asarray(centres) - tf[:3, 3])
    xy = np.maximum(d[:, :2] - half, 0.0)
    return (np.sum(xy**2, axis=1) <= (radius + 1e-12) ** 2) & (
        d[:, 2] <= half + 0.5 * length + 1e-12
    )


def world_map(scene):
    source = Path(scene.meta["world"])
    world = ET.parse(source).getroot().find("world")
    ip = {x.findtext("uri"): x for x in world.findall("include")}
    if set(ip) != {"model://ground_plane", "model://sun"}:
        raise ValueError("Missing or unhandled world include")
    # The archived world selects the stock installed model by this URI.
    ground = Path("/usr/share/gazebo-11/models/ground_plane/model.sdf")
    plane = ET.parse(ground).getroot().find("model")
    models = [(plane, sdf_pose(ip["model://ground_plane"]) @ sdf_pose(plane))]
    models.extend((m, sdf_pose(m)) for m in world.findall("model"))
    bits = np.zeros(replay.N, np.uint16)
    rows = []
    half = 0.5 * replay.RES
    for m, mt in models:
        if m.findtext("static") not in ("true", "1"):
            raise ValueError("Unclassified dynamic world solid")
        for link in m.findall("link"):
            for col in link.findall("collision"):
                tf = mt @ sdf_pose(link) @ sdf_pose(col)
                geom = list(col.find("geometry"))
                if len(geom) != 1:
                    raise ValueError("Ambiguous SDF solid")
                g = geom[0]
                if g.tag == "plane":
                    normal = tf[:3, :3] @ np.fromstring(g.findtext("normal"), sep=" ")
                    normal /= np.linalg.norm(normal)
                    if np.linalg.norm(normal - [0, 0, 1]) > 1e-12 or not np.all(
                        np.fromstring(g.findtext("size"), sep=" ")
                        >= 2 * max(abs(replay.COORDS[:, :2].ravel())) + replay.RES
                    ):
                        raise ValueError(
                            "The source ground plane does not cover this grid"
                        )
                    mask = (
                        abs((replay.COORDS - tf[:3, 3]) @ normal)
                        <= half * np.sum(abs(normal)) + 1e-12
                    )
                    size = {"normal": normal.tolist(), "size": g.findtext("size")}
                elif g.tag == "box":
                    size = np.fromstring(g.findtext("size"), sep=" ")
                    mask = box_overlap(replay.COORDS, half, tf, size)
                    size = size.tolist()
                elif g.tag == "cylinder":
                    size = [float(g.findtext("radius")), float(g.findtext("length"))]
                    mask = cylinder_overlap(replay.COORDS, half, tf, *size)
                else:
                    raise ValueError("Unsupported world collision solid " + g.tag)
                bits[mask] |= 1 << len(rows)
                rows.append(
                    dict(
                        model=m.get("name"),
                        link=link.get("name"),
                        collision=col.get("name"),
                        type=g.tag,
                        dimensions=size,
                        world_from_solid=tf.tolist(),
                        closed_voxels=int(np.count_nonzero(mask)),
                    )
                )
    return (
        np.where(bits, 2, 1).astype(np.uint8),
        bits,
        dict(
            collision_sources=rows,
            world_sha256=sha(source),
            ground_model=str(ground),
            ground_model_sha256=sha(ground),
            sun="Gazebo light",
            touching_counts=True,
        ),
    )


def native_after(scene, d, tag):
    scene.load_source_clock(tag)
    if scene.scene == "baseline":
        return (
            scene.grid.copy(),
            scene.q0.copy(),
            0.0,
            dict(
                tag=tag,
                origin="native_pre_task_map",
                clock_sha256=sha(scene.clock_path),
                native_grid_stamp_ns=scene.tick["map_origin_ros_ns"],
                map_state_sha256=scene.tick["map_sha256"],
            ),
        )
    f = d.parent / "612_round9/i4/directed_predictions" / (tag + "_20623.json")
    view = read(f)
    payload = f.with_suffix(".maps.npz")
    profile = d.parent / "612_round9/i2/final/profiles" / (tag + "_20623.json")
    if (
        sha(payload) != view["maps_sha256"]
        or sha(profile) != view["source_curve"]["sha256"]
        or sha(scene.clock_path) != view["source_clock_sha256"]
        or not view["complete_endpoint_view"]
    ):
        raise ValueError(
            "Post-20623 map, path, or physical clocks do not match the final source"
        )
    with np.load(payload) as z:
        state = z["endpoint"][view["rule_order"].index("native25")].copy()
    if state[20623] != 1:
        raise ValueError("Missing original native write to 20623")
    t = view["complete_endpoint_view_fused_s"]
    return (
        state,
        np.asarray(read(profile)["vertices"][-1]),
        t,
        dict(
            tag=tag,
            origin="first_complete_eight_head_fusion_at_certified_20623_endpoint",
            clock_sha256=view["source_clock_sha256"],
            original_grid_stamp_ns=view["initial_native_map_stamp_ns"],
            last_fusion_ros_ns=view["initial_native_map_stamp_ns"]
            + int(round(t * 1e9)),
            map_archive_sha256=sha(payload),
            prediction_sha256=sha(f),
            original_source_service_profile_sha256=sha(profile),
        ),
    )


def make(root):
    d = root / STUDY / "612_round10"
    out = d / "j3"
    out.mkdir(exist_ok=True, parents=True)
    inventory = {}
    for name in ("height_clutter", "baseline"):
        s = Scene(root, name)
        truth, bits, world = world_map(s)
        mask_path = d.parent / "612_round2/fixed_mount_voxels.json"
        mask = read(mask_path)
        indices = np.array([r["index"] for r in mask["voxels"]])
        if not np.array_equal(
            np.sort(np.ravel_multi_index(indices.T, replay.SHAPE)), s.mask
        ) or mask["urdf_sha256"] != sha(s.collision):
            raise ValueError("Invalid original fixed mount mask")
        source_first = s.map_info["source_windows"][0]["tag"]
        original_q = s.q0.copy()
        for t in s.map_info["source_windows"]:
            tag = t["tag"]
            source, q, elapsed, prov = native_after(s, d, tag)
            for code in ("B1", "B2", "B3"):
                selected = out / name / code
                if tag != source_first:
                    selected = selected / "replicas" / tag
                selected.mkdir(exist_ok=True, parents=True)
                state = truth.copy() if code == "B1" else source.copy()
                if code == "B2":
                    state[state == 0] = 1
                q_start = np.asarray(t["q"]) if code == "B1" else q
                native_origin = tag if code != "B1" else "measured_original_q0"
                at = 0.0 if code == "B1" else elapsed
                path = selected / "map.npz"
                np.savez_compressed(
                    path,
                    state=state,
                    q_start=q_start,
                    origin_m=replay.LO,
                    resolution_m=replay.RES,
                    shape=replay.SHAPE,
                    prior=s.prior.astype(bool),
                    mount_mask=s.mask,
                    world_collision_bits=bits,
                )
                counts = dict(
                    unknown=int(np.sum(state == 0)),
                    free=int(np.sum(state == 1)),
                    occupied=int(np.sum(state == 2)),
                )
                if code == "B1" and (
                    counts["unknown"] or not np.all(state[bits != 0] == 2)
                ):
                    raise ValueError("Invalid oracle occupancy")
                if code == "B2" and (
                    counts["unknown"] or not np.array_equal(state == 2, source == 2)
                ):
                    raise ValueError("Changed measured occupancy")
                distances = flange_gaps(
                    s.optics.robot, np.vstack([original_q, q_start])
                )[1]
                meta = dict(
                    scene=name,
                    map=code,
                    tag=tag,
                    world=world,
                    world_file=str(s.meta["world"]),
                    source=prov
                    if code != "B1"
                    else dict(
                        tag=tag,
                        origin="sdf_collision_geometries_and_measured_initial_posture",
                        grid_header_ns=t["grid_header_ns"],
                    ),
                    start_origin=native_origin,
                    elapsed_from_original_start_s=at,
                    prior_cells=int(np.count_nonzero(s.prior)),
                    fixed_mount_cells=len(s.mask),
                    mask_forced_free=0,
                    collision_urdf_sha256=sha(s.collision),
                    mount_mask_sha256=sha(mask_path),
                    states_encoding={"0": "UNKNOWN", "1": "FREE", "2": "OCCUPIED"},
                    state_counts=counts,
                    cell_20623=int(state[20623]),
                    counts_on_fixed_mask={
                        str(k): int(np.sum(state[s.mask] == k)) for k in range(3)
                    },
                    link1_shell_m=0.010,
                    flange_centres_m=FLANGE_CENTERS.tolist(),
                    link1_to_closed_flange_voxels_m=distances.tolist(),
                    map_npz_sha256=sha(path),
                    q_start=q_start.tolist(),
                    voxel_side_m=replay.RES,
                )
                save_json(selected / "metadata.json", meta)
                inventory[str(selected.relative_to(out))] = dict(
                    state_counts=counts,
                    q_start=q_start.tolist(),
                    start_s=at,
                    sha256=sha(path),
                    cell_20623=int(state[20623]),
                    link1_gaps_m=distances.tolist(),
                )
    save_json(out / "maps.json", inventory)
    return inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    for label, info in make(p.parse_args().workspace).items():
        print(label, info["state_counts"], info["start_s"])
