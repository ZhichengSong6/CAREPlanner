"""Export all measured and signed/reference collision surfaces at each native control receipt."""

import numpy as np

from brake_start_trials import MODEL, read
from calibrate_tracking_envelope import primitive_samples, sha, save_json
from compute_fixed_mount_mask import RobotGeometry


def export(worktree, out, cohort, trial, link=None, stamp=None, cylinder_vertices=32):
    if cylinder_vertices < 8:
        raise ValueError("A cylinder requires at least eight rim samples")
    co = out / cohort
    evidence = co / "cycles" / ("%04d.npz" % trial)
    trial_file = co / "measured" / ("%04d.json" % trial)
    receipt = read(trial_file)
    if sha(evidence) != receipt["cycle_evidence_sha256"]:
        raise ValueError("Changed cycle evidence")
    g = RobotGeometry(worktree / MODEL)
    if g.sha != read(co / "design.json")["urdf_sha256"]:
        raise ValueError("Collision model identity differs")
    with np.load(evidence) as f:
        timestamps = f["t_ns"]
        names = f["links"].tolist()
        selected = (
            np.ones(len(timestamps), dtype=bool)
            if stamp is None
            else timestamps == stamp
        )
        if not selected.any():
            raise ValueError("No actual control receipt at requested ROS ns")
        t = timestamps[selected]
        measured = f["physical_fk"][selected]
        reference = f["reference_fk"][selected]
    if link and link not in names:
        raise ValueError("Requested link is not a moving collision link")
    points = []
    actual = []
    target = []
    actual_poses = []
    reference_poses = []
    primitives = []
    offset = 0
    for j, name in enumerate(names):
        if link and name != link:
            continue
        for p in g.geometry_by_link[name]:
            material, sag = primitive_samples(p, cylinder_vertices)
            a = measured[:, j]
            b = reference[:, j]
            actual.append(
                material @ np.swapaxes(a[:, :3, :3], 1, 2) + a[:, None, :3, 3]
            )
            target.append(
                material @ np.swapaxes(b[:, :3, :3], 1, 2) + b[:, None, :3, 3]
            )
            points.append(material)
            actual_poses.append(a @ p["origin"])
            reference_poses.append(b @ p["origin"])
            shape = p["geometry"]
            dims = (
                {"size_m": list(shape.size)}
                if p["type"] == "box"
                else {"radius_m": shape.radius, "length_m": shape.length}
            )
            primitives.append(
                dict(
                    link=name,
                    collision=p["name"],
                    type=p["type"],
                    dimensions=dims,
                    primitive_from_frame="centered URDF primitive local coordinates",
                    primitive_to_link=p["origin"].tolist(),
                    material_point_start=offset,
                    material_points=len(material),
                    rim_sagitta_m=float(sag),
                )
            )
            offset += len(material)
    label = (
        "%04d" % trial
        + ("_" + link if link else "")
        + ("_" + str(stamp) if stamp is not None else "")
    )
    folder = co / "surfaces"
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / (label + ".npz")
    np.savez_compressed(
        filename,
        control_ros_ns=t,
        link_local_material_points=np.vstack(points),
        measured_surface_xyz_m=np.concatenate(actual, axis=1),
        reference_surface_xyz_m=np.concatenate(target, axis=1),
        measured_primitive_to_world=np.stack(actual_poses, axis=1),
        reference_primitive_to_world=np.stack(reference_poses, axis=1),
    )
    meta = dict(
        schema="care_brake_start_surfaces_v1",
        cohort=cohort,
        trial=trial,
        link=link,
        controls=len(t),
        world_frame="base_link",
        units="m",
        coordinates="XYZ, rigid homogeneous transforms retain source URDF convention",
        method="For any continuous surface point x in URDF primitive coordinates, use measured_primitive_to_world or reference_primitive_to_world @ [x,1]. Box point set has eight vertices; cylinder samples both end rims. All analytic primitive dimensions are included.",
        cylinder_vertices=cylinder_vertices,
        material_points=offset,
        primitives=primitives,
        trial_evidence_sha256=sha(trial_file),
        cycle_evidence_sha256=sha(evidence),
        collision_urdf_sha256=g.sha,
        archive=filename.name,
        archive_sha256=sha(filename),
    )
    save_json(folder / (label + ".json"), meta)
    return meta
