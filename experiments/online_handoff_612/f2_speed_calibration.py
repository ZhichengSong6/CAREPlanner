"""Freeze a window-disjoint tracking margin and evaluate it on sequestered trials."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from audit_volumetric_unknown import URDF
from calibrate_tracking_envelope import (
    JOINT_TOPIC,
    aligned_frames,
    reference_stream,
    save_json,
    sha,
)
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, read
from unknown_distance_tracking import endpoint_transform

EDGES = (0.000001, 0.02, 0.05, 0.10, 0.20)
BINS = (
    "stationary",
    "over_static_to_0p02",
    "over_0p02_to_0p05",
    "over_0p05_to_0p10",
    "over_0p10_to_0p20",
    "over_0p20",
)
SALT = "CAREPlanner round 6 F2 window split version 1"
FACT = 1.2
ADDED = 0.001


def partition(inventory):
    groups = defaultdict(list)
    for row in inventory:
        groups[row["cohort"], row["scene"]].append(row["tag"])
    result = {}
    for label, ids in sorted(groups.items()):
        ids = sorted(
            ids, key=lambda t: hashlib.sha256((SALT + "/" + t).encode()).digest()
        )
        n = len(ids)
        if n < 3:
            raise ValueError(
                "Need distinct train, calibration and validation windows in each stratum"
            )
        each = max(1, round(n * 0.2))
        roles = ["train"] * (n - 2 * each) + ["calibration"] * each + ["holdout"] * each
        for tag, role in zip(ids, roles):
            result[tag] = dict(role=role, cohort=label[0], scene=label[1])
    return result


def freeze_split(root, out):
    inv = root / STUDY / "612_round5/e2/source_manifest.json"
    # Allow only identities into partitioning. No speed, tracking error or previous outcome is used.
    rows = read(inv)["windows"]
    where = out / "window_split.json"
    sample = {r["tag"]: r for r in rows}
    identity = partition([{k: r[k] for k in ("cohort", "scene", "tag")} for r in rows])
    split = dict(
        schema="care_speed_calibration_window_split_v1",
        seed=SALT,
        order="SHA256(salt/tag), grouped by stage and physical scene",
        rules="last round(0.2*n) windows for holdout, previous equal number for calibration, remainder for training; at least one per split",
        inventory_sha256=sha(inv),
        strata="cohort / physical scene",
        counts=dict(Counter(r["role"] for r in identity.values())),
        windows=identity,
    )
    if where.exists() and read(where) != split:
        raise ValueError("Existing preregistered split disagrees")
    if not where.exists():
        save_json(where, split)
    return identity, sample


def ee_speed(geometry, q, qd, endpoint=None):
    """Analytic Jacobian of the URDF EE_link origin, expressed in base_link."""
    q = np.asarray(q, float)
    qd = np.asarray(qd, float)
    if (
        q.shape != qd.shape
        or q.ndim != 2
        or q.shape[1] != len(geometry.joints)
        or not np.isfinite(q).all()
        or not np.isfinite(qd).all()
    ):
        raise ValueError("Nonfinite or unordered kinematic input")
    wrist, extrinsic, _ = endpoint or endpoint_transform(geometry)
    actuators = {
        j.name: j for j in geometry.parents.values() if j.name in geometry.joints
    }
    joints = [actuators[name] for name in geometry.joints]
    pose = geometry.poses([j.child for j in joints], q)
    tip = (pose[wrist] @ extrinsic)[:, :3, 3]
    velocity = np.zeros_like(tip)
    for k, j in enumerate(joints):
        frame = pose[j.child]
        axis = np.array(j.axis, dtype=float)
        axis /= np.linalg.norm(axis)
        direction = frame[:, :3, :3] @ axis
        if j.type in ("revolute", "continuous"):
            column = np.cross(direction, tip - frame[:, :3, 3])
        elif j.type == "prismatic":
            column = direction
        else:
            raise ValueError("Unexpected non-actuated chain member")
        velocity += column * qd[:, k, None]
    return np.linalg.norm(velocity, axis=1)


def group_speed(v):
    x = np.asarray(v, float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Speed requires a finite nonnegative norm")
    return np.searchsorted(EDGES, x, side="left").astype(np.int8)


def reference_files(root, tag):
    base = root / STUDY / "612_round5"
    choices = [base / "e1"] + [base / k / "held_out" for k in ("e1", "e1r", "e4")]
    found = [
        r
        for r in choices
        if (r / "frames" / (tag + ".npz")).is_file()
        and (r / "windows" / (tag + ".json")).is_file()
    ]
    if len(found) != 1:
        raise ValueError(
            "Expected exactly one material-point reference per window: " + tag
        )
    path = found[0]
    return path / "frames" / (tag + ".npz"), read(path / "windows" / (tag + ".json"))


def velocity_states(z, order):
    from hashlib import sha256

    by = {}
    buf = z.read("run/geometry_observations.bag")
    with open_bag(buf) as bag:
        for _, m, receipt in bag.read_messages(topics=[JOINT_TOPIC]):
            ids = [m.name.index(j) for j in order]
            stamp = m.header.stamp.to_nsec()
            value = tuple(m.position[i] for i in ids) + tuple(
                m.velocity[i] for i in ids
            )
            if stamp in by and by[stamp][1] != value:
                raise ValueError("Conflicting measured state")
            if stamp not in by:
                by[stamp] = (max(stamp, receipt.to_nsec()), value)
    seq = sorted(by)
    return (
        np.array(seq, np.int64),
        np.array([by[t][0] for t in seq], np.int64),
        np.array([by[t][1] for t in seq]),
        sha256(buf).hexdigest(),
    )


def frames(root, out, tag, source):
    dst = out / "frames" / (tag + ".npz")
    audit = out / "receipts" / (tag + ".json")
    if dst.exists() and audit.exists() and sha(dst) == read(audit)["frames_sha256"]:
        return tag
    old, receipt = reference_files(root, tag)
    if sha(old) != receipt["frames_sha256"]:
        raise ValueError("Changed prior whole-solid sample")
    model = root / STUDY / "612_round3/replay_runtime" / URDF
    g = RobotGeometry(model)
    endpoint = endpoint_transform(g)
    archive = root / source["archive"]
    if not (
        g.sha == receipt["urdf_sha256"] == source["urdf_sha256"]
        and sha(archive) == receipt["archive_sha256"] == source["archive_sha256"]
    ):
        raise ValueError("Source identity mismatch")
    with ZipFile(archive) as z:
        measured, received, state, payload = velocity_states(z, g.joints)
        refs = reference_stream(z, g.joints)
    if payload != receipt["recorded_bag_sha256"] or payload != source["bag_sha256"]:
        raise ValueError("Bag identity mismatch")
    # The additional qdot tuple only breaks ties after q, preserving the previous same-stamp order.
    encoded = [(t, q + v, v) for t, q, v in refs]
    t, ref_qv, _, old_speed, align = aligned_frames(
        encoded, measured, state, source["start_ros_ns"], source["end_ros_ns"]
    )
    with np.load(old) as f:
        if not np.array_equal(t, f["t_ns"]) or not np.array_equal(
            old_speed, f["speed"]
        ):
            raise ValueError(
                "Material-point error differs in sample clock or command identity"
            )
        bounds = np.array(f["upper"])
        witness = np.array(f["lower"])
    # For tracker-stop prediction the current state is the last delivered measured q/qdot.
    # The error itself still uses the original time-aligned material-point geometric bounds.
    by_receipt = np.argsort(received, kind="stable")
    latest = np.maximum.accumulate(by_receipt)
    pos = np.searchsorted(received[by_receipt], t, side="right") - 1
    if (pos < 0).any():
        raise ValueError("Measured stream did not reach the controller at task start")
    idx = latest[pos]
    if (measured[idx] > t).any():
        raise ValueError("Future real velocity entered calibration")
    actual = state[idx]
    reference = ee_speed(g, ref_qv[:, :7], ref_qv[:, 7:], endpoint)
    stop = ee_speed(g, actual[:, :7], actual[:, 7:], endpoint)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        t_ns=t,
        reference_mps=reference,
        measured_mps=stop,
        reference_max_joint_rad_s=old_speed,
        measured_max_joint_rad_s=np.abs(actual[:, 7:]).max(axis=1),
        lower_m=witness,
        upper_m=bounds,
    )
    save_json(
        audit,
        dict(
            tag=tag,
            links=receipt["links"],
            archive_sha256=source["archive_sha256"],
            bag_sha256=payload,
            urdf_sha256=g.sha,
            endpoint_urdf_sha256=endpoint[2],
            source_error_frames_sha256=receipt["frames_sha256"],
            frames_sha256=sha(dst),
            frames=len(t),
            max_stop_state_age_ns=int((t - measured[idx]).max()),
            alignment=align,
        ),
    )
    return tag


def job(args):
    return frames(*args)


def select(root, out, roles, workers):
    ids, sources = freeze_split(root, out)
    tags = sorted(t for t, r in ids.items() if r["role"] in roles)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for t in pool.map(job, [(root, out, t, sources[t]) for t in tags]):
            print(t, flush=True)
    return tags


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", choices=["split", "prepare"], required=True)
    p.add_argument("--workers", default=4, type=int)
    a = p.parse_args()
    root = a.workspace.resolve()
    out = root / STUDY / "612_round6/f2"
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "split":
        freeze_split(root, out)
    if a.stage == "prepare":
        select(root, out, ("train", "calibration"), a.workers)
