"""Check measured link1 geometry against all four complete flange cells for one formal window."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_mount_envelope import FLANGE_CENTERS, RobotGeometry, flange_gaps, open_bag
from compute_fixed_mount_mask import RESOLUTION


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(urdf, mask_file, joints, window, bag_sha):
    data = json.loads(mask_file.read_text())
    origin = np.array(data["origin_first_voxel_center_m"])
    ids = data["case014_four_indices"]
    if (
        data["resolution_m"] != RESOLUTION
        or len(data["voxels"]) != 22
        or data["urdf_sha256"] != digest(urdf)
        or not np.allclose(origin + RESOLUTION * np.array(ids), FLANGE_CENTERS)
    ):
        raise ValueError("Installation geometry has changed; regenerate the fixed mask")
    stamp = np.asarray([row[0] for row in joints], dtype=np.int64)
    if (
        len(stamp) < 2
        or np.any(np.diff(stamp) < 0)
        or not window[0] <= stamp[0] <= stamp[-1] <= window[1]
    ):
        raise ValueError("No ordered, measured window")
    robot = RobotGeometry(urdf)
    closest = np.full(4, np.inf)
    for i in range(0, len(joints), 512):
        q = np.asarray([r[1] for r in joints[i : i + 512]], dtype=float)
        if q.shape[1] != 7 or not np.isfinite(q).all():
            raise ValueError("Missing measured joint")
        closest = np.minimum(closest, flange_gaps(robot, q)[1])
    return dict(
        mask_sha256=digest(mask_file),
        urdf_sha256=digest(urdf),
        mask_cells=22,
        source_bag_sha256=bag_sha,
        window_sim_ns=window,
        measured_frames=len(joints),
        first_header_ns=int(stamp[0]),
        last_header_ns=int(stamp[-1]),
        max_joint_gap_ms=float(np.diff(stamp).max() / 1.0e6),
        link="link1",
        shell_mm=10,
        cell_indices=ids,
        per_cell_clearance_mm=(closest * 1000).tolist(),
        minimum_clearance_mm=float(closest.min() * 1000),
        pass_s6=bool(closest.min() > 0),
    )


def audit(tag, root, receipt, mask, expected_archive_sha256=None):
    tree = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    (archive,) = tree.glob("*live_" + tag + ".zip")
    archive_sha = digest(archive)
    if expected_archive_sha256 is not None and expected_archive_sha256 != archive_sha:
        raise ValueError("The retained archive does not belong to this enrollment")
    with ZipFile(archive) as z:
        body = z.read("run/geometry_observations.bag")
    clock = json.loads(receipt.read_bytes())
    span = (
        clock["arm_clock_ns"],
        clock.get("cutoff_ros_ns", clock["completion_clock_ns"]),
    )
    urdf = tree / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    model = RobotGeometry(urdf)
    qs = []
    with open_bag(body) as bag:
        for _, m, _ in bag.read_messages(topics=["/care_arm/joint_states"]):
            stamp = m.header.stamp.to_nsec()
            if span[0] <= stamp <= span[1]:
                qs.append((stamp, [m.position[m.name.index(j)] for j in model.joints]))
    return dict(
        tag=tag,
        clock_receipt_sha256=digest(receipt),
        archive=str(archive),
        archive_sha256=archive_sha,
        **check(urdf, mask, qs, span, hashlib.sha256(body).hexdigest()),
    )


def audit_enrolled(root, stage):
    """Score each retained B or C5 window once, including the remanifested phase-E geometry."""
    import csv

    out = []
    for receipts in sorted((stage / "attempts").glob("*.json")):
        entries = [r for r in json.loads(receipts.read_bytes()) if r.get("valid")]
        if len(entries) > 1:
            raise ValueError("Multiple valid attempts in " + receipts.name)
        for entry in entries:
            tag = entry["tag"]
            mode = entry["registered"]["pipeline"]
            mask = (
                stage.parent / "b/phase_e_fixed_mount_voxels.json"
                if mode == "phase_e"
                else stage.parent.parent / "612_round2/fixed_mount_voxels.json"
            )
            clock = stage / "timing" / tag / "task_clock.json"
            dest = stage / "metrics" / tag / "flange.json"
            result = json.loads(dest.read_bytes()) if dest.is_file() else {}
            if (
                result.get("clock_receipt_sha256") != digest(clock)
                or result.get("mask_sha256") != digest(mask)
                or result.get("archive_sha256") != entry["archive_sha256"]
            ):
                result = audit(tag, root, clock, mask, entry["archive_sha256"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(result, indent=2) + "\n")
            out.append(
                [
                    tag,
                    mode,
                    result["measured_frames"],
                    result["minimum_clearance_mm"],
                    result["pass_s6"],
                    *result["per_cell_clearance_mm"],
                    result["archive_sha256"],
                ]
            )
    if out:
        with (stage / "flange_clearance.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "tag",
                    "pipeline",
                    "measured_frames",
                    "minimum_mm",
                    "pass",
                    "flange_x_neg_mm",
                    "flange_y_neg_mm",
                    "flange_y_pos_mm",
                    "flange_x_pos_mm",
                    "archive_sha256",
                ]
            )
            writer.writerows(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("root", type=Path)
    p.add_argument("clock", type=Path)
    p.add_argument("mask", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(audit(a.tag, a.root, a.clock, a.mask), indent=2) + "\n")
