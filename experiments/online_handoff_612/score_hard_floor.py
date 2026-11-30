"""Audit each measured moving solid against the latest native UNKNOWN-centre grid."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import flange_gaps, open_bag, replay
from calibrate_tracking_envelope import JOINT_TOPIC, MODEL, save_json, sha
from compute_fixed_mount_mask import RobotGeometry, distance, radius
from monitor_grid_replay import GRID, states_from_grid
from report_center_contract import penetration_depth
from score_f2_window import grid_near
from slow_motion_attribution import STUDY, archive_case, read

HARD_FLOOR_M = 0.005


POINT_GRID="/care_planner/confidence_map/points"
SHADOW_GRID="/care_planner/confidence_map/tracking_strict_shadow"


def states_from_point_grid(msg, *, confidence_field="confidence"):
    """Decode the legacy mapper's complete effective grid with its own published center coordinates."""
    fields={f.name:f for f in msg.fields}
    names=("x","y","z",confidence_field,"occupancy")
    if (msg.header.frame_id.lstrip("/")!="base_link" or msg.is_bigendian or
        any(n not in fields or fields[n].datatype!=7 or fields[n].count!=1 for n in names) or
        msg.row_step!=msg.point_step*msg.width or msg.width*msg.height!=int(np.prod(replay.SHAPE))):
        raise ValueError("Incomplete native legacy point grid or unexpected geometry")
    dtype=np.dtype(dict(names=names,formats=["<f4"]*len(names),offsets=[fields[n].offset for n in names],itemsize=msg.point_step))
    a=np.frombuffer(msg.data,dtype=dtype)
    xyz=np.column_stack([a[n] for n in names[:3]])
    indices=np.rint((xyz-replay.LO)/replay.RES).astype(np.int32)
    if not np.allclose(xyz,replay.LO+indices*replay.RES,atol=1e-6,rtol=0):
        raise ValueError("Legacy point grid is not registered to the mask centers")
    flat=np.ravel_multi_index(indices.T,replay.SHAPE)
    if not np.all(np.bincount(flat,minlength=len(a))==1):
        raise ValueError("Legacy point grid contains duplicate or absent cells")
    if not np.isfinite(a[confidence_field]).all() or not np.isfinite(a["occupancy"]).all():
        raise ValueError("Nonfinite native point-grid evidence")
    values=np.zeros(len(a),dtype=np.uint8)
    values[flat]=np.where(a["occupancy"]>.5,2,a[confidence_field]>.5).astype(np.uint8)
    return values


def physical_streams(archive, names, lo, hi, grid_topic=GRID, *, point_confidence_field="confidence"):
    if grid_topic != POINT_GRID and point_confidence_field != "confidence":
        raise ValueError("Per-source confidence requires the native point cloud")
    states, snapshots = {}, {}
    with open_bag(archive.read("run/geometry_observations.bag")) as bag:
        for topic, msg, _ in bag.read_messages(topics=[grid_topic, JOINT_TOPIC]):
            stamp = msg.header.stamp.to_nsec()
            if stamp > hi:
                continue
            if topic == JOINT_TOPIC:
                if stamp < lo:
                    continue
                ix = [msg.name.index(j) for j in names]
                value = np.stack((np.asarray(msg.position)[ix], np.asarray(msg.velocity)[ix]))
                if stamp in states and not np.array_equal(value, states[stamp]):
                    raise ValueError("Conflicting measured joint states at one physical timestamp")
                states[stamp] = value
            else:
                values = states_from_grid(msg) if grid_topic != POINT_GRID else states_from_point_grid(
                    msg, confidence_field=point_confidence_field)
                key = (stamp, int(msg.header.seq))
                if key in snapshots and not np.array_equal(values, snapshots[key]):
                    raise ValueError("Conflicting maps for one native grid identity")
                snapshots[key] = values
    times = np.array(sorted(states), dtype=np.int64)
    keys = sorted(snapshots)
    if len(times) < 2 or not keys:
        raise ValueError("Missing native maps or physical joint samples")
    maps_at = np.asarray([k[0] for k in keys], dtype=np.int64)
    ix = np.searchsorted(maps_at, times, side="right") - 1
    if ix.min() < 0:
        raise ValueError("First physical sample has no preceding native map")
    # Many successive maps have identical state bytes. Deduplicate without
    # changing their source stamps or grid/pose association.
    indexes, unique, previous = [], [], None
    for key in keys:
        a = snapshots[key]
        if previous is None or not np.array_equal(a, previous):
            unique.append(a)
            previous = a
        indexes.append(len(unique) - 1)
    measurements = np.stack([states[t] for t in times])
    if not np.all(np.isfinite(measurements)):
        raise ValueError("Nonfinite measured pose or velocity")
    return (times, measurements[:, 0], measurements[:, 1], np.stack(unique),
            np.asarray(indexes)[ix], maps_at[ix], np.asarray([k[1] for k in keys])[ix])


def nearest_unknown(geometry, links, q, grids, grid_ix):
    """Exact signed distance per link; the pruning bound includes the whole solid."""
    poses = geometry.poses(links, q)
    vals = np.full((len(q), len(links)), np.inf)
    cells = np.zeros((len(q), len(links), 3), dtype=np.int32)
    for li, link in enumerate(links):
        pending = np.arange(len(q))
        for reach in (0.035, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56):
            for a in range(0, len(pending), 96):
                sl = pending[a:a + 96]
                for solid in geometry.geometry_by_link[link]:
                    mat = poses[link][sl] @ solid["origin"]
                    xyz, cid, inside = grid_near(mat[:, :3, 3], radius(solid) + reach + 1e-10)
                    if not len(xyz):
                        continue
                    unknown = (~inside)[None, :] | (grids[grid_ix[sl, None], cid[None, :]] == 0)
                    keep = np.any(unknown, axis=0)
                    if not np.any(keep):
                        continue
                    xyz = xyz[keep]
                    local = np.einsum("nci,nij->ncj", xyz[None] - mat[:, None, :3, 3],
                                      mat[:, :3, :3])
                    ds = np.where(unknown[:, keep], distance(solid, local), np.inf)
                    idx = ds.argmin(axis=1)
                    best = ds[np.arange(len(sl)), idx]
                    better = best < vals[sl, li]
                    vals[sl[better], li] = best[better]
                    cells[sl[better], li] = np.rint((xyz[idx[better]] - replay.LO) / replay.RES).astype(int)
            pending = pending[vals[pending, li] > reach]
            if not len(pending):
                break
        if len(pending):
            raise ValueError("Unbounded nearest-centre query on " + link)
    return vals, cells


def episodes(mask):
    return int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]]))


def reserve_entries(distances, velocities, links, model):
    from unified_margin import UnsupportedSpeed
    delta = np.full(distances.shape, np.nan)
    link_rows = {}
    for j, link in enumerate(links):
        for i, v in enumerate(velocities):
            try:
                row = model.at(link, v)
            except UnsupportedSpeed:
                continue
            delta[i, j] = row.r_m - distances[i, j]
        admitted = (distances[:, j] >= HARD_FLOOR_M) & (np.nan_to_num(delta[:, j]) > 0)
        link_rows[link] = dict(frames=int(admitted.sum()),episodes=episodes(admitted),
                               max_depth_m=float(delta[admitted, j].max()) if admitted.any() else 0.,
                               unsupported=int(np.isnan(delta[:, j]).sum()))
    positive = np.nan_to_num(delta) > 0.
    any_entry = np.any(positive, axis=1) & (distances.min(axis=1) >= HARD_FLOOR_M)
    known = ~np.all(np.isnan(delta), axis=1)
    countable = np.where(positive & any_entry[:, None], delta, 0.)
    return dict(table_sha256=model.sha256, measured_frames=int(any_entry.sum()),
                measured_episodes=episodes(any_entry), maximum_reserved_penetration_m=float(countable.max()),
                frames_with_any_unsupported_speed=int(np.isnan(delta).any(axis=1).sum()),
                frames_without_any_supported_link=int((~known).sum()),by_link=link_rows)


def score(root, tag, out, envelope=None, *, grid_topic=GRID, mask_path=None, interval_ns=None):
    case, archive, _ = archive_case(root, tag)
    receipt = read(case / "baseline/runs" / (tag + ".json"))
    window = receipt["result"]["benchmark_window"]
    if not window["valid"] or sha(archive) != receipt["result"]["archive_sha256"]:
        raise ValueError("Archive mismatch or incomplete task window")
    g = RobotGeometry(case / "baseline/fixed/runtime" / MODEL)
    mask_path = mask_path or root / STUDY / "612_round2/fixed_mount_voxels.json"
    mask = read(mask_path)
    if (mask["urdf_sha256"] != g.sha or mask["resolution_m"] != replay.RES
            or len(mask["voxels"]) != 22 or not np.allclose(mask["origin_first_voxel_center_m"], replay.LO)):
        raise ValueError("Frozen mount mask identity differs from measured geometry")
    links = sorted(set(g.geometry_by_link) - g.fixed_links)
    lo, hi = interval_ns if interval_ns is not None else (window["start_ros_ns"], window["end_ros_ns"])
    if lo >= hi:
        raise ValueError("Invalid measured hard-floor time interval")
    with ZipFile(archive) as z:
        t, q, dq, grids, ix, stamps, seqs = physical_streams(
            z, g.joints, lo, hi, grid_topic)
    d, cells = nearest_unknown(g, links, q, grids, ix)
    worst_i, li = np.unravel_index(int(d.argmin()), d.shape)
    dmin = float(d[worst_i, li])
    floor_violations = d.min(axis=1) < HARD_FLOOR_M
    _, box_distances = flange_gaps(g, q)
    out.mkdir(parents=True, exist_ok=True)
    evidence_path = out / (tag + "_physical.npz")
    np.savez_compressed(evidence_path, t_ns=t, q=q, dq=dq, links=links, distances_m=d,
                        nearest_cells=cells, map_stamp_ns=stamps, map_seq=seqs)
    summary = dict(
        tag=tag, archive_sha256=receipt["result"]["archive_sha256"], urdf_sha256=g.sha,
        mask_sha256=sha(mask_path), physical_frames=len(t), moving_links=links,
        hard_floor_m=HARD_FLOOR_M, d_min_m=dmin, max_cell_penetration_m=penetration_depth(
            replay.RES, max(0.0, dmin)), below_h_frames=int(floor_violations.sum()),
        below_h_episodes=episodes(floor_violations), flange_clearance_m=box_distances.tolist(),
        worst=dict(measured_stamp_ns=int(t[worst_i]), link=links[li], cell=cells[worst_i, li].tolist(),
                   map_stamp_ns=int(stamps[worst_i]), map_seq=int(seqs[worst_i])),
        interval_ros_ns=[int(lo), int(hi)], measured_first_ros_ns=int(t[0]), measured_last_ros_ns=int(t[-1]),
        gap_from_start_ms=(int(t[0]) - lo) / 1e6, gap_to_end_ms=(hi - int(t[-1])) / 1e6,
        maximum_joint_sample_gap_ms=float(np.diff(t).max() / 1e6),
        maximum_grid_age_ms=float((t - stamps).max() / 1e6),
        frames_with_grid_older_than_100ms=int(((t - stamps) > 100000000).sum()),
        grid_state_count=len(grids), measured_evidence_sha256=sha(evidence_path),
        physical_grid_topic=grid_topic,
        source="All native joint-state header times in the scored window, joined to the most recent published "
               "native full grid at or before each stamp. Every moving URDF collision solid and the exterior "
               "of the grid are included. Values describe measured samples; the gap between them is reported.")
    if envelope is not None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src/egocentric_arm_planner/scripts"))
        from unified_margin import UnifiedMargin
        model = UnifiedMargin.load(envelope,case/"baseline/fixed/runtime"/MODEL,g.joints)
        summary["measured_reserve_entry"] = reserve_entries(d, dq, links, model)
    save_json(out / (tag + "_summary.json"), summary)
    if receipt.get("actual_environment", {}).get("CARE_CALIBRATION_CONTROLLER") == "true":
        save_json(case / "receipts/round7_measured_summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--envelope", type=Path)
    p.add_argument("--legacy-full-point-grid",action="store_true")
    p.add_argument("--mask",type=Path)
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    for name in args.tags:
        row = score(args.workspace, name, args.output, args.envelope,grid_topic=POINT_GRID if args.legacy_full_point_grid else GRID,mask_path=args.mask)
        print(name, row["physical_frames"], row["d_min_m"], row["below_h_episodes"], flush=True)
