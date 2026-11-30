"""Independent continuous all-link clearance bound for ambiguous execution-audit receipts."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_round7_execution_floor import grid_union, joint_hull
from brake_start_trials import MODEL, kinematics
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from oracle_exploration import STUDY, read
from replay_f3_braking_decision import brake_parameters
from score_hard_floor import HARD_FLOOR_M, nearest_unknown
from slow_motion_attribution import messages
from slow_motion_solves import trajectories


def cover(geometry, link, lever, lower, upper, grid, max_boxes=4096):
    """Every cell and material point is included. A failing joint box is inconclusive."""
    los, his = lower[None], upper[None]
    used, certified = 0, np.inf
    sampled = np.inf
    while len(los):
        centres = 0.5 * (los + his)
        radii = 0.5 * (his - los) * lever
        dist, _ = nearest_unknown(
            geometry, [link], centres, grid[None, :], np.zeros(len(centres), int)
        )
        dist = dist[:, 0]
        used += len(centres)
        sampled = min(sampled, float(dist.min()))
        low = dist - radii.sum(axis=1) - 1e-10
        ok = low >= HARD_FLOOR_M
        if ok.any():
            certified = min(certified, float(low[ok].min()))
        if ok.all():
            return dict(proved=True, lower_bound_m=certified, boxes=used)
        if sampled < HARD_FLOOR_M or used + 2 * (~ok).sum() > max_boxes:
            return dict(
                proved=False,
                lower_bound_m=min(certified, float(low.min())),
                sampled_box_centre_min_m=sampled,
                boxes=used,
            )
        dim = np.argmax(radii[~ok], axis=1)
        los, his, centres = los[~ok], his[~ok], centres[~ok]
        i = np.arange(len(los))
        right, left = los.copy(), his.copy()
        right[i, dim] = left[i, dim] = centres[i, dim]
        los, his = np.vstack([los, right]), np.vstack([left, his])


def run(root, tag):
    dest = root / STUDY / "612_round10/j1/i3a"
    source = dest / "online/execution_floor" / (tag + ".json")
    native = read(source)
    side = next(dest.glob("*/" + tag + "_summary.json"))
    folder = side.parent
    window = folder / "window_inputs" / tag
    if not window.is_dir():
        window = root / ".runtime_tmp" / tag
    r = read(window / "baseline/runs" / (tag + ".json"))["result"]
    archive = next((window / "baseline/fixed/runtime").glob("*live_" + tag + ".zip"))
    physical = folder / (tag + "_physical.npz")
    if (
        r["archive_sha256"] != native["archive_sha256"]
        or sha(physical) != native["physical_sha256"]
    ):
        raise ValueError("Geometric and native evidence must use the same task window")
    geometry = RobotGeometry(window / "baseline/fixed/runtime" / MODEL)
    links, levers = kinematics(geometry)
    reported = native["unsafe_reports"]
    outputs = []
    with ZipFile(archive) as z, np.load(physical) as a:
        if reported:
            accel, rate = brake_parameters(
                z.read("logs/low_level_tracker.log").decode(errors="replace"),
                geometry.joints,
            )
            states, vel, t = a["q"], a["dq"], a["t_ns"]
            receipt_map = {}
            for _, row in messages(z, "execution_audit_identity"):
                receipt_map.setdefault(
                    int(row["audit_trajectory_stamp_ns"]), set()
                ).add(int(row["execution_stamp_ns"]))
            native_inputs = {}
            wanted = {e["audit_stamp_ns"] for e in reported}
            for _, row in messages(z, "execution_vbc_summary"):
                stamp = int(row.get("trajectory_stamp_ns") or 0)
                if stamp in wanted:
                    joint = int(row.get("native_joint_stamp_ns") or 0)
                    grid_time = int(
                        row.get("native_grid_stamp_ns") or row.get("map_stamp_ns") or 0
                    )
                    native_inputs.setdefault(stamp, set()).add((joint, grid_time))
            masters = trajectories(z, "committed_trajectory")
            bag = z.read("run/geometry_observations.bag")
            by_owner = {}
            for event in reported:
                stamp = int(event["audit_stamp_ns"])
                owner = receipt_map.get(stamp, set())
                pairs = native_inputs.get(stamp, set())
                if any(not jt or not mt for jt, mt in pairs) or not pairs:
                    outputs.append(
                        dict(
                            proved=False,
                            reason="missing_decision_state_or_map_stamp",
                            receipt=event,
                        )
                    )
                    continue
                if len(owner) == 1 and next(iter(owner)) in masters:
                    by_owner.setdefault(next(iter(owner)), []).append(event)
                else:
                    outputs.append(
                        dict(
                            proved=False,
                            reason="missing_or_ambiguous_signed_owner",
                            receipt=event,
                        )
                    )
            for owner, events in by_owner.items():
                # The live freshness contract is 100/150 ms. Include extra time on both
                # sides for publication and the entire possible reaction and stop.
                stamps = np.array([s["audit_stamp_ns"] for s in events], dtype=np.int64)
                source_states = sorted(
                    {pair for stamp in stamps for pair in native_inputs[stamp]}
                )
                joint_times = [j for j, _ in source_states]
                if not np.isin(joint_times, t).all():
                    outputs.append(
                        dict(
                            owner=owner,
                            proved=False,
                            reason="decision_joint_stamp_missing_from_measured_archive",
                        )
                    )
                    continue
                lo = min(stamps.min() - 500_000_000, *(min(p) for p in source_states))
                hi = max(stamps.max() + 1_000_000_000, *(max(p) for p in source_states))
                use = (t >= lo) & (t <= hi)
                if not use.any():
                    outputs.append(
                        dict(
                            owner=owner,
                            proved=False,
                            reason="missing_native_joint_samples",
                        )
                    )
                    continue
                grid, clock = grid_union(bag, lo, hi)
                lower, upper = joint_hull(
                    {owner: masters[owner]}, states[use], vel[use], accel, rate
                )
                per_link = {
                    link: cover(
                        geometry, link, np.array(levers[link]), lower, upper, grid
                    )
                    for link in links
                }
                outputs.append(
                    dict(
                        owner=owner,
                        audit_stamps_ns=stamps.tolist(),
                        exact_decision_joint_and_grid_stamps_ns=source_states,
                        measured_states=int(use.sum()),
                        earliest_joint_ns=int(t[use].min()),
                        latest_joint_ns=int(t[use].max()),
                        joint_lower=lower.tolist(),
                        joint_upper=upper.tolist(),
                        all_map_states=clock,
                        proved=all(b["proved"] for b in per_link.values()),
                        links=per_link,
                    )
                )
    data = dict(
        tag=tag,
        source_sha256=sha(source),
        physical_sha256=sha(physical),
        native_status=native["status"],
        hard_floor_m=HARD_FLOOR_M,
        reported=len(reported),
        owners=outputs,
        resolved_receipts=sum(
            len(row["audit_stamps_ns"]) for row in outputs if row["proved"]
        ),
        scope="Signed master, interpolation, local measured joint samples, modeled stopping hull, all moving URDF primitives and union of native UNKNOWN grids including exterior. Native alarms are retained.",
    )
    path = dest / "continuous_execution_floor" / (tag + ".json")
    save_json(path, data)
    print(tag, data["resolved_receipts"], "/", data["reported"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    run(args.workspace.resolve(), args.tag)
