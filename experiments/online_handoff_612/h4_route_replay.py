"""Replay measured per-head source timing and the full world depth stream along one certified H4 route."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from audit_mount_envelope import FLANGE_CENTERS, flange_gaps
from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract, Motion
from h4_rays import trace
from h4_scene import Scene, TARGET, replay
from oracle_exploration import read


def before_target_cells(w):
    """Positive-length grid intersections before the entrance to the target cube."""
    a = np.asarray(w["origin_m"])
    b = np.asarray(w["endpoint_m"])
    v = b - a
    v /= np.linalg.norm(v)
    corner = replay.COORDS[TARGET]
    moving = abs(v) > 1.0e-12
    ratios = np.stack(
        [((corner + sign * 0.025) - a)[moving] / v[moving] for sign in (-1, 1)]
    )
    d = max(0.0, float(np.max(np.min(ratios, axis=0))))
    # Enumerate the few centre boxes individually so even a sub-50mm prefix
    # is checked independently of the native valid packet minimum.
    aa = (a - replay.LO) / replay.RES
    bb = (a + v * d - replay.LO) / replay.RES
    lo = np.maximum(0, np.floor(np.minimum(aa, bb) + 0.5).astype(int))
    hi = np.minimum(
        np.asarray(replay.SHAPE) - 1, np.floor(np.maximum(aa, bb) + 0.5).astype(int)
    )
    if np.any(hi < lo) or d <= 0:
        return np.empty(0, np.int32)
    xx = np.stack(
        np.meshgrid(*(np.arange(i, j + 1) for i, j in zip(lo, hi)), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    centers = replay.LO + xx * replay.RES
    near = np.zeros(len(xx))
    far = np.full(len(xx), d)
    valid = np.ones(len(xx), bool)
    for j in range(3):
        if moving[j]:
            vals = np.stack(
                [((centers[:, j] + sign * 0.025) - a[j]) / v[j] for sign in (-1, 1)]
            )
            near = np.maximum(near, np.min(vals, axis=0))
            far = np.minimum(far, np.max(vals, axis=0))
        else:
            valid &= abs(a[j] - centers[:, j]) <= 0.025
    flat = np.ravel_multi_index(xx[valid & (far > near + 1.0e-10)].T, replay.SHAPE)
    return flat[flat != TARGET]


def initial_last_seen(scene):
    # All originals have nonnegative ROS time. Using zero absolute stamp for
    # un-timestamped native free cells is conservative and requires no backdating.
    anchor = scene.tick.get(
        "map_origin_ros_ns", scene.map_info["source_windows"][0]["grid_header_ns"]
    )
    seen = np.full(replay.N, -float(anchor) * 1e-9)
    seen[(scene.prior > 0) | (scene.grid == 2)] = np.inf
    return seen


def measure(
    scene,
    contract,
    mode,
    state,
    a,
    b,
    peak,
    start,
    min_hold=0.0,
    detail=False,
    last_seen=None,
    needed=None,
):
    motion = Motion(a, b, peak)
    end = start + motion.duration
    final = scene.clock.settle_until(end, max(contract.settle, min_hold))
    if detail:
        packets = []
    rays = []
    after = state.copy()
    counts = [0] * 8
    total_pos = [0] * 8
    uncertain = set()
    deliveries = []
    for t, heads in sorted(scene.clock.events(start, final).items()):
        for h in heads:
            ns = int(round((t % scene.clock.duration) * 1e9))
            identity = scene.clock_identity.get((int(h), ns))
            if scene.clock_identity and identity is None:
                raise ValueError("Replay source timestamp has no native frame identity")
            fused = (
                t + (identity["fused_stamp_ns"] - identity["physical_stamp_ns"]) * 1e-9
                if identity
                else t
            )
            deliveries.append((fused, t, h, identity))
    epochs = np.unique([d[1] for d in deliveries])
    qs = motion.sample(epochs - start)[0]
    frames = (
        scene.optics.frames(qs)
        if len(qs) and hasattr(scene, "image_at_frames")
        else None
    )
    for fused, t, h, identity in sorted(deliveries, key=lambda x: x[:3]):
        if (
            last_seen is not None
            and fused + scene.tick.get("map_origin_ros_ns", 0) * 1e-9
            >= scene.max_free_age
        ):
            old = (after == 1) & (last_seen <= fused - scene.max_free_age)
            if needed is not None:
                uncertain.update(needed[old[needed]].tolist())
            after[old] = 0
        index = int(np.searchsorted(epochs, t))
        q = qs[index]
        if frames is not None:
            packet, w = scene.image_at_frames(
                frames[0][index], frames[1][index], mode, [h]
            )
        else:
            packet, w = scene.full_image(q, mode, [h])
        counts[h] += 1
        if detail:
            free = np.flatnonzero((after == 0) & (packet == 1))
            occupied = np.flatnonzero((after != 2) & (packet == 2))
            packets.append(
                dict(
                    predicted_rel_s=t,
                    earliest_fused_rel_s=fused,
                    phase="exposure_in_motion" if t < end else "held_after_motion",
                    head=int(h),
                    newly_free=free.tolist(),
                    new_occupied=occupied.tolist(),
                    source_cycle=int(t // scene.clock.duration),
                    source_epoch_s=t % scene.clock.duration,
                    archived_clock_frame=identity,
                )
            )
        for ray in w:
            if ray["mapped"] != 1 or ray["physical_hit"] != 1:
                continue
            if after[TARGET] == 2 or packet[TARGET] == 2:
                continue
            prior_cells = before_target_cells(ray)
            blocked = prior_cells[after[prior_cells] == 2]
            if len(blocked):
                continue
            total_pos[h] += 1
            if (not rays or detail) and (
                not rays or t > rays[-1]["t_s"] + 1e-9 or h != rays[-1]["head"]
            ):
                rays.append(
                    dict(
                        ray,
                        t_s=t,
                        earliest_fused_s=fused,
                        source_epoch_s=t % scene.clock.duration,
                        q=q.tolist(),
                        archived_clock_frame=identity,
                        clear_pre_target_known_occupied=True,
                        near_clipped_origin_to_target_free_sample_m=ray[
                            "free_sample_m"
                        ],
                    )
                )
        np.maximum(after, packet, out=after)
        if last_seen is not None:
            last_seen[(packet == 1) & (after == 1) & (scene.prior == 0)] = fused
            last_seen[packet == 2] = np.inf
    available = max([final] + [d[0] for d in deliveries])
    if (
        last_seen is not None
        and available + scene.tick.get("map_origin_ros_ns", 0) * 1e-9
        >= scene.max_free_age
    ):
        old = (after == 1) & (last_seen <= available - scene.max_free_age)
        if needed is not None:
            uncertain.update(needed[old[needed]].tolist())
        after[old] = 0
    summary = dict(
        start_s=start,
        motion_end_s=end,
        source_expiry_unconfirmed_required_centres=sorted(uncertain),
        all_heads_observed_at_end_s=final,
        all_exposures_fused_s=available,
        calibration_sha256=contract.table.sha256,
        controller_joint_speed_rad_s=peak,
        max_joint_acceleration_rad_s2=motion.accel,
        peak_dq_rad_s=(motion.peak * motion.unit).tolist(),
        q_start=np.asarray(a).tolist(),
        q_end=np.asarray(b).tolist(),
        source_head_packets=counts,
        external_clear_free_writers_by_head=total_pos,
        first_target_external_free_write=rays[0]
        if rays and after[TARGET] == 1
        else None,
        known_before=int(np.count_nonzero(state)),
        known_after=int(np.count_nonzero(after)),
        prior_target_state=int(state[TARGET]),
        post_target_state=int(after[TARGET]),
    )
    if detail:
        summary["target_exposure_witnesses"] = rays
        summary["predicted_exposure_packets"] = packets
        scan = motion.sample(
            np.linspace(
                0, motion.duration, max(2, int(np.ceil(motion.duration / 0.02)) + 1)
            )
        )[0]
        _, gaps = flange_gaps(scene.optics.robot, scan)
        summary["S6_flange_box_gap_m"] = gaps.tolist()
    return after, summary


def write_gz(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf8") as stream:
        json.dump(obj, stream, allow_nan=False, separators=(",", ":"))


def verify(scene, contract, mode, moves, out):
    t = 0.0
    q = scene.q0.copy()
    state = scene.grid.copy()
    steps = []
    packets = []
    last_seen = initial_last_seen(scene)
    for item in moves:
        b = np.asarray(item["q"])
        v = item["speed"]
        cert = contract.edge(q, b, v)
        initial = cert.describe(state)
        if not cert.allowed(state):
            raise ValueError("Blocked route start: " + str(initial))
        next_state, step = measure(
            scene,
            contract,
            mode,
            state,
            q,
            b,
            v,
            t,
            item.get("minimum_hold", 0.0),
            True,
            last_seen,
            cert.u,
        )
        final = cert.describe(next_state)
        if (
            not cert.allowed(next_state)
            or step["source_expiry_unconfirmed_required_centres"]
        ):
            raise ValueError(
                "A route exposure introduced an occupied centre in its swept envelope: "
                + str(final)
            )
        packets.append(step.pop("predicted_exposure_packets"))
        steps.append(dict(step, before=initial, after=final))
        state = next_state
        t = step["all_exposures_fused_s"]
        q = b
    path = out.with_suffix(".packets.json.gz")
    write_gz(path, packets)
    np.savez_compressed(out.with_suffix(".map.npz"), initial=scene.grid, final=state)
    overview = dict(
        scene=scene.scene,
        envelope=contract.name,
        table_sha256=contract.table.sha256,
        mode=mode,
        source_map=scene.map_info,
        source_clock_sha256=sha(scene.clock_path),
        clock_tag=scene.tick.get("tag"),
        exact_cameras=scene.optics.optics,
        steps=steps,
        number_of_observation_actions=len(steps),
        final_s=t,
        first_external_target_free_s=next(
            (
                r["first_target_external_free_write"]["t_s"]
                for r in steps
                if r["first_target_external_free_write"]
            ),
            None,
        ),
        first_external_target_fused_s=next(
            (
                r["first_target_external_free_write"]["earliest_fused_s"]
                for r in steps
                if r["first_target_external_free_write"]
            ),
            None,
        ),
        predicted_packet_file=path.name,
        predicted_packet_sha256=sha(path),
        map_arrays_sha256=sha(out.with_suffix(".map.npz")),
        local_fixed_support_cells_added=0,
        original_joint_names=scene.optics.robot.joints,
        absolute_time_origin="Preserved case014 native grid snapshot. Relative per-head timing repeats the independently recorded accepted source-clock phase.",
        meaning="Offline physically rendered world returns and continuous path certificate under this speed profile. Measurements enter after original packet fusion; local projection and native callback execution beyond the captured fusion stamp are not timed as a prospective native acknowledgement. These predicted packets are not online observations or native trajectory signatures.",
    )
    save_json(out, overview)
    return overview


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--scene", required=True)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--mode", default="native25")
    p.add_argument("--moves", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    print(
        verify(s, Contract(s, a.phase_table), a.mode, read(a.moves), a.output)[
            "final_s"
        ]
    )
