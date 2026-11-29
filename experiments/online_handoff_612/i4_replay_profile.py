"""Replay the I2 production prefixes at the three authenticated original G5 sensor clocks."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from h4_rays import adapt, trace
from i5_free_grid import head_image, RULES
from i5_ray_chords import write_rows
from oracle_exploration import read
from recovery_motion import interpolate_motion


def writing_rows(scene, body, head, flat):
    op = scene.optics
    rays = op.rays(body, head)
    rows, a, b, k = adapt(head, op.pixels, rays)
    _, bits, at = trace(a, b, k, "native25", flat)
    out = []
    for j in np.flatnonzero(bits):
        i = int(rows[j])
        point = a[j] + (b[j] - a[j]) * (at[j] / np.linalg.norm(b[j] - a[j]))
        out.append(
            dict(
                pixel_uv=op.uv[i].tolist(),
                pixel_index=i,
                free=bool(bits[j] & 1),
                occupied=bool(bits[j] & 2),
                physical_hit=int(rays[2][i]),
                surface=op.names[int(rays[1][i])],
                adapted_start_m=a[j].tolist(),
                adapted_end_m=b[j].tolist(),
                first_target_sample_m=point.tolist(),
            )
        )
    return out


class Curve:
    """Concatenate accepted motion prefixes. Each fallback brake retains its original local times."""

    def __init__(self, data):
        self.segments = data["segments"]
        self.offset = np.r_[0.0, np.cumsum([s["prefix_s"] for s in self.segments])]
        if not self.segments or np.any(np.diff(self.offset) <= 0):
            raise ValueError("Empty or nonadvancing certified motion profiles")
        self.knots = []
        self.breaks = []
        last = None
        for i, segment in enumerate(self.segments):
            pts = segment["points"]
            t = np.array([r[0] for r in pts])
            q, v = np.array([r[1] for r in pts]), np.array([r[2] for r in pts])
            prefix = segment["prefix_s"]
            end = np.flatnonzero(np.isclose(t, prefix, atol=1e-9, rtol=0))
            if (
                segment["index"] != i
                or t[0] != 0
                or len(end) != 1
                or np.any(np.diff(t) <= 0)
                or q.shape != (len(t), 7)
                or v.shape != q.shape
                or not np.isfinite(np.c_[t, q, v]).all()
            ):
                raise ValueError("Invalid native curve knots")
            if (
                last is not None
                and max(np.max(abs(q[0] - last[0])), np.max(abs(v[0] - last[1])))
                > 1.0e-7
            ):
                raise ValueError("Prefix kinematics do not agree at handoff")
            n = int(end[0]) + 1
            last = (q[n - 1], v[n - 1])
            self.knots.append((t[:n], q[:n], v[:n]))
            self.breaks.append(len(t) - n)
        if np.max(abs(last[1])) > 1e-7:
            raise ValueError(
                "A moving final prefix does not authenticate a terminal hold"
            )
        self.total = float(self.offset[-1])
        self.final = last[0]

    def sample(self, times):
        qout = []
        vout = []
        for t in np.atleast_1d(times):
            if t >= self.total:
                qout.append(self.final)
                vout.append(np.zeros(7))
                continue
            j = max(
                0,
                min(
                    len(self.segments) - 1,
                    int(np.searchsorted(self.offset, t, side="right") - 1),
                ),
            )
            ts, qs, vs = self.knots[j]
            local = max(0.0, float(t - self.offset[j]))
            i = int(
                np.clip(np.searchsorted(ts, local, side="right") - 1, 0, len(ts) - 2)
            )
            h = ts[i + 1] - ts[i]
            s = np.clip((local - ts[i]) / h, 0.0, 1.0)
            ramp = interpolate_motion(qs[i], qs[i + 1], vs[i], vs[i + 1], h, s)
            if ramp is not None:
                q, v = ramp[:2]
            else:
                q = (1 - s) * qs[i] + s * qs[i + 1]
                v = (qs[i + 1] - qs[i]) / h
            qout.append(q)
            vout.append(v)
        return np.asarray(qout), np.asarray(vout)


def predict(scene, curve, flat, source, stem, limit=20.0):
    if limit > scene.clock.duration:
        raise ValueError(
            "An original physical source period cannot be extrapolated for this prediction"
        )
    origin = scene.tick["map_origin_ros_ns"]
    images = np.broadcast_to(scene.grid, (len(RULES), replay.N)).copy()
    events = scene.tick["head_source_identities"]
    events = [
        e
        for e in events
        if 0 < e["relative_ns"] * 1e-9 <= limit
        and 0 <= e["fused_stamp_ns"] - origin <= round(limit * 1e9)
    ]
    groups = defaultdict(list)
    shots = []
    for i, e in enumerate(events):
        groups[e["fused_stamp_ns"], e["input_sha256"]].append(i)
    times = [(e["physical_stamp_ns"] - origin) * 1e-9 for e in events]
    q, _ = curve.sample(times)
    bodies, heads = scene.optics.frames(q)
    first = [None] * len(RULES)
    known_at = [None] * len(RULES)
    allheads = set()
    transition = None
    acquisitions = np.full((len(RULES), replay.N), np.nan)
    start_known = np.count_nonzero(scene.grid)
    target = int(flat)
    for (fused, rawsha), ids in sorted(groups.items()):
        packet = np.zeros_like(images)
        heads_this = []
        srcs = []
        for i in ids:
            e = events[i]
            sid = e["head"]
            states, sources = head_image(
                scene, bodies[i], heads[i, sid], sid, (target,)
            )
            np.maximum(packet, states, out=packet)
            if times[i] >= curve.total - 1e-10:
                allheads.add(sid)
            heads_this.append(sid)
            if np.any(states[:, target]):
                srcs.append(
                    dict(
                        physical_s=times[i],
                        source_stamp_ns=e["physical_stamp_ns"],
                        head=sid,
                        q=q[i].tolist(),
                        states=states[:, target].tolist(),
                        source=sources[target],
                        native_writing_pixels=writing_rows(
                            scene, bodies[i], heads[i, sid], target
                        )
                        if states[0, target]
                        else [],
                    )
                )
        dt = (fused - origin) * 1e-9
        old = images[:, target].copy()
        new = (images == 0) & (packet != 0)
        acquisitions[new] = dt
        np.maximum(images, packet, out=images)
        for m, rule in enumerate(RULES):
            if first[m] is None and old[m] == 0 and images[m, target] != 0:
                selected = [s for s in srcs if s["states"][m] == images[m, target]]
                if not selected:
                    raise ValueError(
                        "A first known cell must identify an originating physical row"
                    )
                first[m] = dict(
                    rule=rule,
                    first_predicted_fused_s=dt,
                    first_source_s=min(s["physical_s"] for s in selected),
                    state=int(images[m, target]),
                    raw_clock_record_sha256=rawsha,
                    source_rows=selected,
                )
                known_at[m] = images[m].copy()
        shots.append(
            dict(
                fused_s=dt,
                source_clock_fused_ns=int(fused),
                source_clock_input_sha256=rawsha,
                clock_output_sha256=events[ids[0]]["adapted_sha256"],
                physical_head_stamps=[
                    [events[i]["head"], events[i]["physical_stamp_ns"]] for i in ids
                ],
                target_rows=srcs,
                new_native_known_cells=np.flatnonzero(new[0]).tolist(),
                native_target_before=int(old[0]),
                native_target_after=int(images[0, target]),
            )
        )
        if transition is None and len(allheads) == 8:
            transition = (dt, images.copy())
    if transition is None and curve.total <= limit:
        complete = False
    else:
        complete = transition is not None
    stem.parent.mkdir(exist_ok=True, parents=True)
    path = stem.with_suffix(".packets.jsonl.gz")
    write_rows(path, shots)
    maps = stem.with_suffix(".maps.npz")
    np.savez_compressed(
        maps,
        initial=scene.grid,
        endpoint=transition[1]
        if transition is not None
        else np.empty((0, replay.N), dtype=np.uint8),
        at_end_of_window=images,
        first_known_by_cell_s=acquisitions,
        at_first_target=np.stack(
            [x if x is not None else np.zeros(replay.N, np.uint8) for x in known_at]
        ),
    )
    summary = dict(
        tag=scene.tick["tag"],
        target_flat=target,
        source_curve=source,
        initial_native_map_stamp_ns=origin,
        initial_map_sha256=hashlib.sha256(scene.grid.tobytes()).hexdigest(),
        initial_known=int(start_known),
        source_clock_sha256=sha(scene.clock_path),
        true_world_sha256=scene.meta["world_sha256"],
        collision_sha256=scene.meta["collision_sha256"],
        physical_heads=8,
        source_head_frames=len(events),
        fused_packets=len(groups),
        motion_prefix_duration_s=curve.total,
        horizon_s=limit,
        complete_endpoint_view=complete,
        complete_endpoint_view_fused_s=float(transition[0]) if complete else None,
        rule_order=RULES,
        first_target_writes=dict(zip(RULES, first)),
        final_target_by_rule=images[:, flat].tolist(),
        fallback_brake_and_hold_knots_excluded=curve.breaks,
        first_command_anchor="source q0 at native map stamp; handoff ideal at each actual scheduled prefix boundary",
        packet_ledger=path.name,
        packet_ledger_sha256=sha(path),
        maps=maps.name,
        maps_sha256=sha(maps),
        online_status="Prediction against archived sensor clocks. Native signature, first nonzero command, current-world echo and native map acknowledgement require a separate online window.",
    )
    save_json(stem.with_suffix(".json"), summary)
    return summary


def run(root, profile, tag, flat, scene_name, out):
    scene = Scene(root, scene_name)
    scene.load_source_clock(tag)
    doc = read(profile)
    native = next(v for v in scene.map_info["source_windows"] if v["tag"] == tag)
    if (
        doc["map_ns"] != native["grid_header_ns"]
        or doc["map_sha256"] != native["map_state_sha256"]
    ):
        raise ValueError(
            "The curve must be produced on this exact source map including its stamp"
        )
    curve = Curve(doc)
    if not np.allclose(curve.sample([0.0])[0][0], native["q"], rtol=0, atol=1e-7):
        raise ValueError("Curve starting state differs from the measured source")
    source = {k: doc[k] for k in ("map_ns", "map_sha256", "envelope_sha256", "path_id")}
    receipt_path = profile.parent.parent / "certificate_results.json"
    receipt = read(receipt_path)
    matches = [
        r
        for r in receipt["calls"]
        if r["tag"] == tag
        and r["target"] == flat
        and r["certified"]
        and r["path_id"] == doc["path_id"]
    ]
    if not matches or receipt["model_sha256"] != doc["envelope_sha256"]:
        raise ValueError(
            "No matching native service certification receipt in the source run"
        )
    source.update(
        file=profile.name,
        sha256=sha(profile),
        qualification=dict(
            service_certified=True,
            calls=len(matches),
            library_sha256=receipt["native_sha256"],
            gcdf_checkpoint_sha256=receipt["checkpoint_sha256"],
            gcdf_margin_m=receipt["gcdf_margin_m"],
            max_geometry_error_rad=max(
                float(r["max_geometry_error_rad"]) for r in matches
            ),
            profile_parent=profile.parent.parent.name,
        ),
    )
    return predict(scene, curve, flat, source, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--profile", required=True, type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--flat", type=int, required=True)
    p.add_argument("--scene", default="height_clutter")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = run(a.workspace, a.profile, a.tag, a.flat, a.scene, a.out)
    print(
        r["tag"],
        r["motion_prefix_duration_s"],
        r["first_target_writes"]["native25"],
        flush=True,
    )
