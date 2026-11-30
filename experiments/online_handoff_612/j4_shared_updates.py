"""Replan the remaining shared-cell approach on each causally updated eight-head map."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import audit_evidence_timing
from i4_replay_profile import Curve
from j2_time_search import TimeSearch
from j3_route_search import compressed
from j4_causal_exploration import advance_native
from oracle_exploration import STUDY, read


def run(root, donor_names, maximum):
    study = root / STUDY / "612_round10"
    folder = study / "j4/baseline"
    dst = folder / "shared_updates"
    dst.mkdir(exist_ok=True)
    scene = Scene(root, "baseline")
    scene.load_source_clock("c617g2empty1retry1")
    base = study / "j3/baseline/B3/map.npz"
    with np.load(base) as z:
        initial = z["state"]
    envelope = study.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    audit = ProfileAudit(scene, envelope, "g2")
    initial_age = initial_last_seen(scene)
    target = [14408, 14409]
    tracked = np.zeros(len(initial), bool)
    tracked[target] = True
    summary = {}
    logs = []
    counts = Counter()
    donors = {}
    for name in donor_names:
        w = folder / name
        with gzip.open(w / "curve.json.gz", "rt") as f:
            curve = json.load(f)
        best = read(w / "result.json")["best"]
        donor_effects = best.get("effects") or best["evidence"]
        verts = [np.asarray(q) for q in curve["vertices"]]
        variants = [("full", verts)]
        obj = Curve(curve)
        for cell in target:
            ev = next(
                (
                    e
                    for e in donor_effects["fused_packets_with_state_changes"]
                    if cell in e["free"]
                ),
                None,
            )
            if ev is None:
                continue
            p = ev["physical_s"]
            stop = obj.sample([p])[0][0]
            ix = min(
                int(np.searchsorted(obj.offset[1:], p)), len(curve["segments"]) - 1
            )
            variants.append(
                (
                    "exposure_" + str(cell),
                    verts[: curve["segments"][ix]["edge"] + 1] + [stop],
                )
            )
        donors[name] = dict(
            curve_sha256=sha(w / "curve.json.gz"), source_sha256=sha(w / "result.json")
        )
        for cfg, points in variants:
            if len(points) < 2:
                continue
            # All subdivisions share the trajectory's path. The new certificate uses only information
            # fused by the last complete on-path eight-head update. The map may acquire OCC as well.
            for splits in [
                (),
                (0.20,),
                (0.45,),
                (0.70,),
                (0.15, 0.40, 0.68),
                (0.15, 0.35, 0.55, 0.76),
                (0.10, 0.25, 0.43, 0.62, 0.81),
            ]:
                way = (
                    [points[0]]
                    + [points[0] + a * (points[1] - points[0]) for a in splits]
                    + points[1:]
                )
                age = initial_age.copy()
                state = initial.copy()
                phase = 0.0
                records = []
                curves = []
                first = {}
                for a, b in zip(way, way[1:]):
                    try:
                        solver = TimeSearch(audit, state)
                        parts = solver.certify([a, b], max(0.0, maximum - phase))
                        after, age, end, changes, effects = advance_native(
                            scene, parts, phase, state, age, tracked
                        )
                        audit_evidence_timing(audit, parts, state, phase, changes)
                    except ValueError as error:
                        counts["refused:" + str(error).split(":")[0][:95]] += 1
                        break
                    records.append(
                        dict(
                            q_start=a.tolist(),
                            q_end=b.tolist(),
                            start_s=phase,
                            reached_s=effects["reached_q_s"],
                            end_s=end,
                            segments=len(parts),
                            newly_free=int(np.sum((state == 0) & (after == 1))),
                            newly_occupied=int(np.sum((state == 0) & (after == 2))),
                            packet_receipts=effects,
                        )
                    )
                    curves.append(
                        dict(vertices=[a.tolist(), b.tolist()], segments=parts)
                    )
                    for cell in target:
                        if cell not in first:
                            for ev in effects["fused_packets_with_state_changes"]:
                                if cell in ev["free"]:
                                    first[cell] = ev
                                    break
                    state = after
                    phase = end
                    if phase > maximum or (first and all(k in first for k in target)):
                        break
                counts["attempted"] += 1
                logs.append(
                    dict(
                        donor=name,
                        input_cut=cfg,
                        fractions=splits,
                        waypoints=len(way),
                        fully_retained_actions=len(records),
                        elapsed_s=phase,
                        earliest_fused_s={k: e["fused_s"] for k, e in first.items()},
                    )
                )
                for cell, ev in first.items():
                    if (
                        summary.get(cell, {}).get("first_fused_s", np.inf)
                        <= ev["fused_s"]
                    ):
                        continue
                    ws = dst / str(cell)
                    ws.mkdir(exist_ok=True)
                    verified_steps = []
                    for j, (step, v) in enumerate(zip(records, curves)):
                        tag = "step_%d.json.gz" % j
                        compressed(ws / tag, v)
                        verified_steps.append(
                            dict(step, curve=tag, curve_sha256=sha(ws / tag))
                        )
                    np.savez_compressed(
                        ws / "after.npz", state=state, q=records[-1]["q_end"], t=phase
                    )
                    route = dict(
                        cell=cell,
                        donor=name,
                        first_fused_s=ev["fused_s"],
                        source_clock_cycle=ev["source_clock_cycle"],
                        first_event=ev,
                        total_s=phase,
                        steps=verified_steps,
                    )
                    save_json(ws / "result.json", route)
                    summary[cell] = dict(
                        relative_result=str((ws / "result.json").relative_to(folder)),
                        first_fused_s=ev["fused_s"],
                        all_heads_final_s=phase,
                        source_clock_cycle=ev["source_clock_cycle"],
                    )
                save_json(
                    dst / "result.json",
                    dict(
                        source_clock_sha256=sha(scene.clock_path),
                        native_map_sha256=sha(base),
                        envelope_sha256=sha(envelope),
                        clock_span_s=scene.clock.duration,
                        donors=donors,
                        attempts=logs,
                        results=summary,
                        counts=dict(counts),
                    ),
                )
                print(
                    name,
                    cfg,
                    splits,
                    [(k, round(v["first_fused_s"], 3)) for k, v in summary.items()],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--donors", nargs="+", required=True)
    p.add_argument("--horizon", type=float, default=60.0)
    a = p.parse_args()
    run(a.workspace, a.donors, a.horizon)
