"""Check the learned all-occupied gate and each handoff's occupied volume/wrist for retained observations."""

import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import audit_evidence_timing
from j2_gcdf_gradient import FrozenGradient
from j2_wrist_preview import WristPreview
from j4_causal_exploration import advance_native
from oracle_exploration import STUDY, read
from oracle_path import lattice
from oracle_source_clock import ExposureClock


def audit(root, names):
    d = root / STUDY / "612_round10"
    folder = d / "j4/baseline"
    s = Scene(root, "baseline")
    s.load_source_clock("c617g2empty1retry1")
    statefile = d / "j3/baseline/B3/map.npz"
    with np.load(statefile) as z:
        initial = z["state"]
    rt = s.collision.parents[3]
    for p in (
        rt / "devel/lib/python3/dist-packages",
        rt / "src/egocentric_arm_planner/scripts",
        rt / "src/care_confidence_map/scripts",
    ):
        sys.path.insert(0, str(p))
    au = ProfileAudit(
        s, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    out = folder / "partial_prechecks"
    out.mkdir(exist_ok=True)
    g0 = FrozenGradient(s, initial)
    try:
        for name in names:
            s.load_source_clock("c617g2empty1retry1")
            fn = folder / name / "curve.json.gz"
            with gzip.open(fn, "rt") as f:
                tr = json.load(f)
            parts = tr["segments"]
            total = sum(p["prefix_s"] for p in parts)
            if total <= 41.96:
                p = folder / "extended_recording/c617g2empty1retry1.json"
                data = read(p)
                s.clock_path = p
                s.tick = data
                s.clock = ExposureClock(
                    data["cycle_seconds"], data["head_exposure_seconds"]
                )
                s.clock_identity = {
                    (r["head"], r["relative_ns"]): r
                    for r in data["head_source_identities"]
                }
            track = np.zeros(len(initial), bool)
            track[[14408, 14409, 15352]] = True
            after, _, end, transitions, events = advance_native(
                s, parts, 0.0, initial, initial_last_seen(s), track
            )
            audit_evidence_timing(au, parts, initial, 0.0, transitions)
            signed = [
                lattice(np.asarray(a), np.asarray(b))
                for a, b in zip(tr["vertices"], tr["vertices"][1:])
            ]
            probes = np.vstack(signed)
            holes = np.flatnonzero(initial == 2)
            old = g0.minimum(probes)
            old["cell"] = int(holes[old["occupied_index"]])
            old["passes"] = old["learned_score"] >= 0.010
            g1 = FrozenGradient(s, after)
            try:
                worst = g1.minimum(probes)
                occ = np.flatnonzero(after == 2)
                worst["cell"] = int(occ[worst["occupied_index"]])
                worst["passes"] = worst["learned_score"] >= 0.010
            finally:
                g1.close()
            timeline = initial.copy()
            clock = 0.0
            j = 0
            pre = WristPreview(s, initial)
            rows = []
            for part in parts:
                while j < len(transitions) and transitions[j][0] <= clock + 1e-9:
                    _, iks, vs = transitions[j]
                    timeline[iks] = vs
                    j += 1
                pre.ids = np.flatnonzero(timeline == 2)
                pre.points = replay.COORDS[pre.ids]
                pre.tree = cKDTree(pre.points)
                row = pre.screen(part)
                row["handoff_s"] = clock
                row["map_OCC"] = len(pre.ids)
                rows.append(row)
                clock += part["prefix_s"]
            failed = [r for r in rows if not r["passed"]]
            save_json(
                out / (name.replace("/", "_") + ".json"),
                dict(
                    folder=name,
                    source_map_sha256=sha(statefile),
                    source_trajectory_sha256=sha(fn),
                    source_clock_sha256=sha(s.clock_path),
                    source_model_sha256=g0.receipt["checkpoint_sha256"],
                    all_occupied_learned_threshold=0.010,
                    initial_all_occupied_learned=old,
                    all_later_occupied_joint_upper_exposure=worst,
                    segments=len(parts),
                    passed_swept_wrist_and_volume=len(rows) - len(failed),
                    first_refusal=failed[0] if failed else None,
                    first_true_native_free={
                        k: next(
                            (
                                e["fused_s"]
                                for e in events["fused_packets_with_state_changes"]
                                if k in e["free"]
                            ),
                            None,
                        )
                        for k in [14408, 14409, 15352]
                    },
                    eight_head_complete_s=end,
                    clock_cycles=events["clock_cycles"],
                    by_prefix=rows,
                    scope="Production all-occupied precheck at the original map. If the union of final OCC also passes, the learned gate passes on every intermediate occupied set on this vertex-path lattice. Occupied volume and measured-wrist gates use the predicted start and the separately causal map for each prefix. These replays do not constitute a physical signed task run.",
                ),
            )
            print(
                name,
                old["learned_score"],
                worst["learned_score"],
                len(failed),
                len(rows),
                flush=True,
            )
    finally:
        g0.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--paths", nargs="+", required=True)
    a = p.parse_args()
    audit(a.workspace, a.paths)
