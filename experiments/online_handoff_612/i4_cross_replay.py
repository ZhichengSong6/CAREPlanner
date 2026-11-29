"""Cross-replay retained native and paired-table observation moves under each receiving map and speed contract."""

import argparse
from pathlib import Path
import shutil
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from h4_route_replay import initial_last_seen
from i4_dynamic_gap import ProfileAudit
from i4_replay_profile import Curve
from i4_goal_observations import advance, audit_evidence_timing, compare
from i5_free_grid import RULES
from oracle_exploration import STUDY, read


def run(root, name, kind):
    d = root / STUDY / "612_round9"
    base = d / "i4" / name
    package = base / kind / "native25"
    dy = read(package / "dynamic_union.json")
    field = (
        "i1/g2_measured_brake_envelope.json"
        if kind == "g2"
        else "i5/measured_reference_envelope.json"
    )
    scene = Scene(root, name)
    au = ProfileAudit(scene, d / field, kind)
    previous = package / "cross_checked_search.json"
    if (
        previous.is_file()
        and read(previous).get("native_clearance_library_sha256") != au.library_sha
    ):
        archive = package / "pre_final_library"
        archive.mkdir(exist_ok=True)
        for fname in [
            "cross_checked_search.json",
            "retimed_endpoint.maps.npz",
            "retimed_endpoint.json",
        ]:
            if (package / fname).is_file() and not (archive / fname).is_file():
                shutil.copyfile(package / fname, archive / fname)
    miss = np.array(dy["hypothetically_free"], int)
    targets = np.unique(np.r_[miss, 20623])
    with np.load(package / "state.npz") as z:
        anchor, native = z["anchor"], z["state"]
    grids = np.broadcast_to(scene.grid, (len(RULES), len(scene.grid))).copy()
    ages = np.broadcast_to(initial_last_seen(scene), grids.shape).copy()
    start = 0.0
    first = None
    if name == "height_clutter":
        official = d / "i2/final/profiles/c617g5finalclutter1_20623.json"
        profile = read(official)
        if kind == "g2":
            first_parts = profile["segments"]
        else:
            first_parts, cause = au.certificate(profile["vertices"], scene.grid)
            if not first_parts:
                raise ValueError(cause)
        cross = advance(
            scene, Curve(dict(segments=first_parts)), 0.0, grids, ages, targets
        )
        if not cross:
            raise ValueError("Insufficient exposure during the directed anchor")
        next_grid, next_ages, end, receipts = cross
        transitions = receipts.pop("transitions")
        k = audit_evidence_timing(au, first_parts, grids[0], 0.0, transitions)
        if not np.array_equal(next_grid[0], native):
            raise ValueError(
                "Complete fused 20623 endpoint differs from the independently reconstructed native map"
            )
        first = dict(
            duration_s=sum(p["prefix_s"] for p in first_parts),
            end_fused_s=end,
            prefixes_with_time_causal_native_or_paired_audit=k,
            source_head_poses=receipts,
            all_target_source_map_bytes_match=True,
        )
        grids, ages, start = next_grid, next_ages, end
    runs = []
    footpaths = []
    for donor in (kind, ("two_dimensional" if kind == "g2" else "g2")):
        prior = base / donor / "native25/directed_search.json"
        if not prior.is_file():
            continue
        witness = read(prior)
        paths = witness["best_additional_steps"]
        points = [(r["q"], r["source"]) for r in paths]
        footpaths.append((donor, sha(prior), points))
    best = (int(grids[0, 20623] != 1), int(np.sum(grids[0, miss] != 1)), start, 0.0)
    optimal = dict(
        donor=None,
        steps=[],
        after=compare(grids, miss),
        t=start,
        known_target=int(grids[0, 20623]),
    )
    best_grid, best_ages, best_q = grids.copy(), ages.copy(), anchor.copy()
    for donor, source_sha, points in footpaths:
        source = anchor.copy()
        g = grids.copy()
        seen = ages.copy()
        t = start
        steps = []
        reason = None
        snapshots = []
        for i, (q, label) in enumerate(points):
            parts, why = au.certificate([source, q], g[0], max_evaluated_s=120.0)
            if parts is None:
                reason = dict(step=i + 1, refusal=why)
                break
            replay = advance(scene, Curve(dict(segments=parts)), t, g, seen, targets)
            if replay is None:
                reason = dict(step=i + 1, refusal="outside_optical_action_budget")
                break
            after, new_seen, end, receipts = replay
            transitions = receipts.pop("transitions")
            try:
                checks = audit_evidence_timing(au, parts, g[0], t, transitions)
            except ValueError as exc:
                reason = dict(step=i + 1, refusal=str(exc))
                break
            steps.append(
                dict(
                    source=label,
                    q=q,
                    start_s=t,
                    motion_duration_s=sum(p["prefix_s"] for p in parts),
                    end_fused_s=end,
                    original_gap_before=int(np.sum(g[0, miss] != 1)),
                    original_gap_after=int(np.sum(after[0, miss] != 1)),
                    prefixes=checks,
                    target_state_after=int(after[0, 20623]),
                    optical=receipts,
                )
            )
            t = end
            g, seen = after, new_seen
            source = np.array(q)
            snapshots.append(compare(g, miss))
            cost = (
                int(g[0, 20623] != 1),
                int(np.sum(g[0, miss] != 1)),
                t,
                float(-np.count_nonzero(g[0]) + np.count_nonzero(grids[0])),
            )
            if cost < best:
                best = cost
                best_grid, best_ages, best_q = g.copy(), seen.copy(), source.copy()
                optimal = dict(
                    donor=donor,
                    steps=list(steps),
                    after=compare(g, miss),
                    t=t,
                    known_target=int(g[0, 20623]),
                )
        runs.append(
            dict(
                donor=donor,
                donor_search_sha256=source_sha,
                requested_steps=len(points),
                checked_steps=steps,
                first_failed_step=reason,
                identical_motion_results=snapshots,
            )
        )
    endpoint = package / "retimed_endpoint.maps.npz"
    np.savez_compressed(endpoint, endpoint=best_grid, endpoint_age=best_ages)
    anchor_source = {
        "kind": "validated_observation_endpoint",
        "q_end": best_q.tolist(),
        "map_sha256": sha(endpoint),
        "source_map_sha256": scene.map_info["states_file_sha256"],
        "original_gap_sha256": sha(package / "dynamic_union.json"),
        "source_table_sha256": sha(d / field),
        "generating_proposal_table": optimal["donor"],
        "num_validated_additional_steps": len(optimal["steps"]),
    }
    save_json(
        package / "retimed_endpoint.json",
        dict(
            complete_endpoint_view=True,
            complete_endpoint_view_fused_s=optimal["t"],
            source_curve=anchor_source,
            tag="c617g5finalclutter1"
            if name == "height_clutter"
            else scene.tick["tag"],
        ),
    )
    out = dict(
        scene=name,
        receiving_table=kind,
        dynamic_gap_sha256=sha(package / "dynamic_union.json"),
        source_table_sha256=sha(d / field),
        native_clearance_library_sha256=au.library_sha,
        best_endpoint=anchor_source,
        first_20623=first,
        dual_source_clocks="Original head and complete fused packet times. Later cycles repeat archived timing. A geometry/ray-positive result remains an offline forecast.",
        initial=compare(grids, miss),
        trials=runs,
        best_validated=optimal,
    )
    save_json(package / "cross_checked_search.json", out)
    print(
        name,
        kind,
        [(r["donor"], len(r["checked_steps"]), r["first_failed_step"]) for r in runs],
        optimal["after"]["native25"]["missing_or_occupied"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--kind", required=True)
    a = p.parse_args()
    run(a.workspace, a.scene, a.kind)
