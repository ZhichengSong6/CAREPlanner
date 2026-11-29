"""Search explicit joint-speed schedules for the shortest verified one-action 20623 exposure."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json
from h4_certification import Contract, Motion
from h4_route_replay import measure, verify, write_gz, initial_last_seen
from h4_scene import Scene
from h4_view_search import MODES
from oracle_exploration import read

SPEEDS = (
    0.82,
    0.70,
    0.60,
    0.55,
    0.5,
    0.45,
    0.4,
    0.375,
    0.35,
    0.325,
    0.30,
    0.285,
    0.27,
    0.25,
    0.22,
    0.2,
    0.16,
    0.1,
    0.05,
    0.025,
)


def pose_screen(c, a, b, v, grid):
    motion = Motion(a, b, v)
    ts = np.unique(
        np.r_[
            motion.ramp,
            motion.duration - motion.ramp,
            0.12 * motion.duration,
            0.5 * motion.duration,
            0.88 * motion.duration,
        ]
    )
    p, dq = motion.sample(ts)
    margins = []
    try:
        for t, speed in zip(ts, dq):
            phase = (
                "decel"
                if t > motion.duration - motion.ramp
                else "start"
                if t < max(motion.ramp, c.start)
                else "cruise"
            )
            margins.append(c.probed_margins(abs(speed), (phase,)))
    except ValueError:
        return False
    return c.collect(p, margins, np.zeros((len(p), 8))).allowed(grid)


def run(s, c, n):
    folder = s.out / s.scene
    qs = np.load(folder / "refined_views.npz")
    q = qs["q"]
    reasons = qs["reason"]
    opt = np.flatnonzero(np.any(reasons == 0, axis=(1, 2)))
    valid = [int(k) for k in opt if c.rest(q[k]).allowed(s.grid)]
    if not valid:
        save_json(
            folder / (c.name + "_fast_profiles.json"),
            dict(
                source="refined_views.npz",
                optical=len(opt),
                hold_supported=0,
                results={},
            ),
        )
        return
    rng = np.random.default_rng(61820634)

    def rank():
        # Include fast-path size, small proximal motion, and spread over every
        # observed positive family. All choices are recorded before reading exposure times.
        rankings = [
            sorted(valid, key=lambda k: np.max(abs(q[k] - s.q0))),
            sorted(valid, key=lambda k: np.linalg.norm(q[k] - s.q0)),
            sorted(
                valid,
                key=lambda k: np.linalg.norm((q[k] - s.q0)[:4])
                / np.max(abs(q[k] - s.q0)),
            ),
            list(rng.permutation(valid)),
        ]
        extra = folder / "first_certified_direct.json"
        chosen = [read(extra)["view"]] if extra.exists() else []
        for row in zip(*rankings):
            for k in row:
                if k not in chosen:
                    chosen.append(int(k))
            if len(chosen) >= n:
                break
        return chosen[:n]

    rows = []
    tested = 0
    for k in rank():
        row = dict(source_id=int(k), geometric_speed_tests=[], feasible=None)
        for v in SPEEDS:
            passed = pose_screen(c, s.q0, q[k], v, s.grid)
            row["geometric_speed_tests"].append([v, passed])
            tested += 1
            if not passed:
                continue
            edge = c.edge(s.q0, q[k], v)
            if edge.allowed(s.grid):
                row["feasible"] = dict(peak=v, time=edge.duration, intervals=edge.knots)
                break
        rows.append(row)
    output = {}
    for m, mode in enumerate(MODES):
        allowed = sorted(
            (
                r
                for r in rows
                if r["feasible"] and np.any(reasons[r["source_id"], :, m] == 0)
            ),
            key=lambda r: r["feasible"]["time"],
        )
        finish = None
        seen = None
        for row in allowed[:16]:
            k = row["source_id"]
            v = row["feasible"]["peak"]
            r = c.edge(s.q0, q[k], v)
            after, ev = measure(
                s,
                c,
                mode,
                s.grid,
                s.q0,
                q[k],
                v,
                0.0,
                last_seen=initial_last_seen(s),
                needed=r.u,
            )
            good = (
                r.allowed(after)
                and ev["first_target_external_free_write"] is not None
                and not ev["source_expiry_unconfirmed_required_centres"]
            )
            row.setdefault("packet_replay", {})[mode] = dict(
                clear=good,
                end_s=ev["all_heads_observed_at_end_s"],
                first_s=ev["first_target_external_free_write"]["t_s"]
                if ev["first_target_external_free_write"]
                else None,
            )
            if not good:
                continue
            if finish is None or ev["all_exposures_fused_s"] < finish[0]:
                finish = (ev["all_exposures_fused_s"], k, v)
            t = ev["first_target_external_free_write"]["earliest_fused_s"]
            if seen is None or t < seen[0]:
                seen = (t, k, v)
        for label, sel in [("first_write", seen), ("all_head_finish", finish)]:
            if sel is None:
                continue
            t, k, v = sel
            moves = [dict(q=q[k].tolist(), speed=v)]
            target = folder / (c.name + "_" + mode) / ("fastest_" + label + ".json")
            target.parent.mkdir(exist_ok=True, parents=True)
            record = verify(s, c, mode, moves, target)
            save_json(target.with_name("fastest_" + label + "_moves.json"), moves)
            output.setdefault(mode, {})[label] = dict(
                value_s=t,
                verified_source_view=k,
                peak_joint_rad_s=v,
                first_write_s=record["first_external_target_free_s"],
                first_fused_s=record["first_external_target_fused_s"],
                all_heads_finished_s=record["final_s"],
                file=str(target.relative_to(folder)),
            )
    write_gz(folder / (c.name + "_fast_profile_receipts.json.gz"), rows)
    save_json(
        folder / (c.name + "_fast_profiles.json"),
        dict(
            scene=s.scene,
            source="refined_views.npz",
            calibration_sha256=c.table.sha256,
            range_rad_s=list(SPEEDS),
            optical=len(opt),
            hold_supported=len(valid),
            explicit_profiles=tested,
            configuration_budget=n,
            sampling="Deterministic tuple of fastest joint distance, Euclidean distance, small proximal motion and fixed-seed random.",
            path_replay="Up to the 16 fastest already-certified speed profiles for each mapper received full physical event replay.",
            ordinary_goal_separate=True,
            results=output,
            scope="Shortest demonstrated in this explicitly tested set. The continuous pose, time and profile domains are larger.",
        ),
    )
    print(s.scene, c.name, output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--scene", required=True)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--poses", type=int, default=96)
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    run(s, Contract(s, a.phase_table), a.poses)
