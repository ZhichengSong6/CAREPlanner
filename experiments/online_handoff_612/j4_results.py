"""Summarize native empty-scene optics, reachable prefixes and residual case014 goal obstructions."""

import argparse
from collections import Counter
import csv, gzip, json
from pathlib import Path
import numpy as np
from audit_mount_envelope import flange_gaps, FLANGE_CENTERS
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_joint_gap import static_contract
from oracle_exploration import STUDY, read
from j4_prerequisite_evidence import materialize


def source_gaps(req, state):
    missing, occupied = req.blocked(state)
    return (len(occupied), len(missing)), missing.tolist(), occupied.tolist()


def steps_of(row, kind):
    if kind == "causal":
        return row["best_path"]
    return (row.get("best") or {}).get("steps", [])


def make(root):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    s = Scene(root, "baseline")
    c, r = static_contract(
        s, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    with np.load(d / "j3/baseline/B3/map.npz") as f:
        state, q0 = f["state"], f["q_start"]
    with np.load(d / "j3/baseline/B3/goals.npz") as f:
        idx = f["all_physical"]
    with np.load(d / "j3/goal_bank.npz") as f:
        qs = f["q"][idx]
    names = ["original"]
    maps = [state]
    paths = [[]]
    skills = []
    all_opt = Counter()
    writers = {}
    rr = []
    for f in sorted(p.glob("radial_*.json")):
        v = read(f)
        all_opt.update(v["counts"])
        rr.append(
            dict(
                seed=v["seed"],
                file=f.name,
                sha256=sha(f),
                tested=v["counts"]["internal_poses_checked"],
                held_writes_retained=len(v["reported_diverse_witnesses"]),
            )
        )
        for w in v["reported_diverse_witnesses"]:
            writers.setdefault(tuple(np.round(w["q"], 9)), w)
    for pattern, kind in [("causal_*", "causal"), ("active_*", "active")]:
        for f in sorted(p.glob(pattern + "/result.json")):
            v = read(f)
            ps = steps_of(v, kind)
            m = f.parent / "best_map.npz"
            if not m.exists():
                continue
            with np.load(m) as z:
                gr = z["state"]
                t = float(z["t"])
            marker = f.parent.name
            names.append(marker)
            maps.append(gr)
            paths.append(ps)
            skills.append(
                dict(
                    kind=kind,
                    folder=f.parent.name,
                    seed=v["seed"],
                    source_file_sha256=sha(f),
                    end_s=t,
                    step_count=len(ps),
                    expanded=v.get("evaluated", {}),
                    trials=v.get("trials_complete"),
                    exposed_before_real_clock_end=all(
                        (s1.get("optics") or s1.get("packet_receipts"))["clock_cycles"]
                        == [0]
                        for s1 in ps
                    ),
                    predicted_initial_unknown_now_free=int(
                        np.sum((state == 0) & (gr == 1))
                    ),
                    predicted_initial_unknown_now_occupied=int(
                        np.sum((state == 0) & (gr == 2))
                    ),
                    original_target_20623_state_after=int(gr[20623]),
                    known_after=int(np.sum(gr != 0)),
                )
            )
    observed = None
    shortcuts = sorted((p / "earlier_gap_observation").rglob("result.json"))
    offers = []
    for f in shortcuts:
        row = read(f).get("best")
        if row:
            offers.append((row["first_native_free_s"], str(f), row))
    if offers:
        _, f, row = min(offers, key=lambda a: a[0])
        f = Path(f)
        sub = str(f.parent.relative_to(p))
        with np.load(f.parent / "after.npz") as z:
            gr = z["state"]
            t = float(z["t"])
        e = row["first_event"]
        observed = dict(
            cell=15352,
            first_physical_s=e["physical_s"],
            first_fused_s=e["fused_s"],
            source_clock_cycle=e["source_clock_cycle"],
            source_head=e["head"],
            source_packet_sha256=e["source_sha256"],
            relative_result=str(f.relative_to(d / "j4")),
            route_sha256=sha(f.parent / "curve.json.gz"),
            duration_s=row["curve_duration_s"],
            arrival_fusion_s=row["eight_head_complete_s"],
            start_sample_clock_sha256=sha(s.clock_path),
        )
        names.append(sub)
        maps.append(gr)
        paths.append([dict(curve="curve.json.gz")])
        skills.append(
            dict(
                kind="shortcut",
                folder=sub,
                source_file_sha256=sha(f),
                end_s=t,
                step_count=1,
                exposed_before_real_clock_end=row["evidence"]["clock_cycles"] == [0],
                predicted_initial_unknown_now_free=int(
                    np.sum((gr == 1) & (state == 0))
                ),
                predicted_initial_unknown_now_occupied=int(
                    np.sum((gr == 2) & (state == 0))
                ),
                original_target_20623_state_after=int(gr[20623]),
                known_after=int(np.sum(gr != 0)),
            )
        )
    prereqs = materialize(d, s)
    independent = prereqs["independent_best_by_cell"]
    ds = {row["trajectory"] for row in independent.values()}
    if prereqs["best_both_schedule"]:
        ds.add(prereqs["best_both_schedule"]["folder"])
    for rel in sorted(ds):
        directory = p / rel
        f = directory / "result.json"
        doc = read(f)
        if doc.get("steps"):
            retained = doc["steps"]
            fresh = all(st["packet_receipts"]["clock_cycles"] == [0] for st in retained)
        else:
            b = doc["best"]
            retained = [dict(curve="curve.json.gz")]
            fresh = (b.get("effects") or b["evidence"])["clock_cycles"] == [0]
        with np.load(directory / "after.npz") as z:
            g = z["state"]
            now = float(z["t"])
        names.append(rel)
        maps.append(g)
        paths.append(retained)
        skills.append(
            dict(
                kind="shared_observation",
                folder=rel,
                source_file_sha256=sha(f),
                end_s=now,
                step_count=len(retained),
                exposed_before_real_clock_end=fresh,
                predicted_initial_unknown_now_free=int(np.sum((g == 1) & (state == 0))),
                predicted_initial_unknown_now_occupied=int(
                    np.sum((g == 2) & (state == 0))
                ),
                original_target_20623_state_after=int(g[20623]),
                known_after=int(np.count_nonzero(g)),
            )
        )
    bymap = {
        name: dict(
            terminal=None,
            write20623=None,
            all_terminal_physically_feasible=len(qs),
            held_physical_writer_count=len(writers),
            terminal_clear=0,
            write20623_clear=0,
        )
        for name in names
    }
    provider_counts = Counter()
    for typ, collection in [("terminal", qs), ("write20623", list(writers))]:
        for j, q_ in enumerate(collection):
            q = np.asarray(q_)
            req = c.rest(q, r)
            if req.issues:
                raise ValueError("The originally eligible pose is physically invalid")
            if observed is not None and observed["cell"] in req.blocked(state)[0]:
                provider_counts[typ] += 1
            for name, state_ in zip(names, maps):
                scr, mi, oc = source_gaps(req, state_)
                b = bymap[name]
                if scr == (0, 0):
                    b[typ + "_clear"] += 1
                if b[typ] is None or tuple(b[typ]["order"]) > scr:
                    b[typ] = dict(
                        order=list(scr),
                        unknown_count=len(mi),
                        occupied_count=len(oc),
                        unknown_ids=mi,
                        occupied_ids=oc,
                        q=q.tolist(),
                        collection_index=j,
                    )
    if observed:
        observed["initial_poses_requiring_cell"] = dict(provider_counts)
    for x in skills:
        x["recount"] = bymap[x["folder"]]
    s6 = {}
    for name, steps in zip(names, paths):
        qposes = [q0]
        for st in steps:
            f = p / name / (st.get("curve_file") or st.get("curve"))
            with gzip.open(f, "rt") as g:
                parts = json.load(g)["segments"]
            qposes.extend(x[1] for part in parts for x in part["points"])
        separated = flange_gaps(s.optics.robot, np.stack(qposes))[1]
        s6[name] = dict(
            checked_joint_knots=len(qposes),
            gap_m=separated.tolist(),
            included_every_retained_prefix_and_brake_sample=True,
        )
    save_json(
        d / "j4/s6.json",
        dict(
            collision_urdf_sha256=s.meta["collision_sha256"],
            fixed_mount_voxels=len(s.mask),
            source_prior=int(np.count_nonzero(s.prior)),
            centres_m=FLANGE_CENTERS.tolist(),
            runs=s6,
        ),
    )
    other = {}
    for kind in ("support", "support_routes", "corridors"):
        rows = []
        for f in sorted(
            p.glob(
                kind + "_*.json" if kind == "support" else kind + "_*" + "/result.json"
            )
        ):
            v = read(f)
            if kind == "support":
                rows.append(
                    dict(
                        seed=v["seed"],
                        proposals=v["requested_configurations"],
                        static_available=v["tested"]["g2_static_clear"],
                        eligible_optical=sum(
                            n
                            for k, n in v[
                                "clear_pose_histogram_by_new_goal_or_writer_cells"
                            ].items()
                            if int(k) > 0
                        ),
                        source=sha(f),
                        witnesses=len(v["best"]),
                    )
                )
            elif kind == "support_routes":
                rows.append(
                    dict(
                        seed=v["seed"],
                        goal_count=v["diverse_source_known_holds_checked"],
                        summary=v["checks"],
                        accepted=bool(v["best"]),
                    )
                )
            else:
                rows.append(
                    dict(
                        seed=v["seed"],
                        checked=v["processed"],
                        routes_found=bool(v["best"]),
                        edges_evaluated=sum(
                            t["edge_checks"].get("edges_evaluated", 0)
                            for t in v["trials"]
                        ),
                    )
                )
        other[kind] = rows
    w = min(
        writers.values(),
        key=lambda e: (
            len(e["occupied"]),
            len(e["required_unknown"]),
            e["max_joint_from_start"],
        ),
    )
    ext = p / "external_wrist_proof/bound.json"
    external = read(ext) if ext.is_file() else None
    i9file = d.parent / "612_round9/i4/baseline/g2/native25/views/20623.json"
    old = read(i9file)
    res = dict(
        scene="baseline",
        native_free_rule="25mm lattice, 25mm endpoint guard, valid physical return only",
        original_goal_rigid_blocker=read(d / "j3/baseline/B3/goal_hold.json")[
            "universal_ee_rigid_wrist_bounds"
        ]["UNKNOWN"],
        source_tag="c617g2empty1retry1",
        source_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
        scope="Off-line native I2 motion and fallback, exposure/fusion from an archived eight-head clock. Prefixes are not a recorded live arrival.",
        upper_external_by_head=old["empty_ground_height_by_head"],
        round9_optical_file_sha256=sha(i9file),
        external_wrist_completion_file="baseline/external_wrist_proof/bound.json"
        if external
        else None,
        wrist_external_excluded=all(
            h["exclusion_proven"] for h in external["heads"].values()
        )
        if external
        else None,
        optical_seeds=rr,
        optical_total=dict(all_opt),
        retained_distinct_physically_valid_writers=len(writers),
        physically_valid_writer_with_fewest_initial_gaps=w,
        initial_full_pose_recount=bymap["original"],
        runs=skills,
        supplemental=other,
        shared_prerequisite_search=prereqs,
        earliest_secondary_evidence=observed,
        complete_motion_from_q0_to_original_task_goal=any(
            read(p / x["folder"] / "result.json").get("final_task") is not None
            for x in skills
        ),
    )
    save_json(d / "j4/result.json", res)
    with (d / "j4/effort.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "search",
                "retained_steps",
                "elapsed_to_last_eight_head_fusion_s",
                "within_original_clock",
                "new_free",
                "new_occupied",
                "20623",
                "remaining_at_best_of_all_writer_holds",
                "remaining_at_best_of_all_original_terminal_holds",
            ]
        )
        for x in skills:
            writer.writerow(
                [
                    x["folder"],
                    x["step_count"],
                    x["end_s"],
                    x["exposed_before_real_clock_end"],
                    x["predicted_initial_unknown_now_free"],
                    x["predicted_initial_unknown_now_occupied"],
                    x["original_target_20623_state_after"],
                    x["recount"]["write20623"]["unknown_count"],
                    x["recount"]["terminal"]["unknown_count"],
                ]
            )
    print(
        [
            (
                x["folder"],
                x["end_s"],
                x["recount"]["write20623"]["unknown_count"],
                x["recount"]["terminal"]["unknown_count"],
            )
            for x in skills
        ],
        flush=True,
    )
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    make(p.parse_args().workspace)
