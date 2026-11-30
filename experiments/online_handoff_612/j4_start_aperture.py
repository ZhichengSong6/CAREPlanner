"""Directly optimize measured free samples inside the connected base yaw interval."""

import argparse
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import native_pose
from i4_replay_profile import writing_rows
from oracle_exploration import STUDY, read

CELLS = [20623, 17875, 16127]


def oracle():
    path = Path(__file__).with_name("j4_aperture_rays.cpp")
    digest = hashlib.sha256(
        b"".join(
            f.read_bytes()
            for f in [
                path,
                path.with_name("h4_optical.cpp"),
                path.with_name("oracle_raster.cpp"),
            ]
        )
    ).hexdigest()
    so = Path(tempfile.gettempdir()) / (
        "care_j4_aperture_%d_%s.so" % (os.getuid(), digest[:20])
    )
    if not so.exists():
        fd, n = tempfile.mkstemp(dir=so.parent, suffix=".so")
        os.close(fd)
        try:
            subprocess.run(
                ["c++", "-O3", "-std=c++14", "-fPIC", "-shared", str(path), "-o", n],
                check=True,
            )
            os.replace(n, so)
        finally:
            if os.path.isfile(n):
                os.unlink(n)
    fun = ct.CDLL(str(so)).j4_aperture_nearest
    double = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fun.argtypes = [
        double,
        double,
        integer,
        double,
        ct.c_int,
        double,
        double,
        ct.c_int,
        ct.c_int,
        double,
        ct.c_int,
        ct.c_double,
        double,
        integer,
    ]
    fun.restype = None
    return fun, digest


def closest(op, fun, qs, targets=CELLS):
    if len(op.env) != 1 or op.kinds[op.nbody] != 3:
        raise ValueError(
            "The near-sample renderer requires an empty world with one ground plane"
        )
    n = len(qs)
    pts = np.ascontiguousarray(replay.COORDS[targets])
    b, h = op.frames(qs)
    results = np.zeros((n, 8, len(targets), 2, 4))
    labels = np.full((n, 8, len(targets), 2, 3), -1, np.int32)
    fun(
        np.ascontiguousarray(b),
        np.ascontiguousarray(h),
        op.kinds,
        op.sizes,
        op.nbody,
        op.env,
        op.pixels,
        len(op.uv),
        n,
        pts,
        len(targets),
        0.14,
        results,
        labels,
    )
    return results, labels


def run(root, seed, per_gen, ngen):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    dst = p / "start_aperture" / str(seed)
    dst.mkdir(exist_ok=True, parents=True)
    scene = Scene(root, "baseline")
    scene.load_source_clock("c617g2empty1retry1")
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(scene, model, "g2")
    fun, fingerprint = oracle()
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        state = z["state"]
    au.grid(state)
    edges = read(p / "closure/yaw_reachable.json")["variants"]["physical_q0_map"][
        "bounding_yaw_interval_rad"
    ]
    lower, upper = scene.cert.lower.copy(), scene.cert.upper.copy()
    lower[0], upper[0] = edges[0] + 1e-6, edges[1] - 1e-6
    r = np.array([au.table.at_speed(k, 0.0).r_m for k in scene.links])
    snapshots = read(p / "closure/result.json")["sources"]
    starts = {}
    for stem, info in snapshots.items():
        f = p / "closure" / (stem + ".npz")
        if sha(f) != info["source"]:
            raise ValueError("Historical seed bank changed")
        with np.load(f) as z:
            for q in z["q"][
                (np.diff(z["prereq_index"]) == 0)
                & (z["q"][:, 0] > lower[0])
                & (z["q"][:, 0] < upper[0])
            ]:
                starts.setdefault(tuple(q.round(8)), q)
    initial_horizontal = np.array(list(starts.values()))
    bank = initial_horizontal
    rng = np.random.default_rng(seed)
    archive = [{}, {}, {}]
    proven = [{}, {}, {}]
    hist = []
    old_best = {}
    for gen in range(ngen + 1):
        if gen:
            proposals = []
            for a in archive:
                parents = list(a.values())[:36]
                if not parents:
                    continue
                j = rng.integers(len(parents), size=per_gen)
                qs = np.array([parents[i]["q"] for i in j])
                width = rng.choice(
                    [0.012, 0.035, 0.075, 0.14, 0.25, 0.48], size=(len(qs), 1)
                ) * max(0.45, 0.95**gen)
                qs += (
                    rng.normal(size=qs.shape)
                    * width
                    * np.array([0.55, 0.55, 1.1, 0.85, 1.2, 1.2, 1.4])
                )
                proposals.append(np.clip(qs, lower, upper))
            bank = np.vstack(proposals)
        data = [[], [], []]
        credible = [0, 0, 0]
        tries = [0, 0, 0]
        optics_count = 0
        by_head = np.full((8, 3, 2), -np.inf)
        for beg in range(0, len(bank), 96):
            qs = bank[beg : beg + 96]
            gaps = au.distances(qs) - r
            deficits = np.maximum(-gaps.min(axis=1), 0.0)
            keep = deficits < (0.009 if gen else 1.0e-6)
            qs = qs[keep]
            deficits = deficits[keep]
            if not len(qs):
                continue
            out, lab = closest(scene.optics, fun, qs)
            optics_count += len(qs)
            for j, q in enumerate(qs):
                # Collision feasibility is independent of the map. Generation zero contains
                # only exact physically clear source poses with no missing required cell.
                rq = None
                for c, target in enumerate(CELLS):
                    field = out[j, :, c, :, 0]
                    he, cl = np.unravel_index(np.argmax(field), field.shape)
                    spare = field[he, cl]
                    if not np.isfinite(spare) or spare < -0.14:
                        continue
                    old = list(archive[c].values())
                    adj = spare - 8.0 * deficits[j]
                    if gen and old and spare < 0 and adj < old[-1]["rank"] - 0.014:
                        continue
                    if rq is None:
                        rq = au.c.rest(q, au.hold)
                    if rq.issues:
                        continue
                    unknown, occ = rq.blocked(state)
                    if len(occ):
                        continue
                    tries[c] += 1
                    if not len(unknown):
                        by_head[:, c] = np.maximum(by_head[:, c], out[j, :, c, :, 0])
                    ix = int(lab[j, he, c, cl, 0])
                    entry = dict(
                        q=q.tolist(),
                        head=int(he),
                        source_class=int(cl) + 1,
                        pixel=ix,
                        step=int(lab[j, he, c, cl, 2]),
                        surface=scene.optics.names[int(lab[j, he, c, cl, 1])],
                        margin_m=float(spare),
                        sample_xyz_m=out[j, he, c, cl, 1:].tolist(),
                        clearance_deficit_m=float(deficits[j]),
                        required_unknown=unknown.tolist(),
                        rank=float(adj),
                    )
                    if gen == 0 or len(unknown) <= 7:
                        data[c].append(entry)
                    if spare >= 0.0 and not len(unknown):
                        B, H = scene.optics.frames(q[None])
                        actual = native_pose(scene, q)
                        pixels = [
                            x
                            for x in writing_rows(scene, B[0], H[0, he], target)
                            if x["free"]
                        ]
                        if actual[target] != 1 or not pixels:
                            continue
                        entry["actual_writing_rows"] = pixels
                        credible[c] += 1
                        proven[c].setdefault(tuple(q.round(7)), entry)
        if not gen:
            counts = len(bank)
        for c in range(3):
            merged = list(archive[c].values()) + data[c]
            merged.sort(key=lambda k: -k["rank"])
            best = []
            for row in merged:
                coords = np.asarray(row["q"])
                if all(
                    np.linalg.norm(coords - np.asarray(b["q"])) > 0.045 for b in best
                ):
                    best.append(row)
                if len(best) == 36:
                    break
            archive[c] = {tuple(np.round(x["q"], 7)): x for x in best}
            original = [z for z in merged if not z["required_unknown"]]
            if original and (
                c not in old_best or old_best[c]["margin_m"] < original[0]["margin_m"]
            ):
                old_best[c] = original[0]
        hg = [
            [[float(x) if np.isfinite(x) else None for x in side] for side in head]
            for head in by_head
        ]
        hist.append(
            dict(
                gen=gen,
                proposed=len(bank),
                evaluated_after_initial_clearance=optics_count,
                examined_highest_optics=tries,
                new_native_writers=credible,
                greatest_signed_optical_corner_spare_m_for_checked_original_map_poses_by_head_cell_and_type=hg,
            )
        )
        summary = dict(
            seed=seed,
            per_gen_per_cell=per_gen,
            completed_generations=gen + 1,
            cells=CELLS,
            initial_q1_interval_rad=edges,
            native_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
            source_clock_sha256=sha(scene.clock_path),
            oracle_sha256=fingerprint,
            frozen_seed_bank_sha256=sha(p / "closure/result.json"),
            initial_unique_source_eligible_poses=counts,
            history=hist,
            best_original_map={str(CELLS[k]): v for k, v in old_best.items()},
            leaders={str(CELLS[i]): list(archive[i].values()) for i in range(3)},
            upstream_accepted={
                str(CELLS[i]): sorted(proven[i].values(), key=lambda v: -v["margin_m"])[
                    :50
                ]
                for i in range(3)
            },
            accepted_unique_counts={str(CELLS[i]): len(proven[i]) for i in range(3)},
            scope="Finite direct search starts from actual native-map-clear poses inside the proved yaw component. Cartesian signed score is the nearest-face spare of a native free sample in the target cube; a negative number measures a miss. Missing returns are not free. A physically and statically admissible write still requires a certified trajectory and original camera clock.",
        )
        save_json(dst / "result.json", summary)
        print(
            gen,
            len(bank),
            [
                (t, old_best[k]["margin_m"] if k in old_best else None, len(proven[k]))
                for k, t in enumerate(CELLS)
            ],
            flush=True,
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6202591)
    p.add_argument("--per-gen", type=int, default=1500)
    p.add_argument("--generations", type=int, default=8)
    a = p.parse_args()
    run(a.workspace, a.seed, a.per_gen, a.generations)
