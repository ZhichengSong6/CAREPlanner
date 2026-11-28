"""Evaluate three measurement-only UNKNOWN policies using frozen native evidence and true URDF solids."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from audit_mount_envelope import replay
from audit_volumetric_unknown import URDF, models, pointer, transforms
from compute_fixed_mount_mask import RobotGeometry, distance
from directional_guards import STUDY
from e2_window_inputs import historical, read, write


CLASSES = (
    "initial_prior",
    "tof_partial",
    "self_swept",
    "known_ground",
    "never_observed",
    "certified_tof_cell",
    "known_occupied",
)
VARIANTS = ("initial_prior_cell", "initial_prior_geom")
MISSING = {"scheme2": (2, 3, 4), "scheme3": (3, 4)}
NF = 5


def kernel():
    src = Path(__file__).with_name("e2_evidence_kernel.cpp")
    base = src.with_name("volumetric_unknown_kernel.cpp")
    name = "e2_" + hashlib.sha256(src.read_bytes() + base.read_bytes()).hexdigest()
    dest = Path(tempfile.gettempdir()) / (name + ".so")
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-march=x86-64",
                    "-std=c++14",
                    "-fPIC",
                    "-shared",
                    "-I/usr/include/eigen3",
                    str(src),
                    "-o",
                    str(temp),
                    "-lccd",
                    "-lz",
                ],
                check=True,
            )
            os.replace(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
    return ct.CDLL(str(dest))


def signature():
    return hashlib.sha256(
        Path(__file__).with_name("e2_evidence_kernel.cpp").read_bytes()
        + Path(__file__).with_name("volumetric_unknown_kernel.cpp").read_bytes()
    ).hexdigest()


def same_link_center_distances(geometry, tf, rows):
    _, kinds, _, sizes = models(geometry)
    extents = []
    for i, kind in enumerate(kinds):
        R = tf[i, :, :3]
        if kind == 0:
            extent = abs(R) @ sizes[i]
        elif kind == 1:
            extent = (
                np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2) * sizes[i, 0]
                + abs(R[:, 2]) * sizes[i, 2]
            )
        else:
            extent = np.repeat(sizes[i, 0], 3)
        extents.append(extent)
    for link in geometry.geometry_by_link:
        selected = [r for r in rows if r["link"] == link]
        if not selected:
            continue
        centers = np.asarray([r["center_xyz"] for r in selected])
        margin = np.minimum.reduce(
            [
                distance(p, (centers - tf[i, :, 3]) @ tf[i, :, :3])
                for i, p in enumerate(geometry.primitives)
                if p["link"] == link
            ]
        )
        bounds = np.maximum.reduce(
            [
                (0.025 + extents[i] - abs(centers - tf[i, :, 3])).min(axis=1)
                for i, p in enumerate(geometry.primitives)
                if p["link"] == link
            ]
        )
        for r, value, limit in zip(selected, margin, bounds):
            ub = max(0.0, min(0.025, float(limit))) * 1000
            # Face-only contact cannot establish penetration. The support function of each
            # URDF solid gives a hard upper even if a numerical surface mesh straddles the face.
            r["body_depth_upper_from_complete_link_aabbs_mm"] = ub
            r["boundary_contact_only"] = bool(ub <= 1e-9)
            for name in VARIANTS:
                if name not in r:
                    continue
                item = r[name]
                item["verified_missing_depth_mm"] = min(
                    ub, item["verified_missing_depth_mm"]
                )
                item["missing_depth_upper_mm"] = min(ub, item["missing_depth_upper_mm"])
                if item["verified_missing_depth_mm"] <= 1e-9:
                    item["verified_missing_depth_mm"] = 0.0
                if item["missing_depth_upper_mm"] <= 1e-9:
                    item["missing_depth_upper_mm"] = 0.0
                item["definite"] = bool(
                    item["missing_volume_cm3"]
                    or item["verified_missing_depth_mm"] > 0.0
                )
                item["possible"] = bool(
                    item["missing_volume_cm3"] or item["missing_depth_upper_mm"] > 0.0
                )
            r["center_signed_distance_m"] = float(value)
            r["minimum_same_link_radius_to_mark_this_center_m"] = float(max(0.0, value))


def refresh_initial(workspace, out, tags):
    geom = RobotGeometry(workspace / STUDY / "612_round3/replay_runtime" / URDF)
    for tag in tags:
        path = out / "initial" / (tag + ".json")
        raw = read(path)
        with np.load(out / "inputs" / (tag + ".npz")) as archive:
            tf = transforms(geom, archive["q0"][None])[0]
        same_link_center_distances(geom, tf, raw["cells"])
        raw["distance_scope"] = (
            "minimum signed distance to any collision primitive on the same moving link"
        )
        write(path, raw)


class Replay:
    def __init__(self, geometry, data, radii, margins, ground=None):
        self.native = kernel()
        self.g = geometry
        self.d = data
        self.links, self.kinds, self.ids, self.sizes = models(geometry)
        self.radii = np.asarray(
            [radii.get(p["link"], 0.0) for p in geometry.primitives], np.float64
        )
        self.margins = np.asarray([margins[k] for k in self.links], np.float64)
        self.ground = np.zeros(replay.N, np.uint8) if ground is None else ground
        self.prior_geom = np.zeros(replay.N * 125, np.uint8)
        self.tracked = [np.zeros(replay.N * 125, np.int64) for _ in range(3)]
        self.past_t = np.r_[data["start"], data["t"]]
        self.past_tf = transforms(geometry, np.row_stack((data["q0"], data["q"])))
        self.native.e2_geom_prior(
            len(self.ids),
            *[
                pointer(a)
                for a in (
                    self.kinds,
                    self.ids,
                    self.sizes,
                    self.past_tf[0],
                    self.radii,
                    self.prior_geom,
                )
            ],
        )

    def latency(self):
        ids = np.unique(
            np.linspace(
                1, len(self.past_t) - 1, min(128, len(self.past_t) - 1), dtype=int
            )
        )
        t = np.ascontiguousarray(self.past_t[ids])
        q = self.d["q"][ids - 1]
        start = time.perf_counter()
        tf = transforms(self.g, q)
        fk_us = (time.perf_counter() - start) * 1e6 / len(ids)
        old = np.ascontiguousarray(
            np.searchsorted(self.past_t, t, side="left"), np.int32
        )
        packets = np.ascontiguousarray(
            np.searchsorted(self.d["packets"], t, side="right"), np.uint16
        )
        out = np.zeros((len(ids), 3, 2))
        rc = self.native.e2_query_timing(
            len(t),
            len(self.ids),
            *[pointer(a) for a in (self.kinds, self.ids, self.sizes, tf, self.past_tf)],
            len(self.past_t),
            *[
                pointer(a)
                for a in (
                    old,
                    t,
                    self.d["prior"],
                    self.d["first_free"],
                    self.d["first_hit"],
                    self.d["rays"],
                    packets,
                    *self.tracked,
                    self.margins,
                    out,
                )
            ],
        )
        if rc:
            raise ValueError("Latency probe failed")
        return dict(
            sample_count=len(ids),
            sampled_ros_ns=t,
            fk_batch_amortized_us=fk_us,
            status_and_us=out,
            method="one C++ gate, initial_prior_cell, early exit on proved unsupported occupancy or surface. 0=clear, 1=proven, 2=unresolved partial cell. Reconstructed models and cached evidence shared between queries. FK measured separately.",
        )

    def collect(self, q, stamp, record_history=False, want_initial=False):
        t0 = time.perf_counter()
        nt = len(q)
        nl = len(self.links)
        args = [self.kinds, self.ids, self.sizes]
        tf = (
            self.past_tf
            if record_history and len(q) == len(self.past_t)
            else transforms(self.g, q)
        )
        old = np.ascontiguousarray(
            np.searchsorted(self.past_t, stamp, side="left"), np.int32
        )
        available = np.ascontiguousarray(
            np.searchsorted(self.d["packets"], stamp, side="right"), np.uint16
        )
        out = np.zeros(
            (nt, nl + 1 + int(replay.SHAPE[2]), 2, len(CLASSES), NF), np.float64
        )
        center = np.zeros((nt, nl, 3, 3))
        height = np.zeros((nl, int(replay.SHAPE[2]), 2, len(CLASSES)))
        initial = np.zeros((nl, replay.N, 2, 3)) if want_initial else None
        arg2 = (
            old,
            stamp,
            self.d["prior"],
            self.prior_geom,
            self.d["first_free"],
            self.d["first_hit"],
            self.d["rays"],
            available,
            self.ground,
            self.radii,
            self.margins,
            *self.tracked,
            out,
            center,
            height,
        )
        rc = self.native.e2_replay(
            nt,
            len(self.ids),
            nl,
            nt if record_history else 0,
            *[pointer(a) for a in args],
            pointer(tf),
            pointer(self.past_tf),
            len(self.past_t),
            *[pointer(a) for a in arg2],
            pointer(initial) if want_initial else None,
        )
        if rc:
            raise ValueError(f"Geometry query failed ({rc})")
        return out, center, height, initial, time.perf_counter() - t0

    def initial(self, missing):
        geom = np.zeros((len(self.links), replay.N), np.uint8)
        sd = np.full(geom.shape, np.inf)
        self.native.e2_initial(
            len(self.ids),
            len(self.links),
            *[
                pointer(a)
                for a in (self.kinds, self.ids, self.sizes, self.past_tf[0], geom, sd)
            ],
        )
        ret = []
        for j, link in enumerate(self.links):
            r = self.radii[np.flatnonzero(self.ids == j)[0]]
            for cell in np.flatnonzero(geom[j]):
                idx = np.unravel_index(cell, tuple(replay.SHAPE))
                row = dict(
                    link=link,
                    coarse_id=int(cell),
                    index=list(idx),
                    center_xyz=replay.COORDS[cell],
                    center_signed_distance_m=sd[j, cell],
                    current_radius_m=r,
                    minimum_same_link_radius_to_mark_this_center_m=max(
                        0.0, sd[j, cell]
                    ),
                    full_box_intersection=True,
                    prior_flag=int(self.d["prior"][cell]),
                    certified_tof_at_start=self.d["first_free"][cell] <= self.past_t[0],
                    hit_at_start=self.d["first_hit"][cell] <= self.past_t[0],
                )
                for v, name in enumerate(VARIANTS):
                    cnt, lo, hi = missing[j, cell, v]
                    row[name] = dict(
                        missing_volume_cm3=cnt,
                        verified_missing_depth_mm=1000 * lo,
                        missing_depth_upper_mm=1000 * hi,
                        definite=bool(cnt or lo > 0),
                        possible=bool(cnt or hi > 0),
                    )
                ret.append(row)
        # A different primitive on the same link can be nearest to the grid center while
        # disjoint from this closed cube. The overlap broad phase cannot price the radius.
        same_link_center_distances(self.g, self.past_tf[0], ret)
        return ret


def option_stats(data, center, entity_links, variant):
    out = {}
    c = center[:, :, 2]
    out["scheme1"] = np.stack([c[:, :, 0], c[:, :, 1], c[:, :, 1]], axis=-1)
    for name, idx in MISSING.items():
        block = data[:, :entity_links, variant][:, :, idx]
        out[name] = np.stack(
            (
                block[:, :, :, 0].sum(axis=2),
                block[:, :, :, 1].max(axis=2),
                block[:, :, :, 2].max(axis=2),
            ),
            axis=-1,
        )
    return out


def first(roll, relative, links):
    definite = (roll[:, :, 0] > 0) | (roll[:, :, 1] > 1e-12)
    possible = definite | (roll[:, :, 2] > 1e-12)

    def get(mask):
        where = np.flatnonzero(mask.any(axis=1))
        if not len(where):
            return None
        i = where[0]
        candidates = np.flatnonzero(mask[i])
        j = candidates[np.argmax(roll[i, candidates, 1])]
        return dict(
            sample=int(i),
            curve_phase_s=float(relative[i]),
            link=links[j],
            depth_mm=float(1000 * roll[i, j, 1]),
            depth_upper_mm=float(1000 * roll[i, j, 2]),
            center_count=int(roll[i, j, 0]),
        )

    return dict(
        first_proven=get(definite),
        first_possible=get(possible),
        worst_proven_depth_mm=1000 * roll[:, :, 1].max(),
        worst_upper_mm=1000 * roll[:, :, 2].max(),
        violating_samples=int(np.sum(np.any(definite, axis=1))),
    )


def run_window(workspace, out, tag):
    p = out / "inputs"
    meta = read(p / (tag + ".json"))
    data = dict(np.load(p / (tag + ".npz")))
    data["start"] = meta["start"]
    if meta["contacts"]:
        raise ValueError(
            "No-contact history must be split around recorded contact events: " + tag
        )
    config = out.parent / "e1/tracking_envelope.json"
    env = read(config)
    if env["schema"] != "care_tracking_envelope_v1":
        raise ValueError("Unrecognized E1 envelope")
    margins = {
        k: max(0.00075, v["tracking_inflation_m"]) for k, v in env["links"].items()
    }
    geom = RobotGeometry(workspace / STUDY / "612_round3/replay_runtime" / URDF)
    if geom.sha != meta["urdf_sha256"]:
        raise ValueError("URDF mismatch")
    eye = Replay(geom, data, meta["prior_link_radius_m"], margins)
    nl = len(eye.links)
    q = np.row_stack((data["q0"], data["q"]))
    result, centers, height, start, duration = eye.collect(q, eye.past_t, True, True)
    starting = eye.initial(start)
    latency = eye.latency()
    folder = out / "measured"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / (tag + ".npz"),
        measured_ros_ns=eye.past_t[1:],
        links=np.array(eye.links),
        classes=np.array(CLASSES),
        variants=np.array(VARIANTS),
        stats=result[1:].astype(np.float32),
        center=centers[1:].astype(np.float32),
        link_height_integral=height,
    )
    write(
        out / "initial" / (tag + ".json"),
        dict(
            tag=tag,
            fields="one row per moving link and exact closed coarse cube intersection at q0. Center radius threshold applies to that link alone.",
            distance_scope="minimum signed distance to any collision primitive on the same moving link",
            cells=starting,
        ),
    )
    del result, centers, start
    curves = meta["curves"]
    sample_t = (
        np.concatenate(
            [np.full(row["count"], row["freeze_ns"], np.int64) for row in curves]
        )
        if curves
        else np.array([], np.int64)
    )
    # Only share truly identical poses with the same map and history cutoff, e.g. terminal holds.
    unique, first_idx, inv = np.unique(
        np.ascontiguousarray(np.column_stack((sample_t, data["cq"])))
        .view("V64")
        .reshape(-1),
        return_index=True,
        return_inverse=True,
    )
    dq = data["cq"][first_idx]
    ts = sample_t[first_idx]
    tic = time.perf_counter()
    if len(dq):
        arrays = [
            eye.collect(
                dq[i : i + 600], np.ascontiguousarray(ts[i : i + 600], np.int64)
            )[:2]
            for i in range(0, len(dq), 600)
        ]
        block = np.concatenate([a[0][:, :nl] for a in arrays])
        center = np.concatenate([a[1] for a in arrays])
        by_variant = {
            name: option_stats(block, center, nl, vi)
            for vi, name in enumerate(VARIANTS)
        }
        for row in curves:
            i = row["offset"]
            n = row["count"]
            sel = inv[i : i + n]
            rel = data["ct"][i : i + n]
            if n:
                row["outcomes"] = {
                    v: {m: first(roll[sel], rel, eye.links) for m, roll in o.items()}
                    for v, o in by_variant.items()
                }
    write(
        out / "curves" / (tag + ".json"),
        dict(
            tag=tag,
            stage=meta["stage"],
            scene=meta["scene"],
            curves=curves,
            measured_frames=len(q) - 1,
            measured_replay_s=duration,
            candidate_replay_s=time.perf_counter() - tic,
            curve_points=len(sample_t),
            unique_curve_points=len(unique),
            input_schema=meta["input_schema"],
            kernel_sha256=signature(),
            latency=latency,
            e1_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            margin_m=margins,
            geometry_sha256=geom.sha,
        ),
    )
    return tag, duration


def run(args):
    return run_window(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tags", nargs="+")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--refresh-initial-distances",
        action="store_true",
        help="Update existing startup distance files without rerunning the trajectory queries",
    )
    args = parser.parse_args()
    root = args.workspace.resolve()
    out = args.output.resolve() if args.output else root / STUDY / "612_round5/e2"
    if args.refresh_initial_distances:
        refresh_initial(
            root,
            out,
            args.tags or sorted(f.stem for f in (out / "initial").glob("*.json")),
        )
        raise SystemExit(0)
    tags = args.tags or historical(root)
    digest = signature()
    jobs = []
    for t in tags:
        dest = out / "curves" / (t + ".json")
        old = read(dest) if dest.is_file() else {}
        if old.get("input_schema") != 2 or old.get("kernel_sha256") != digest:
            jobs.append((root, out, t))
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for task in ex.map(run, jobs):
            print(*task, flush=True)
