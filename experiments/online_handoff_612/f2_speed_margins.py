"""Fit the frozen F2 speed-bin table, without reading its window-disjoint verification cohort."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from directional_guards import STUDY, read
from f2_speed_calibration import (
    ADDED,
    BINS,
    EDGES,
    FACT,
    ee_speed,
    freeze_split,
    group_speed,
    select,
)
from report_e2_policies import save_csv

SCHEMA = "care_tracking_speed_envelope_v1"


def margin_at_state(geometry, artifact, q, dq, base_margin_m=0.0, endpoint=None):
    if (
        artifact["schema"] != SCHEMA
        or tuple(artifact["speed_edges_mps"]) != EDGES
        or artifact["urdf_sha256"] != geometry.sha
    ):
        raise ValueError("Mismatched F2 geometry or speed-bin definition")
    q = np.asarray(q, float)
    dq = np.asarray(dq, float)
    speed = float(ee_speed(geometry, q[None], dq[None], endpoint)[0])
    b = int(group_speed(speed))
    return (
        speed,
        b,
        {
            link: max(base_margin_m, r["margin_m"][b])
            for link, r in artifact["links"].items()
        },
    )


def margin_for_speed_interval(artifact, link, lo_mps, hi_mps, base_margin_m=0.0):
    if not np.isfinite([lo_mps, hi_mps]).all() or lo_mps > hi_mps:
        return max(base_margin_m, artifact["links"][link]["fallback_m"])
    i, j = group_speed(np.maximum(0.0, [lo_mps, hi_mps]))
    return max(base_margin_m, max(artifact["links"][link]["margin_m"][i : j + 1]))


@lru_cache(maxsize=8)
def speed_offset_lengths(model, root, joint_order):
    """Length of each EE-chain offset, grouped by the upstream active rotation count."""
    from urdf_parser_py.urdf import URDF
    from validate_visibility_oracle import find_chain_joints, joint_origin_transform

    chain = find_chain_joints(URDF.from_xml_string(model.read_bytes()), root, "EE_link")
    lengths = np.zeros(len(joint_order) + 1)
    order = []
    for j in chain:
        lengths[len(order)] += np.linalg.norm(joint_origin_transform(j)[:3, 3])
        if j.type != "fixed":
            if j.type not in ("revolute", "continuous"):
                raise ValueError("Unsupported EE joint")
            order.append(j.name)
    if order != list(joint_order):
        raise ValueError("Mismatched EE joint sequence")
    return lengths


def interval_speed_bounds(
    geometry, q0, q1, curvature, h, begin=0.0, end=1.0, endpoint=None
):
    """Native swept-frame speed enclosure for quadratic tracker interpolation. Accepts batches."""
    q0, q1, c = [np.atleast_2d(np.asarray(v, float)) for v in (q0, q1, curvature)]
    h, begin, end = [
        np.broadcast_to(np.asarray(a, float), (len(q0),))[:, None]
        for a in (h, begin, end)
    ]
    if (
        np.any(h <= 0)
        or np.any(begin < -1e-8)
        or np.any(end > 1 + 1e-8)
        or np.any(end < begin)
    ):
        raise ValueError("Invalid swept time interval")
    mid = (begin + end) * 0.5
    delta = q1 - q0
    v0 = (delta + (4.0 - 8.0 * begin) * c) / h
    v1 = (delta + (4.0 - 8.0 * end) * c) / h
    speed = ee_speed(
        geometry,
        q0 + mid * delta + 4.0 * mid * (1 - mid) * c,
        (v0 + v1) * 0.5,
        endpoint,
    )
    vmax = np.maximum(np.abs(v0), np.abs(v1))
    amax = 8.0 * np.abs(c) / h**2
    lengths = speed_offset_lengths(
        geometry.path.with_name("Arm.urdf"), geometry.frame, tuple(geometry.joints)
    )
    accel = (np.cumsum(vmax, axis=1) ** 2 + np.cumsum(amax, axis=1)) @ lengths[1:]
    error = 0.5 * h[:, 0] * (end[:, 0] - begin[:, 0]) * accel
    return np.maximum(0.0, speed - error), speed + error


def interval_margins(
    geometry, artifact, q0, q1, curvature, h, begin=0.0, end=1.0, endpoint=None
):
    """Return [lo,hi] speed arrays and one swept per-link margin array per interval."""
    lo, hi = interval_speed_bounds(geometry, q0, q1, curvature, h, begin, end, endpoint)
    first, last = group_speed(lo), group_speed(hi)
    result = {}
    for link, row in artifact["links"].items():
        bands = np.array(row["margin_m"], float)
        stacked = np.vstack(
            [
                np.where((first <= j) & (last >= j), v, -np.inf)
                for j, v in enumerate(bands)
            ]
        )
        result[link] = stacked.max(axis=0)
    return lo, hi, result


def read_set(out, ids):
    data = {}
    for tag in ids:
        receipt = read(out / "receipts" / (tag + ".json"))
        f = out / "frames" / (tag + ".npz")
        if receipt["frames_sha256"] != sha(f):
            raise ValueError("Changed preset tracking frames " + tag)
        with np.load(f) as n:
            data[tag] = {k: n[k] for k in n.files}
        data[tag]["links"] = receipt["links"]
    return data


def maxima(data):
    links = next(iter(data.values()))["links"]
    nb = len(BINS)
    upper = np.full((nb, len(links)), -np.inf)
    lower = np.full_like(upper, -np.inf)
    n = np.zeros(nb, int)
    nr = n.copy()
    nm = n.copy()
    windows = [set() for _ in BINS]
    witness = {}
    scope_samples = defaultdict(list)
    for tag, d in data.items():
        if d["links"] != links:
            raise ValueError("Mismatched material-point columns")
        ref = group_speed(d["reference_mps"])
        act = group_speed(d["measured_mps"])
        for b in range(nb):
            rb = ref == b
            mb = act == b
            keep = rb | mb
            nr[b] += rb.sum()
            nm[b] += mb.sum()
            n[b] += keep.sum()
            if not keep.any():
                continue
            windows[b].add(tag)
            idx = np.flatnonzero(keep)
            high = d["upper_m"][idx]
            lo = d["lower_m"][idx]
            maxidx = high.argmax(axis=0)
            for lnk, name in enumerate(links):
                a = maxidx[lnk]
                v = high[a, lnk]
                if v > upper[b, lnk]:
                    f = idx[a]
                    witness[b, name] = dict(
                        tag=tag,
                        ros_ns=int(d["t_ns"][f]),
                        upper_m=float(v),
                        lower_m=float(lo[a, lnk]),
                        reference_mps=float(d["reference_mps"][f]),
                        measured_mps=float(d["measured_mps"][f]),
                    )
                    upper[b, lnk] = v
            lower[b] = np.maximum(lower[b], lo.max(axis=0))
            scope_samples[b].append(high)
    return dict(
        count=n,
        ref=nr,
        measured=nm,
        window_count=[len(w) for w in windows],
        upper=upper,
        lower=lower,
        witness=witness,
        samples=scope_samples,
        links=links,
    )


def calibrated(train_upper, cal_upper):
    if not np.isfinite(train_upper):
        return None
    margin = FACT * train_upper + ADDED
    if np.isfinite(cal_upper) and cal_upper > margin:
        # Predeclared calibration rule: preserve the 20% allowance against a calibration overrun.
        margin = FACT * cal_upper + ADDED
    alpha = (margin - ADDED) / train_upper if train_upper > 0 else None
    return float(margin), float(alpha) if alpha is not None else None


def fitted(train, cal, old):
    out = {}
    table = []
    for j, link in enumerate(train["links"]):
        preliminary = [
            calibrated(train["upper"][b, j], cal["upper"][b, j])
            for b in range(len(BINS))
        ]
        global_max = max(
            [q[0] for q in preliminary if q is not None]
            + [FACT * max(0.0, float(np.max(cal["upper"][:, j]))) + ADDED]
        )
        missing = max(global_max, old["links"][link]["tracking_inflation_m"])
        margins = [v[0] if v is not None else missing for v in preliminary]
        out[link] = dict(
            margin_m=margins,
            fallback_m=max(missing, max(margins)),
            training_factor=[v[1] if v else None for v in preliminary],
            support=[
                "trained" if v else "pooled_all_speeds_missing_training_bin"
                for v in preliminary
            ],
        )
        for b, name in enumerate(BINS):
            dt = train["samples"][b]
            dc = cal["samples"][b]
            mt = train["upper"][b, j]
            mc = cal["upper"][b, j]
            table.append(
                dict(
                    link=link,
                    bin=name,
                    train_unique_frames=int(train["count"][b]),
                    train_ref_frames=int(train["ref"][b]),
                    train_measured_frames=int(train["measured"][b]),
                    train_windows=train["window_count"][b],
                    calibration_unique_frames=int(cal["count"][b]),
                    calibration_windows=cal["window_count"][b],
                    max_train_upper_m=float(mt) if np.isfinite(mt) else None,
                    max_calibration_upper_m=float(mc) if np.isfinite(mc) else None,
                    train_p999_m=float(np.percentile(np.concatenate(dt)[:, j], 99.9))
                    if dt
                    else None,
                    calibration_p999_m=float(
                        np.percentile(np.concatenate(dc)[:, j], 99.9)
                    )
                    if dc
                    else None,
                    started_factor=FACT,
                    final_factor=out[link]["training_factor"][b],
                    final_margin_m=margins[b],
                    calibration_increased=bool(
                        np.isfinite(mt) and np.isfinite(mc) and mc > FACT * mt + ADDED
                    ),
                    fallback=out[link]["support"][b],
                    train_witness=train["witness"].get((b, link)),
                    calibration_witness=cal["witness"].get((b, link)),
                )
            )
    return out, table


def evaluate(data, artifact):
    rows = []
    transitions = []
    n = 0
    for tag, d in sorted(data.items()):
        assert d["links"] == list(artifact["links"])
        t = d["t_ns"]
        n += len(t)
        u = d["upper_m"]
        lo = d["lower_m"]
        binding = np.array([x["margin_m"] for x in artifact["links"].values()]).T
        modes = {src: group_speed(d[src + "_mps"]) for src in ("reference", "measured")}

        def row(label, limits, select=None):
            inner = np.ones(len(t), bool) if select is None else select
            if not inner.any():
                return
            upper = u[inner] - limits[inner]
            confirmed = lo[inner] - limits[inner]
            a, b = np.unravel_index(np.argmax(upper), upper.shape)
            pos = np.flatnonzero(inner)[a]
            rows.append(
                dict(
                    tag=tag,
                    velocity_source=label,
                    samples=int(inner.sum()),
                    links=len(d["links"]),
                    confirmed_frames=int((confirmed > 1e-12).any(axis=1).sum()),
                    possible_frames=int((upper > 1e-12).any(axis=1).sum()),
                    confirmed_link_samples=int((confirmed > 1e-12).sum()),
                    upper_only_link_samples=int(
                        ((upper > 1e-12) & (confirmed <= 1e-12)).sum()
                    ),
                    worst_signed_excess_m=float(upper.max()),
                    worst_confirmed_signed_excess_m=float(confirmed.max()),
                    witness_t_ns=int(t[pos]),
                    witness_link=d["links"][b],
                    witness_upper_m=float(u[pos, b]),
                    witness_lower_m=float(lo[pos, b]),
                    witness_reference_mps=float(d["reference_mps"][pos]),
                    witness_measured_mps=float(d["measured_mps"][pos]),
                    witness_used_limit_m=float(limits[pos, b]),
                )
            )

        for src, b in modes.items():
            lim = binding[b]
            row(src, lim)
            static = b == 0
            last_moving = np.maximum.accumulate(
                np.where(~static, t, np.iinfo(np.int64).min // 2)
            )
            for label, mask in (
                ("stationary_all", static),
                (
                    "stationary_within_100ms_of_moving",
                    static & (t - last_moving <= 100000000),
                ),
                ("stationary_after_100ms", static & (t - last_moving > 100000000)),
            ):
                if mask.any():
                    for j, name in enumerate(d["links"]):
                        ids = np.flatnonzero(mask)
                        k = ids[np.argmax(u[ids, j])]
                        transitions.append(
                            dict(
                                tag=tag,
                                source=src,
                                scope=label,
                                link=name,
                                frames=int(mask.sum()),
                                max_upper_m=float(u[k, j]),
                                ros_ns=int(t[k]),
                                max_joint_speed_rad_s=float(
                                    d[src + "_max_joint_rad_s"][k]
                                ),
                            )
                        )
        row(
            "either_bound_unique_frames",
            np.minimum(binding[modes["reference"]], binding[modes["measured"]]),
        )
    complete = [r for r in rows if r["velocity_source"] == "either_bound_unique_frames"]
    return (
        dict(
            samples=n,
            windows=len(data),
            confirmed_overruns=sum(r["confirmed_frames"] for r in complete),
            possible_overruns=sum(r["possible_frames"] for r in complete),
            bound_only_overrun_frames=sum(
                r["possible_frames"] - r["confirmed_frames"] for r in complete
            ),
            worst_signed_excess_m=max(r["worst_signed_excess_m"] for r in complete),
        ),
        rows,
        transitions,
    )


def freeze(root, out):
    ids, _ = freeze_split(root, out)
    tr, ca = (
        [t for t, r in ids.items() if r["role"] == role]
        for role in ("train", "calibration")
    )
    if (out / "holdout_report.json").exists():
        raise ValueError(
            "A validation result already exists. Keep the original frozen artifact."
        )
    if (out / "tracking_speed_envelope.json").exists():
        raise ValueError("A frozen F2 model already exists")
    train = read_set(out, tr)
    cal = read_set(out, ca)
    a = maxima(train)
    b = maxima(cal)
    old = read(root / STUDY / "612_round5/e1/tracking_envelope.json")
    fz, table = fitted(a, b, old)
    receipt = read(out / "receipts" / (tr[0] + ".json"))
    result = dict(
        schema=SCHEMA,
        units="m",
        root_frame="base_link",
        endpoint_frame="EE_link",
        speed_metric="norm_2 of translational geometric J(q) times qdot",
        speed_unit="m/s",
        speed_edges_mps=list(EDGES),
        speed_bins=list(BINS),
        edge_rule="speed <= upper edge. Exact boundary belongs to slower bin",
        urdf_sha256=receipt["urdf_sha256"],
        endpoint_urdf_sha256=receipt["endpoint_urdf_sha256"],
        initial_factor=FACT,
        additive_m=ADDED,
        window_split_sha256=sha(out / "window_split.json"),
        links=fz,
        holdout_used_in_fit=False,
        train_windows=sorted(tr),
        calibration_windows=sorted(ca),
        calibration_rule="1.2 * training maximum + 1 mm. If exceeded on calibration, reset the limit to 1.2 * calibration maximum + 1 mm; no holdout inputs.",
        observations="Same material point errors. Each timestamp is assigned to both its issued-reference and last delivered measured speed bins, once per distinct bin. Wrist rotations and residuals during hold are retained.",
        fallback="Empty training bins and unavailable speeds use a per-link upper envelope across fitted bins, calibration maxima and the previous frozen global E1 margin.",
    )
    summary, win, stationary = evaluate(cal, result)
    if summary["possible_overruns"]:
        raise ValueError("Calibration observations exceed artifact")
    path = out / "tracking_speed_envelope.json"
    save_json(path, result)
    save_json(
        out / "frozen_receipt.json",
        dict(
            sha256=sha(path),
            visible_before_validation=sorted(train) + sorted(cal),
            holdout_phase="not yet read",
            fit_utc_wall_ns=time.time_ns(),
        ),
    )
    save_csv(out / "training_calibration_bins.csv", table)
    for role, data in (("train", train), ("calibration", cal)):
        s, rows, transition = evaluate(data, result)
        save_json(out / (role + "_report.json"), s)
        save_csv(out / (role + "_by_window.csv"), rows)
        save_csv(out / (role + "_stationary.csv"), transition)
    print(
        "frozen",
        sha(path),
        {k: round(v["margin_m"][0] * 1000, 3) for k, v in result["links"].items()},
        flush=True,
    )


def validate(root, out, workers):
    path = out / "tracking_speed_envelope.json"
    h = read(out / "frozen_receipt.json")
    if sha(path) != h["sha256"]:
        raise ValueError("Frozen margins changed after preregistration")
    ids = select(root, out, ("holdout",), workers)
    data = read_set(out, ids)
    art = read(path)
    summary, rows, stationary = evaluate(data, art)
    summary.update(
        schema="care_tracking_speed_holdout_v1",
        holdout_tags=sorted(ids),
        artifact_sha256=sha(path),
        independent_of_fit=True,
    )
    save_json(out / "holdout_report.json", summary)
    save_csv(out / "holdout_by_window.csv", rows)
    save_csv(out / "holdout_stationary.csv", stationary)
    print(
        "holdout",
        summary["confirmed_overruns"],
        summary["possible_overruns"],
        summary["samples"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", choices=["freeze", "holdout"], required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    root = a.workspace.resolve()
    out = root / STUDY / "612_round6/f2"
    if a.stage == "freeze":
        freeze(root, out)
    else:
        validate(root, out, a.workers)
