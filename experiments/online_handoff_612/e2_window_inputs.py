"""Reconstruct measured poses, source-timed ToF and original issued/rejected curves for E2."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from audit_volumetric_unknown import URDF, first_rays, kernel, raw_rays
from attribute_envelope_evidence import ros_fields
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, load_inputs, read
from unknown_distance_tracking import measured_evidence


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            indent=1,
            default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item(),
        )
        + "\n"
    )


def find_stage(workspace, tag):
    study = workspace / STUDY
    roots = (
        [study / f"612_round5/{s}" for s in ("e4", "e1r", "e1")]
        + [study / f"612_round4/{s}" for s in ("d4", "d2")]
        + [study / "612_round3", study / "612_round2"]
    )
    return next(r for r in roots if (r / "window_scores" / (tag + ".json")).is_file())


def paths(workspace, stage, tag):
    old = workspace / STUDY / "612_round2"
    case, score, audit, body, ledger = load_inputs(workspace, stage, old, tag)
    record = read(case / "baseline/runs" / (tag + ".json"))
    urdf = workspace / STUDY / "612_round3/replay_runtime" / URDF
    (archive,) = list((case / "baseline/fixed/runtime").glob("*live_" + tag + ".zip"))
    return record, score, read(audit), read(body), ledger, RobotGeometry(urdf), archive


def to_10mm(five):
    # The two grids have identical coarse-cell faces. Each 10 mm DDA cell contains 2³ fine cells.
    grouped = five.reshape(-1, 5, 2, 5, 2, 5, 2)
    grouped = np.where(grouped, grouped, np.uint16(65535))
    result = grouped.min(axis=(2, 4, 6))
    result[result == 65535] = 0
    return np.ascontiguousarray(result.reshape(-1))


def interpolate(t, q, v):
    """Return all knots and the deployed parabolic/linear tracker at intervals of at most 10 ms."""
    if len(t) < 1 or np.any(np.diff(t) <= 0) or t[0] < 0:
        raise ValueError("Invalid joint curve time")
    times = [float(t[0])]
    qs = [q[0]]
    for i, h in enumerate(np.diff(t)):
        n = max(1, int(np.ceil(h / 0.010 - 1e-9)))
        u = np.arange(1, n + 1)[:, None] / n
        c = np.zeros(7)
        if (
            v is not None
            and np.max(abs((q[i + 1] - q[i]) - 0.5 * h * (v[i] + v[i + 1]))) <= 1e-9
        ):
            c = h * (v[i] - v[i + 1]) / 8.0
        qs.extend(q[i] + u * (q[i + 1] - q[i]) + 4 * u * (1 - u) * c)
        times.extend(t[i] + u[:, 0] * h)
    return np.asarray(times), np.asarray(qs)


def curve(msg, joint_names):
    idx = [msg.joint_names.index(j) for j in joint_names]
    t = np.asarray([p.time_from_start.to_sec() for p in msg.points])
    q = np.asarray([p.positions for p in msg.points])[:, idx]
    v = (
        np.asarray([p.velocities for p in msg.points])[:, idx]
        if all(len(p.velocities) == len(msg.joint_names) for p in msg.points)
        else None
    )
    return interpolate(t, q, v)


def admission_shapes(archive, joints, start, end, existing, offset):
    """Keep rejected-before-verification proposals and cancelled offers in distinct populations."""
    rows = []
    q_all = []
    phases = []
    with ZipFile(archive) as z:
        events = {}
        for stamp, v in ros_fields(z, "candidate_admission_status"):
            kind = v.get("admission_stage")
            if not start <= stamp <= end or kind not in ("rejected", "cancelled"):
                continue
            raw = int(v["raw_candidate_stamp_ns"])
            if raw in existing:
                continue
            events.setdefault((raw, kind), (stamp, v))
        wanted = {key[0] for key in events}
        shapes = {}
        with z.open("run/raw_candidate_trajectory.csv") as data:
            width = {}
            for line in data:
                if line.startswith(b"%time,"):
                    names = line.decode().rstrip().split(",")
                    fields = [
                        v[len("field.points0.") :]
                        for v in names
                        if v.startswith("field.points0.")
                    ]
                    expected = [
                        base + str(j)
                        for base in ("positions", "velocities", "accelerations")
                        for j in range(7)
                    ] + ["time_from_start"]
                    if fields != expected:
                        width = {}
                        continue
                    width = {
                        k: names.index(k)
                        for k in (
                            "%time",
                            "field.header.stamp",
                            "field.joint_names0",
                            "field.points0.positions0",
                        )
                    }
                    continue
                if not width or not line[:1].isdigit():
                    continue
                r = line.rstrip().split(b",")
                raw = int(r[width["field.header.stamp"]])
                if raw not in wanted:
                    continue
                start_q = width["field.points0.positions0"]
                jidx = width["field.joint_names0"]
                ordered = [r[jidx + k].decode() for k in range(7)]
                if (len(r) - start_q) % 22 or sorted(ordered) != sorted(joints):
                    continue
                matrix = np.asarray(r[start_q:], float).reshape(-1, 22)
                idx = [ordered.index(k) for k in joints]
                t, q = interpolate(
                    matrix[:, -1] * 1e-9, matrix[:, idx], matrix[:, np.asarray(idx) + 7]
                )
                shapes[raw] = (int(r[0]), hashlib.sha256(line).hexdigest(), t, q)
        for (raw, kind), (recv, v) in sorted(events.items()):
            x = dict(
                raw_stamp_ns=raw,
                audit_stamp_ns=int(v.get("audited_trajectory_stamp_ns", 0)),
                execution_stamp_ns=0,
                decision_ns=recv,
                freeze_ns=recv,
                population="raw_admission_rejected"
                if kind == "rejected"
                else "cancelled",
                outcome=kind,
                gate=v.get("reason"),
                offset=offset,
                count=0,
                offer_sha256=v.get("payload_sha256"),
                admission_session=v.get("session"),
                admission_sequence=v.get("sequence"),
            )
            if raw in shapes:
                stamp, digest, t, q = shapes[raw]
                x.update(
                    freeze_ns=stamp,
                    shape_topic="run/raw_candidate_trajectory.csv",
                    shape_receipt_ns=stamp,
                    shape_sha256=digest,
                    count=len(q),
                    duration_s=float(t[-1]),
                )
                q_all.append(q)
                phases.append(t)
                offset += len(q)
            else:
                x["missing"] = (
                    "No uniquely decoded raw trajectory with this exact stamp"
                )
            rows.append(x)
    return rows, q_all, phases


def collect_curves(archive, body, geometry, start, end):
    q_all = []
    rel_all = []
    meta = []
    wire = {}
    full = io.BytesIO()
    with ZipFile(archive) as z:
        events = [
            (t, v)
            for t, v in ros_fields(z, "verification_outcome")
            if start <= t <= end and v.get("result") not in (None, "pending")
        ]
        wanted = {
            int(v[k])
            for _, v in events
            for k in ("audited_trajectory_stamp_ns", "execution_stamp_ns")
            if v.get(k, "0").isdigit() and int(v[k]) > 0
        }
        topics = {
            "/care_planner/final_gcdf/query_trajectory": "gcdf",
            "/care_planner/optimized_trajectory": "audited",
            "/care_planner/committed_trajectory": "signed",
        }
        with open_bag(z.read(body["raw_bag_source"]["archive_member"])) as bag:
            for topic, m, rt in bag.read_messages(topics=list(topics)):
                stamp = m.header.stamp.to_nsec()
                if stamp not in wanted:
                    continue
                typ = topics[topic]
                full.seek(0)
                full.truncate()
                m.serialize(full)
                digest = hashlib.sha256(full.getbuffer()).hexdigest()
                key = typ, stamp
                if key in wire:
                    if wire[key][2] != digest:
                        raise ValueError(
                            "Conflicting trajectory body for same stamp/topic"
                        )
                    continue
                t, q = curve(m, geometry.joints)
                wire[key] = (rt.to_nsec(), topic, digest, t, q)
        # Some final dispositions happen before a GCDF query exists. The envelope of raw SCP
        # proposals is a separate population. Retain the unresolved final shape explicitly.
    seen = set()
    for receipt, v in events:
        raw = int(v.get("raw_candidate_stamp_ns", 0))
        audit = int(v.get("audited_trajectory_stamp_ns", 0))
        execution = int(v.get("execution_stamp_ns", 0))
        safe = v["result"] == "safe" and str(v["committed"]) == "1"
        key = (raw, audit, execution, v["result"], v["committed"])
        if key in seen:
            continue
        seen.add(key)
        choices = (
            [("signed", execution)] if safe else [("audited", audit), ("gcdf", audit)]
        )
        picked = next((wire[c] for c in choices if c in wire), None)
        dispatch = min(
            (wire[c][0] for c in (("gcdf", audit), ("audited", audit)) if c in wire),
            default=receipt,
        )
        row = dict(
            raw_stamp_ns=raw,
            audit_stamp_ns=audit,
            execution_stamp_ns=execution,
            decision_ns=receipt,
            freeze_ns=dispatch,
            outcome=v["result"],
            gate=v.get("failed_gate"),
            population="signed" if safe else "rejected",
            offset=sum(len(q) for q in q_all),
            count=0,
        )
        if picked:
            rt, topic, digest, t, q = picked
            row.update(
                shape_topic=topic,
                shape_receipt_ns=rt,
                shape_sha256=digest,
                count=len(q),
                duration_s=float(t[-1]),
            )
            q_all.append(q)
            rel_all.append(t)
        else:
            row["missing"] = (
                "No recorded final trajectory matches this decision's exact audit/execution stamp."
            )
        meta.append(row)
    extra, qs, phases = admission_shapes(
        archive,
        geometry.joints,
        start,
        end,
        {r["raw_stamp_ns"] for r in meta},
        sum(len(q) for q in q_all),
    )
    meta.extend(extra)
    q_all.extend(qs)
    rel_all.extend(phases)
    return (
        meta,
        np.vstack(q_all) if q_all else np.empty((0, 7)),
        np.concatenate(rel_all) if rel_all else np.array([]),
    )


def prepare(workspace, out, tag, stage=None):
    tick = time.perf_counter()
    stage = Path(stage).resolve() if stage else find_stage(workspace, tag)
    target = out / "inputs"
    target.mkdir(parents=True, exist_ok=True)
    jsonp = target / (tag + ".json")
    npz = target / (tag + ".npz")
    if jsonp.is_file() and npz.is_file():
        prior = read(jsonp)
        if prior.get("input_schema") == 2:
            return tag
        a = workspace / prior["archive"]
        model = RobotGeometry(workspace / STUDY / "612_round3/replay_runtime" / URDF)
        data = dict(np.load(npz))
        extra, qs, phases = admission_shapes(
            a,
            model.joints,
            prior["start"],
            prior["end"],
            {r["raw_stamp_ns"] for r in prior["curves"]},
            len(data["cq"]),
        )
        if extra:
            data["cq"] = np.vstack([data["cq"]] + qs)
            data["ct"] = np.concatenate([data["ct"]] + phases)
            tmp = npz.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **data)
            tmp.replace(npz)
            prior["curves"].extend(extra)
        prior["input_schema"] = 2
        write(jsonp, prior)
        return tag
    record, score, audit, body, ledger, g, zpath = paths(workspace, stage, tag)
    run = record["result"]
    w = run["benchmark_window"]
    begin, end = w["start_ros_ns"], w["end_ros_ns"]
    if (
        not w["valid"]
        or run["archive_sha256"] != audit["archive_sha256"]
        or run["archive_sha256"] != body["archive_sha256"]
        or audit["urdf_sha256"] != g.sha
    ):
        raise ValueError("Archive, URDF or window mismatch: " + tag)
    with ZipFile(zpath) as z:
        ev, t, q, src = measured_evidence(z, body, audit, ledger, g, begin, end)
        if ev.history is not None:
            raise ValueError("Expiring source support requires interval replay")
        rays, ray_ids, pt = raw_rays(z, body)
    source = to_10mm(first_rays(kernel(), rays, ray_ids))
    del rays, ray_ids
    samples = (t >= begin) & (t <= end)
    q0 = q[np.flatnonzero(t <= begin)[-1]]
    curves, x, u = collect_curves(zpath, body, g, begin, end)
    if src["initial_known_occupied_cells"]:
        raise ValueError("Initial OCCUPIED cells require independent encoding")
    with npz.open("wb") as fp:
        np.savez_compressed(
            fp,
            prior=ev.initial.astype(np.uint8),
            first_free=ev.first_free,
            first_hit=ev.first_hit,
            rays=source,
            packets=pt,
            q0=q0,
            t=t[samples],
            q=q[samples],
            cq=x,
            ct=u,
        )
    trajectory = read(score)["timeline"]["trajectories"]
    tracker = [
        dict(
            seq=z["track_seq"],
            stamp=z["exec_ns"],
            accepted_ns=round(z["tracker_accept_ros_s"] * 1e9),
        )
        for z in trajectory
        if z["tracker_accept_ros_s"] is not None
    ]
    write(
        jsonp,
        dict(
            tag=tag,
            input_schema=2,
            stage=str(stage.relative_to(workspace / STUDY)),
            scene=record["configuration"],
            start=begin,
            end=end,
            archive=str(zpath.relative_to(workspace)),
            archive_sha256=run["archive_sha256"],
            bag_sha256=audit["bag_sha256"],
            source=src,
            urdf_sha256=g.sha,
            contacts=run["contact_events"],
            prior_link_radius_m=body["initial_link_clearance_m"],
            qualified_task=run.get("strict_success"),
            curves=curves,
            tracker=tracker,
            preparation_s=time.perf_counter() - tick,
        ),
    )
    return tag


def run(args):
    return prepare(*args)


def historical(workspace):
    with (
        workspace / STUDY / "612_round4/tracking_and_unknown_64_windows.csv"
    ).open() as f:
        return [r["tag"] for r in csv.DictReader(f)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--stage", type=Path)
    p.add_argument("--tags", nargs="+")
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    root = a.workspace.resolve()
    out = a.output.resolve() if a.output else root / STUDY / "612_round5/e2"
    jobs = [(root, out, t, a.stage) for t in (a.tags or historical(root))]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for tag in ex.map(run, jobs):
            print(tag, flush=True)
