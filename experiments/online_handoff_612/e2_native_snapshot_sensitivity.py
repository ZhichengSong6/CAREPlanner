"""Repeat counterfactual curve queries at the final auditor's retained, identity-matched map stamp."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
import gzip
import json
import hashlib
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from attribute_envelope_evidence import ros_fields
from audit_mount_envelope import replay
from audit_volumetric_unknown import URDF
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, load_inputs, read
from e2_evidence_replay import Replay, VARIANTS, first, option_stats, signature
from e2_window_inputs import write
from report_e2_policies import POLICIES, cohort, digest, real_scene, save_csv


def map_path(root, stage, tag, record):
    name = "._trajectory_vbc_selector_node.jsonl"
    live = Path(record["actual_environment"]["CARE_AUDIT_MAP_EVIDENCE"] + name)
    cases = [
        stage / "map_receipts" / (tag + name + ".gz"),
        stage / "window_inputs" / tag / "receipts" / ("map.jsonl" + name + ".gz"),
        root / STUDY / "612_round5/e2/native_snapshots/receipts" / (tag + ".jsonl.gz"),
        live,
        live.with_suffix(".jsonl.gz"),
    ]
    return next((f for f in cases if f.is_file()), None)


def verify_bundle(receipt, summary_sequences, map_row):
    if not receipt:
        return "original_final_verdict_unavailable"
    evidence = receipt.get("vbc_evidence")
    if not evidence:
        return "no_vbc_in_original_decision"
    try:
        seq = json.loads(evidence).get("bundle_seq")
    except (ValueError, TypeError):
        seq = None
    if not seq:
        return "no_vbc_in_original_decision"
    if not summary_sequences:
        return "no_summary_for_audit_id"
    if seq != summary_sequences[0]:
        return "winning_bundle_is_not_retained_first_query"
    if map_row is None:
        return "first_native_map_row_unavailable"
    if map_row.get("truncated"):
        return "truncated_map_reply"
    return "original_native_snapshot"


def native_disposition(z, curves, f, begin, end):
    verdicts = {
        (
            int(r["raw_candidate_stamp_ns"]),
            int(r["audited_trajectory_stamp_ns"]),
            int(r["execution_stamp_ns"]),
        ): r
        for t, r in ros_fields(z, "verification_outcome")
        if begin <= t <= end
    }
    summaries = defaultdict(list)
    for t, r in ros_fields(z, "candidate_vbc_summary"):
        summaries[int(r["trajectory_stamp_ns"])].append(
            json.loads(r["vbc_evidence"])["bundle_seq"]
        )
    if f is None:
        saved = {}
    else:
        with gzip.open(f, "rt") if f.suffix == ".gz" else f.open() as fh:
            saved = {}
            for m in map(json.loads, fh):
                k = int(m["trajectory_stamp_ns"])
                if k in saved:
                    raise ValueError("Duplicate map row for the same first query")
                saved[k] = m
    out = []
    for c in curves:
        au = c["audit_stamp_ns"]
        key = c["raw_stamp_ns"], au, c["execution_stamp_ns"]
        nt = saved.get(au)
        kind = verify_bundle(verdicts.get(key), summaries.get(au), nt)
        if c["population"] in ("raw_admission_rejected", "cancelled"):
            kind = "no_final_audit"
        out.append((kind, nt if kind == "original_native_snapshot" else None))
    return out


def native_equal(data, snapshot):
    a = np.asarray(snapshot["points"])
    if not a.size:
        return {
            "compared": 0,
            "unsupported_state_disagreement": 0,
            "occupancy_disagreement": 0,
            "off_grid": 0,
        }
    ids = replay.indices(a[:, :3])
    t = int(snapshot["map_stamp_ns"])
    inside = a[:, 5] > 0.5
    # Points supplied by the native selector are exact lattice centers.
    if np.any(abs(replay.COORDS[ids[inside]] - a[inside, :3]) > 0.0001):
        raise ValueError("Native point does not map to this lattice")
    observed = (
        (data["prior"][ids] != 0)
        | (data["first_free"][ids] <= t)
        | (data["first_hit"][ids] <= t)
    )
    wire = (a[:, 3] > 0.5) | (a[:, 4] > 0.5) | (a[:, 6] > 0.5)
    return dict(
        compared=int(inside.sum()),
        unsupported_state_disagreement=int((inside & (wire != observed)).sum()),
        occupancy_disagreement=int(
            (inside & ((data["first_hit"][ids] <= t) != (a[:, 6] > 0.5))).sum()
        ),
        off_grid=int((~inside).sum()),
    )


def evidence_epoch(positions, packets, stamps):
    return np.column_stack(
        (
            np.searchsorted(positions, stamps, side="left"),
            np.searchsorted(packets, stamps, side="right"),
        )
    )


def get_study(root, out, tag):
    meta = read(out / "inputs" / (tag + ".json"))
    stage = root / STUDY / meta["stage"]
    case, *_ = load_inputs(root, stage, root / STUDY / "612_round2", tag)
    record = read(case / "baseline/runs" / (tag + ".json"))
    mp = map_path(root, stage, tag, record)
    orig = read(out / "curves" / (tag + ".json"))
    if orig.get("kernel_sha256") != signature() or orig.get("input_schema") != 2:
        raise ValueError("Frozen E2 comparison not ready: " + tag)
    data = dict(np.load(out / "inputs" / (tag + ".npz")))
    data["start"] = meta["start"]
    controls = orig["curves"]
    with ZipFile(root / meta["archive"]) as z:
        receipts = native_disposition(z, controls, mp, meta["start"], meta["end"])
    geom = RobotGeometry(root / STUDY / "612_round3/replay_runtime" / URDF)
    rows = []
    need = []
    checks = Counter()
    time = np.r_[data["start"], data["t"]]
    for c, (kind, receipt) in zip(controls, receipts):
        row = dict(
            population=c["population"],
            raw_stamp_ns=c["raw_stamp_ns"],
            audit_stamp_ns=c["audit_stamp_ns"],
            execution_stamp_ns=c["execution_stamp_ns"],
            dispatch_ns=c["freeze_ns"],
            snapshot=kind,
        )
        if receipt:
            stamp = int(receipt["map_stamp_ns"])
            check = native_equal(data, receipt)
            checks.update(check)
            row.update(
                map_stamp_ns=stamp,
                map_instance=receipt["instance"],
                map_revision=receipt["revision"],
                native_subset_crosscheck=check,
                map_delta_ms=(stamp - c["freeze_ns"]) / 1e6,
            )
            epochs = evidence_epoch(time, data["packets"], [stamp, c["freeze_ns"]])
            different = np.any(epochs[0] != epochs[1])
            row["evidence_changed_by_stamp"] = bool(different)
            if different and c["count"]:
                need.append((len(rows), c))
            elif c["count"]:
                row["snapshot_outcomes"] = c["outcomes"]
        rows.append(row)
    if need:
        eye = Replay(geom, data, meta["prior_link_radius_m"], orig["margin_m"])
        # Chunks would erase the identity of the earliest measured sample within a chunk.
        # Build the complete evidence history once, then give every candidate a read-only cutoff.
        measured = eye.collect(np.row_stack((data["q0"], data["q"])), eye.past_t, True)
        del measured
        q = []
        ns = []
        offsets = []
        n = 0
        for i, c in need:
            a = c["offset"]
            b = a + c["count"]
            offsets.append((n, n + c["count"]))
            q.append(data["cq"][a:b])
            ns.append(np.full(c["count"], rows[i]["map_stamp_ns"], np.int64))
            n += c["count"]
        q = np.vstack(q)
        ns = np.concatenate(ns)
        _, selected, back = np.unique(
            np.ascontiguousarray(np.column_stack((ns, q))).view("V64").reshape(-1),
            return_index=True,
            return_inverse=True,
        )
        q = q[selected]
        ns = ns[selected]
        regimes = {v: {s: [] for s in POLICIES} for v in VARIANTS}
        for si in range(0, len(q), 600):
            d, c, *_ = eye.collect(
                q[si : si + 600], np.ascontiguousarray(ns[si : si + 600])
            )
            for vi, v in enumerate(VARIANTS):
                for s, a in option_stats(d, c, len(eye.links), vi).items():
                    regimes[v][s].append(a)
        regimes = {
            v: {s: np.concatenate(blocks) for s, blocks in variants.items()}
            for v, variants in regimes.items()
        }
        for (i, c), (a, b) in zip(need, offsets):
            rel = data["ct"][c["offset"] : c["offset"] + c["count"]]
            rows[i]["snapshot_outcomes"] = {
                v: {s: first(arr[back[a:b]], rel, eye.links) for s, arr in vals.items()}
                for v, vals in regimes.items()
            }
    for c, r in zip(controls, rows):
        if "snapshot_outcomes" in r:
            r["differences"] = {}
            for v in VARIANTS:
                r["differences"][v] = {}
                for p in POLICIES:
                    a = c["outcomes"][v][p]
                    b = r["snapshot_outcomes"][v][p]

                    def verdict(q):
                        return (
                            "reject"
                            if q["first_proven"] is not None
                            else (
                                "unresolved"
                                if q["first_possible"] is not None
                                else "clear"
                            )
                        )

                    av, bv = verdict(a), verdict(b)
                    r["differences"][v][p] = dict(
                        dispatch=av,
                        snapshot=bv,
                        verdict_changed=av != bv,
                        first_phase_changed=(a["first_proven"] or {}).get(
                            "curve_phase_s"
                        )
                        != (b["first_proven"] or {}).get("curve_phase_s"),
                    )
    dest = out / "native_snapshots" / (tag + ".json")
    write(
        dest,
        dict(
            tag=tag,
            cohort=cohort(tag),
            scene=real_scene(meta),
            rows=rows,
            counts=Counter(x["snapshot"] for x in rows),
            crosscheck=dict(checks),
            matched_with_another_evidence_epoch=len(need),
            comparison_scope="Native final audit bundle matched to first retained map snapshot. Complete grid reconstructed causally from the archived raw source; queried native cells independently compared before counting. Sweeps and rays frozen at the same native snapshot clock.",
            native_map_source=str(mp.relative_to(root))
            if mp is not None and root in mp.parents
            else str(mp),
            map_receipt_file_sha256=digest(mp) if mp else None,
            kernel_sha256=signature(),
        ),
    )
    return tag


def retain_receipt(root, output, record):
    """Keep any map only available in the temporary runtime independently replayable."""
    value = record.get("native_map_source")
    if not value or value in ("None", ""):
        return
    path = root / value
    if root / ".runtime_tmp" not in path.parents:
        return
    dst = output / "native_snapshots/receipts" / (record["tag"] + ".jsonl.gz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file():
        if digest(path) != record["map_receipt_file_sha256"]:
            raise ValueError("Native selector reply changed before archival")
        payload = (
            gzip.decompress(path.read_bytes())
            if path.suffix == ".gz"
            else path.read_bytes()
        )
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
            with gzip.GzipFile(
                filename="", mode="wb", compresslevel=6, mtime=0, fileobj=f
            ) as z:
                z.write(payload)
            temp = f.name
        os.replace(temp, dst)
    packed = dst.read_bytes()
    if (
        path.suffix != ".gz"
        and hashlib.sha256(gzip.decompress(packed)).hexdigest()
        != record["map_receipt_file_sha256"]
    ):
        raise ValueError(
            "Persistent copy does not match the originally read live source"
        )
    record["retained_native_map"] = str(dst.relative_to(root))
    record["retained_map_sha256"] = hashlib.sha256(packed).hexdigest()


def refresh(root, out, tags, jobs):
    with ProcessPoolExecutor(max_workers=jobs) as p:
        for t in p.map(
            task,
            [
                (root, out, t)
                for t in tags
                if not (out / "native_snapshots" / (t + ".json")).is_file()
            ],
        ):
            print(t, flush=True)
    rows = []
    sources = []
    for f in sorted((out / "native_snapshots").glob("*.json")):
        rec = read(f)
        if not rec.get("retained_native_map"):
            retain_receipt(root, out, rec)
            if rec.get("retained_native_map"):
                write(f, rec)
        sources.append(
            dict(
                tag=rec["tag"],
                cohort=rec["cohort"],
                scene=rec["scene"],
                **rec["crosscheck"],
            )
        )
        for v in VARIANTS:
            for s in POLICIES:
                for pop in (
                    "signed",
                    "rejected",
                    "raw_admission_rejected",
                    "cancelled",
                ):
                    allr = [r for r in rec["rows"] if r["population"] == pop]
                    used = [r for r in allr if "differences" in r]
                    state = [r["differences"][v][s] for r in used]
                    ds = [r["map_delta_ms"] for r in used]
                    rows.append(
                        dict(
                            tag=rec["tag"],
                            cohort=rec["cohort"],
                            scene=rec["scene"],
                            variant=v,
                            policy=s,
                            population=pop,
                            total=len(allr),
                            map_matched=len(used),
                            dispatch_rejected=sum(
                                a["dispatch"] == "reject" for a in state
                            ),
                            snapshot_rejected=sum(
                                a["snapshot"] == "reject" for a in state
                            ),
                            verdict_changed=sum(a["verdict_changed"] for a in state),
                            first_phase_changed=sum(
                                a["first_phase_changed"] for a in state
                            ),
                            native_sampled_snapshot_p50_minus_dispatch_ms=float(
                                np.median(ds)
                            )
                            if ds
                            else None,
                            native_sampled_snapshot_min_minus_dispatch_ms=min(ds)
                            if ds
                            else None,
                            native_sampled_snapshot_max_minus_dispatch_ms=max(ds)
                            if ds
                            else None,
                        )
                    )
    save_csv(out / "native_snapshot_sensitivity.csv", rows)
    save_csv(out / "native_snapshot_map_state_checks.csv", sources)
    lines = [
        "# 原生 VBC 快照与原曲线送审时钟",
        "",
        f"已核对 {len(sources)} 窗。每条轨迹都用实际的审核编号及终审采纳的 bundle_seq 匹配保留下来的第一次查询。可比部分共逐个交叉检查 {sum(r.get('compared', 0) for r in sources):,} 个原生查询返回格，整格是否已知有 {sum(r.get('unsupported_state_disagreement', 0) for r in sources):,} 处差异，占据状态有 {sum(r.get('occupancy_disagreement', 0) for r in sources):,} 处差异。其余地图格使用同窗的整张初始快照及截至该时刻的原始 ToF。",
        "",
        "| 阶段 | 原始判决 | 原始数量 | 能关联原生图 | 方案 1 结论变化 | 方案 2 结论变化 | 方案 3 结论变化 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for g in sorted(set(r["cohort"] for r in rows)):
        for pop in ("signed", "rejected", "raw_admission_rejected", "cancelled"):
            selected = [
                r
                for r in rows
                if r["cohort"] == g
                and r["population"] == pop
                and r["variant"] == VARIANTS[0]
            ]
            by = {k: [r for r in selected if r["policy"] == k] for k in POLICIES}
            if not any(r["total"] for r in by["scheme1"]):
                continue
            xs = [
                g,
                pop,
                sum(r["total"] for r in by["scheme1"]),
                sum(r["map_matched"] for r in by["scheme1"]),
            ]
            xs.extend(sum(r["verdict_changed"] for r in by[k]) for k in POLICIES)
            lines.append("| " + " | ".join(map(str, xs)) + " |")
    lines += [
        "",
        "早于精确 VBC 就被 GCDF 拒绝，或在准入前被拒和被取消，都可能没有对应的精确 VBC 地图。各自分母单列。给一条假设拒绝轨迹补配另一轮地图会污染比较。每条轨迹保存原始发送戳、原生实例/版本/地图戳、两时刻的首个违规相位及最大穿入。采样中仅有上界时保留为未定。[逐窗、逐方案的结果](native_snapshot_sensitivity.csv) · [逐格交叉核对计数](native_snapshot_map_state_checks.csv)",
    ]
    (out / "native_snapshot_note.md").write_text("\n".join(lines) + "\n")


def task(args):
    return get_study(*args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    root = args.workspace.resolve()
    refresh(root, root / STUDY / "612_round5/e2", args.tags, args.jobs)
