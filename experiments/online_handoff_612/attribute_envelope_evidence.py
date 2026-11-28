"""Bind sampled 10 mm envelope entries to the exact signed VBC query and map receipt."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from signed_path_clearance import SignedGeometry

ORIGINALS = ("full48_sensing_arrival_611_matched", "empty014v611")
ORIGIN = np.array([-0.95, -0.95, 0.0])
RESOLUTION = 0.05
SWITCH = "CARE_ENVELOPE_ATTRIBUTION"
ACCEPT = re.compile(
    r"accepted committed trajectory seq=(\d+) execution_stamp_ns=(\d+)\b"
)
DUAL_CLOCK = re.compile(r"\[\d+\.\d+,\s*(\d+\.\d+)\]:")
ROSOUT_CLOCK = re.compile(r"^(\d+\.\d+)\s")


def cell_index(point):
    return tuple(
        np.floor((np.asarray(point) - ORIGIN) / RESOLUTION + 0.5).astype(int).tolist()
    )


def ros_fields(archive, name):
    with archive.open("run/" + name + ".csv") as source:
        for line in source:
            if line[:1].isdigit():
                ns, text = line.decode().rstrip().split(",", 1)
                yield (
                    int(ns),
                    dict(piece.split("=", 1) for piece in text.split() if "=" in piece),
                )


def map_state(point):
    if point is None:
        return "not_queried"
    if not point[5]:
        return "outside_map"
    if point[6] > 0.5:
        return "OCCUPIED"
    if point[3] > 0.5 or point[4] > 0.5:
        return "known_free"
    return "UNKNOWN"


def successful_sweep(point, summary, snapshot):
    """An UNKNOWN in the broad phase is outside the contract only with a complete exclusion proof."""
    if point is None:
        return "outside_query_set"
    if map_state(point) != "UNKNOWN":
        return "queried_" + map_state(point)
    unknown = [p for p in snapshot["points"] if map_state(p) == "UNKNOWN"]
    floor = float(summary["swept_volume_margin_m"])
    if (
        all(p[5] and p[6] <= 0.5 for p in snapshot["points"])
        and int(summary["candidate_count"]) == 0
        and int(summary["shell_recovery_count"]) == 0
        and len(unknown)
        == int(summary["sweep_refinement_checks"])
        == int(summary["sweep_refinement_excluded"])
        and all(p[9] > floor + 1e-12 for p in unknown)
    ):
        return "continuous_sweep_proved_outside"
    return "unknown_with_unresolved_support"


def read_map_file(receipt, node, output):
    base = receipt["actual_environment"]["CARE_AUDIT_MAP_EVIDENCE"]
    stored = Path(base + "." + node + ".jsonl")
    if not stored.exists():
        stored = stored.with_suffix(stored.suffix + ".gz")
    if not stored.is_file():
        stored = output / "map_receipts" / (receipt["tag"] + "." + node + ".jsonl.gz")
    open_stream = gzip.open if stored.suffix == ".gz" else open
    with open_stream(stored, "rb") as stream:
        raw = stream.read()
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(row.get("truncated") for row in rows):
        raise ValueError("Some VBC map replies were truncated")
    by_stamp = {int(row["trajectory_stamp_ns"]): row for row in rows}
    if len(by_stamp) != len(rows):
        raise ValueError("Duplicate first-query identity")
    directory = output / "map_receipts"
    directory.mkdir(parents=True, exist_ok=True)
    copy = directory / (receipt["tag"] + "." + node + ".jsonl.gz")
    if stored.resolve() != copy.resolve():
        with gzip.GzipFile(filename=str(copy), mode="wb", mtime=0) as destination:
            destination.write(raw)
    return by_stamp, dict(
        source=str(stored),
        raw_sha256=hashlib.sha256(raw).hexdigest(),
        records=len(rows),
    )


def signed_queries(archive, replies):
    summaries = defaultdict(list)
    for stamp, row in ros_fields(archive, "candidate_vbc_summary"):
        evidence = json.loads(row["vbc_evidence"])
        summaries[int(row["trajectory_stamp_ns"])].append(
            (int(evidence["bundle_seq"]), stamp, row)
        )
    signed = {}
    for verdict_ns, verdict in ros_fields(archive, "verification_outcome"):
        if verdict["committed"] != "1":
            continue
        audit = int(verdict["audited_trajectory_stamp_ns"])
        seq = int(json.loads(verdict["vbc_evidence"])["bundle_seq"])
        first_seq, sample_ns, s = summaries[audit][0]
        if first_seq != seq:
            raise ValueError(
                f"Only first map query was recorded but bundle {seq} was used for {audit}"
            )
        snapshot = replies[audit]
        if (
            len(snapshot["points"]) != int(s["swept_voxel_query_count"])
            or s["has_violation"] != "0"
            or s["geometry_backend"] != "primitive"
            or float(s["voxel_support_radius_m"]) != 0.0
        ):
            raise ValueError("Signed geometry or map provenance mismatch")
        by_cell = {cell_index(p[:3]): p for p in snapshot["points"]}
        if len(by_cell) != len(snapshot["points"]):
            raise ValueError("Duplicate queried grid index")
        signed[int(verdict["execution_stamp_ns"])] = (
            audit,
            seq,
            verdict_ns,
            sample_ns,
            s,
            snapshot,
            by_cell,
        )
    return signed


def trajectory_knots(archive, name):
    result = {}
    names = [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "wrist_joint1",
        "wrist_joint2",
        "wrist_joint3",
    ]
    with archive.open("run/" + name + ".csv") as source:
        for row in csv.reader(line.decode() for line in source if line[:1].isdigit()):
            if row[4:11] != names:
                raise ValueError("Unexpected trajectory joint order")
            stamp = int(row[2])
            value = np.asarray(row[11:], dtype=float).reshape(-1, 22)
            if stamp in result and not np.array_equal(result[stamp], value):
                raise ValueError("Motion differs for same trajectory identity")
            result[stamp] = value
    return result


def classify(sweep, nominal, measured, point, margin):
    if (
        nominal["status"] == "proved_outside"
        and nominal["continuous_lower_m"] > margin + 1e-9
        and measured > 1e-8
    ):
        return "a"
    # A represented nominal configuration in the guarded region plus an authoritative,
    # explicitly UNKNOWN map reply calls for primary safety investigation.
    if (
        nominal["status"] == "recorded_reference_inside"
        and map_state(point) == "UNKNOWN"
    ):
        return "c_review_required"
    if (
        sweep == "queried_known_free"
        and nominal["status"] == "recorded_reference_inside"
    ):
        return "b_review_required"
    return "unresolved"


def runs(selected, identity):
    start = None
    last = -1
    for i in np.flatnonzero(selected):
        if start is not None and (i != last + 1 or identity[i] != identity[last]):
            yield start, last
            start = None
        if start is None:
            start = i
        last = i
    if start is not None:
        yield start, last


def read_acceptances(lines, stamp_pattern, wanted):
    entries = {}
    for text in lines:
        identity = ACCEPT.search(text)
        if not identity:
            continue
        stamp = int(identity[2])
        clock = stamp_pattern.search(text)
        if stamp not in wanted or not clock:
            continue
        entry = dict(
            exec_ns=stamp,
            track_seq=int(identity[1]),
            tracker_accept_ros_s=float(clock[1]),
        )
        if stamp in entries and entries[stamp] != entry:
            raise ValueError(f"Conflicting tracker acceptances for execution {stamp}")
        entries[stamp] = entry
    return entries


def tracker_acceptances(score_file, archive, run, tag, signed_stamps):
    """Read only tracker identities; unrelated planner accounting may be incomplete."""
    if score_file.is_file():
        rows = (
            json.loads(score_file.read_text()).get("timeline", {}).get("trajectories")
        )
        if rows is not None:
            by_stamp = {int(row["exec_ns"]): row for row in rows}
            if len(by_stamp) != len(rows) or set(by_stamp) - signed_stamps:
                raise ValueError(
                    "The score timeline contains a duplicate or unsigned trajectory"
                )
            return by_stamp, dict(
                source="score_timeline", file=str(score_file), count=len(rows)
            )

    member = "logs/low_level_tracker.log"
    with archive.open(member) as stream:
        rows = read_acceptances(
            (line.decode(errors="replace") for line in stream),
            DUAL_CLOCK,
            signed_stamps,
        )
    primary = len(rows)
    rotations = []
    missing = signed_stamps - rows.keys()
    if missing:
        logdir = (
            run / "baseline/fixed/runtime/outputs/cdf_model_ab" / (tag + "_ros_logs")
        )
        for path in sorted(logdir.glob("*/rosout.log*")):
            if path.parent.name == "latest" or not path.is_file():
                continue
            with path.open(errors="replace") as stream:
                fallback = read_acceptances(stream, ROSOUT_CLOCK, missing)
            if fallback:
                for stamp, row in fallback.items():
                    if stamp in rows and rows[stamp] != row:
                        raise ValueError(
                            f"Conflicting rosout acceptances for execution {stamp}"
                        )
                rows.update(fallback)
                rotations.append(str(path))
    unmatched = sorted(signed_stamps - rows.keys())
    first_phase = {}
    for _, sample in ros_fields(archive, "tracker_summary"):
        stamp = int(sample["execution_stamp_ns"])
        if stamp not in rows or sample["source"] != "active_trajectory":
            continue
        if int(sample["seq"]) != rows[stamp]["track_seq"]:
            raise ValueError(
                f"Tracker command identity differs from its acceptance for {stamp}"
            )
        tick = int(sample["sample_ros_ns"])
        if stamp not in first_phase or tick < first_phase[stamp][0]:
            first_phase[stamp] = (tick, float(sample["phase_s"]))
    for stamp, (tick, phase) in first_phase.items():
        rows[stamp]["tracker_accept_log_ros_s"] = rows[stamp]["tracker_accept_ros_s"]
        rows[stamp]["tracker_accept_ros_s"] = round(tick * 1e-9 - phase, 9)
    return rows, dict(
        source="archived_tracker_accepts",
        archive_member=member,
        direct_count=primary,
        rosout_count=len(rows) - primary,
        rosout_files=rotations,
        signed_count=len(signed_stamps),
        unmatched_signed_stamps_ns=unmatched,
        first_active_phase_count=len(first_phase),
        accept_log_only_stamps_ns=sorted(rows.keys() - first_phase.keys()),
    )


def analyze(workspace, base, out, tag, body_folder=None, score_folder=None):
    study = workspace / "outputs/r1_unknown_task_lookahead_20261117"
    sys.path.insert(
        0,
        str(
            workspace
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    from audit_original_window_time import joint_samples

    score_file = (score_folder or base / "window_scores") / (tag + ".json")
    report_name = tag + "_whole_body.json"
    body_file = (
        body_folder / report_name
        if body_folder
        else next(
            (
                p
                for p in (
                    base / "baseline_audit" / report_name,
                    base / "repeated_body" / report_name,
                )
                if p.is_file()
            ),
            base / "repeated_body" / report_name,
        )
    )
    body = json.loads(body_file.read_text())
    run = base / "window_inputs" / tag
    if not (run / "baseline/runs" / (tag + ".json")).is_file():
        run = workspace / ".runtime_tmp" / tag
    receipt = json.loads((run / "baseline/runs" / (tag + ".json")).read_text())
    high = [
        p
        for p in body["envelope_counterexample_cells"]
        if not p["fixed_base_10mm_shell"]
    ]
    if not high:
        return (
            [],
            [],
            [],
            dict(
                tag=tag,
                status="no_unobserved_nonfixed_cells",
                checked_signed_segments=0,
            ),
        )
    if any(
        p["initial_allowed"]
        or p["initial_confidence"]
        or p["ever_recorded_hit"]
        or p["first_free_ros_s"] is not None
        for p in high
    ):
        raise ValueError(
            "These cells need time-varying ToF replay, not the never-observed category"
        )
    coords = np.asarray([p["center_m"] for p in high])
    qs, query_meta = read_map_file(receipt, "_trajectory_vbc_selector_node", out)
    es, exec_meta = read_map_file(
        receipt, "_execution_vbc_audit_trajectory_vbc_selector_node", out
    )
    archive_path = (
        run
        / "baseline/fixed/runtime"
        / (
            "CAREPlanner_C5_RESULT_phase_e_goal_"
            + receipt["case"]
            + "_live_"
            + tag
            + ".zip"
        )
    )
    if (
        hashlib.sha256(archive_path.read_bytes()).hexdigest()
        != receipt["result"]["archive_sha256"]
        or body["archive_sha256"] != receipt["result"]["archive_sha256"]
    ):
        raise ValueError(
            "Independent replay or trajectory archive belongs to a different window"
        )
    with ZipFile(archive_path) as archive:
        signed = signed_queries(archive, qs)
        winning, tracker_meta = tracker_acceptances(
            score_file, archive, run, tag, set(signed)
        )
        if tracker_meta.get("unmatched_signed_stamps_ns"):
            unseen = []
            for candidate in high:
                x, y, height = candidate["center_m"]
                ix, iy, iz = cell_index(candidate["center_m"])
                unseen.append(
                    dict(
                        scene=tag,
                        index_x=ix,
                        index_y=iy,
                        index_z=iz,
                        x_m=x,
                        y_m=y,
                        height_m=height,
                        high_band=0.5 - 1e-8 <= height <= 0.8 + 1e-8,
                        unsupported_joint_samples=candidate["samples"],
                        classification="unresolved",
                        reason="tracker_acceptance_not_recorded",
                    )
                )
            return (
                unseen,
                [],
                [],
                dict(
                    tag=tag,
                    status="unresolved_tracker_acceptance",
                    tracker=tracker_meta,
                    candidate=query_meta,
                    execution=exec_meta,
                    checked_signed_segments=0,
                    archive_sha256=receipt["result"]["archive_sha256"],
                ),
            )
        audited_paths = trajectory_knots(archive, "audited_candidate_trajectory")
        committed_paths = trajectory_knots(archive, "committed_trajectory")
        joint = joint_samples(archive)
        timeline = sorted(
            (int(f["sample_ros_ns"]), f["source"], int(f["execution_stamp_ns"]))
            for _, f in ros_fields(archive, "tracker_summary")
        )
        audit_exec = {
            int(f["audit_trajectory_stamp_ns"]): int(f["execution_stamp_ns"])
            for _, f in ros_fields(archive, "execution_audit_identity")
        }
        exec_summaries = list(ros_fields(archive, "execution_vbc_summary"))
        policies = {
            (
                f["geometry_backend"],
                float(f["voxel_support_radius_m"]),
                float(f["swept_volume_margin_m"]),
            )
            for _, f in exec_summaries
        }
        if policies != {("primitive", 0.0, 0.0)}:
            raise ValueError("Execution contract changed")
    window = receipt["result"]["benchmark_window"]
    ns = np.rint(joint[:, 0] * 1e9).astype(np.int64)
    before = np.flatnonzero(ns <= window["start_ros_ns"])[-1]
    within = (ns >= window["start_ros_ns"]) & (ns <= window["end_ros_ns"])
    q0 = joint[before, 1:8]
    q = joint[within, 1:8]
    ns = ns[within]
    geometry = SignedGeometry(study / "baseline/fixed/runtime", workspace)
    links = geometry.links
    sdf = geometry.link_distances(q, coords)
    urdf_sha = hashlib.sha256(geometry.path.read_bytes()).hexdigest()
    proofs = {}
    moved = np.maximum.accumulate(abs(q - q0).max(axis=1) > 1e-4)
    accept = sorted(
        (round(r["tracker_accept_ros_s"] * 1e9), int(r["exec_ns"]))
        for r in winning.values()
    )
    previous = [v[1] for v in accept]
    at = np.searchsorted([v[0] for v in accept], ns, side="right") - 1
    it = np.searchsorted([v[0] for v in timeline], ns, side="right") - 1
    identity = [
        (previous[a] if a >= 0 else 0, timeline[t][1], timeline[t][2])
        for a, t in zip(at, it)
    ]
    exec_by_cell = defaultdict(list)
    ix = {cell_index(p) for p in coords}
    for audit, row in es.items():
        for pt in row["points"]:
            key = cell_index(pt[:3])
            if key in ix:
                exec_by_cell[key].append((audit_exec.get(audit), audit, pt))
    observations = []
    cell_rows = []
    signed_matches = []
    for i, (coord, baseline) in enumerate(zip(coords, high)):
        key = cell_index(coord)
        cell = dict(
            scene=tag,
            index_x=key[0],
            index_y=key[1],
            index_z=key[2],
            x_m=coord[0],
            y_m=coord[1],
            height_m=coord[2],
        )
        inside = (sdf[:, i, :] <= 0.01 + 1e-8) & moved[:, None]
        if inside.any(axis=1).sum() != baseline["samples"]:
            raise ValueError(
                f"Independent bag sample count and reconstructed joint CSV differ for {cell}: "
                f"{inside.any(axis=1).sum()} vs {baseline['samples']}"
            )
        allmatches = []
        for e, (audit, bundle, _, _, s, snapshot, by_cell) in signed.items():
            pt = by_cell.get(key)
            if pt is None:
                continue
            row = dict(
                **cell,
                execution_stamp_ns=e,
                audit_stamp_ns=audit,
                bundle_seq=bundle,
                map_instance=snapshot["instance"],
                map_revision=snapshot["revision"],
                map_stamp_ns=snapshot["map_stamp_ns"],
                map_state=map_state(pt),
                observation_ros_s=pt[7],
                prior=pt[8],
                confidence=pt[3],
                visibility=pt[4],
                representative_distance_m=pt[9],
                unknown_points=sum(
                    map_state(p) == "UNKNOWN" for p in snapshot["points"]
                ),
                refinement_checked=int(s["sweep_refinement_checks"]),
                refinement_excluded=int(s["sweep_refinement_excluded"]),
                candidate_count=int(s["candidate_count"]),
                sweep=successful_sweep(pt, s, snapshot),
            )
            signed_matches.append(row)
            allmatches.append(row)
        cell_obs = []
        for j, link in enumerate(links):
            for a, b in runs(inside[:, j], identity):
                exec_ns, source, reported = identity[a]
                audit, bundle, verdict, reading, summary, snapshot, points = signed[
                    exec_ns
                ]
                pt = points.get(key)
                sweep = successful_sweep(pt, summary, snapshot)
                measured = float(sdf[a : b + 1, i, j].min())
                if exec_ns not in proofs:
                    audit_path = audited_paths[audit]
                    if not np.array_equal(audit_path, committed_paths[exec_ns]):
                        raise ValueError(
                            "Signed motion differs from audited knots: " + str(exec_ns)
                        )
                    proofs[exec_ns] = geometry.certify(
                        audit_path, coords, float(summary["swept_volume_margin_m"])
                    )
                nominal = proofs[exec_ns][i]
                cls = classify(
                    sweep,
                    nominal,
                    measured,
                    pt,
                    float(summary["swept_volume_margin_m"]),
                )
                observation = dict(
                    **cell,
                    link=link,
                    first_entry_ros_ns=int(ns[a]),
                    last_sample_ros_ns=int(ns[b]),
                    samples=int(b - a + 1),
                    measured_min_solid_distance_m=measured,
                    track_seq=winning[exec_ns]["track_seq"],
                    execution_stamp_ns=exec_ns,
                    tracker_source=source,
                    tracker_reported_exec_ns=reported,
                    audit_stamp_ns=audit,
                    bundle_seq=bundle,
                    candidate_summary_receipt_ros_ns=reading,
                    commit_verdict_receipt_ros_ns=verdict,
                    map_instance=snapshot["instance"],
                    map_revision=snapshot["revision"],
                    map_stamp_ns=int(snapshot["map_stamp_ns"]),
                    map_state_in_signed_query=map_state(pt),
                    point_confidence=pt[3] if pt else None,
                    point_visibility=pt[4] if pt else None,
                    point_occupancy=pt[6] if pt else None,
                    point_prior=pt[8] if pt else None,
                    last_observed_ros_s=pt[7] if pt else None,
                    independent_tof_state="UNKNOWN",
                    independent_first_free_ros_s=baseline["first_free_ros_s"],
                    independent_ever_hit=baseline["ever_recorded_hit"],
                    independent_initial_confidence=baseline["initial_confidence"],
                    nominal_proof=nominal["status"],
                    nominal_continuous_lower_m=nominal["continuous_lower_m"],
                    nominal_sampled_upper_m=nominal["sampled_upper_m"],
                    nominal_subdivisions_per_knot=nominal["subdivisions_per_knot"],
                    proof=sweep,
                    candidate_margin_m=float(summary["swept_volume_margin_m"]),
                    execution_margin_m=0.0,
                    nominal_representative_distance_m=pt[9] if pt else None,
                    classification=cls,
                )
                observations.append(observation)
                cell_obs.append(observation)
        labels = sorted({r["classification"] for r in cell_obs})
        cell_rows.append(
            dict(
                **cell,
                links=",".join(sorted({r["link"] for r in cell_obs})),
                unsupported_joint_samples=baseline["samples"],
                interval_rows=len(cell_obs),
                minimum_measured_solid_distance_m=min(
                    r["measured_min_solid_distance_m"] for r in cell_obs
                ),
                min_certified_nominal_clearance_m=min(
                    (
                        r["nominal_continuous_lower_m"]
                        for r in cell_obs
                        if r["nominal_continuous_lower_m"] is not None
                    ),
                    default=None,
                ),
                high_band=bool(0.5 - 1e-8 <= coord[2] <= 0.8 + 1e-8),
                active_sweeps=len({r["execution_stamp_ns"] for r in cell_obs}),
                signed_queries_with_this_cell=len(allmatches),
                execution_queries_with_this_cell=len(exec_by_cell[key]),
                independent_prior_free=False,
                independent_ever_free=False,
                independent_ever_hit=False,
                classification=",".join(labels),
            )
        )
    return (
        cell_rows,
        observations,
        signed_matches,
        dict(
            tag=tag,
            status="complete",
            candidate=query_meta,
            execution=exec_meta,
            tracker=tracker_meta,
            geometry_urdf_sha256=urdf_sha,
            joint_samples=int(len(q)),
            archive_sha256=receipt["result"]["archive_sha256"],
            checked_signed_segments=len(proofs),
            first_vbc_bundle_used_for_every_commit=True,
            candidate_margin_m=0.00075,
            execution_margin_m=0.0,
            voxel_support_radius_m=0.0,
            window_start_ros_ns=window["start_ros_ns"],
            window_end_ros_ns=window["end_ros_ns"],
        ),
    )


def export(root, base, out, tags, body_folder=None, score_folder=None):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    cells = []
    incidents = []
    matches = []
    meta = []
    for tag in tags:
        c, i, m, p = analyze(root, base, out, tag, body_folder, score_folder)
        cells += c
        incidents += i
        matches += m
        meta.append(p)
    counts = dict(Counter(c["classification"] for c in cells))
    wb = Workbook()
    notes = wb.active
    notes.title = "说明"
    for a, b in [
        (
            "范围",
            "窗口详见逐体素表，high_band 为 0.50–0.80 m。体素索引以地图原点 (-0.95,-0.95,0) m、50 mm 边长计算。",
        ),
        (
            "样本",
            "实测关节状态按 URDF 实体求有符号格心距离；10 mm 附加包络命中按计分窗口逐采样重建。每格样本数与独立原始 ToF 审核一致。",
        ),
        (
            "身份",
            "签发的 execution_stamp_ns 关联审核轨迹、bundle_seq 和地图 instance/revision。记录的签发编号与回执逐一核对。",
        ),
        (
            "时间",
            "进入区间按关节状态采样时刻，ROS ns。发生轨迹、跟踪状态或所属连杆变更时另起一行。last_reference_hold 的零编号单列，执行来源沿用最近接收的签发段。",
        ),
        (
            "在线状态",
            "not_queried 表明该格心未进入签发段的在线扫掠查询；-1 是地图服务明确返回从未观测。未查询时原始在线逐格字段留空。",
        ),
        (
            "独立证据",
            "本表目标格初始置信度为 0，任务内无有效射线穿过或命中；可回放为 UNKNOWN。原始 ToF 状态与在线查询状态分栏。",
        ),
        (
            "连续排除",
            "保守查询里的 UNKNOWN 需要匹配本次全部低置信格、精细连续轨迹几何排除次数和零剩余候选，才可判为位于契约之外。",
        ),
        (
            "签发几何独立核查",
            "所有出现被审查格的执行段先核对与审核轨迹的全部结点、速度和刹车尾段；再用 URDF 实体和各关节的下游半径上界，沿二次插值的每个区间为连续实体距离给出下界。",
        ),
        (
            "门槛",
            "签发 VBC 为 primitive、格心支撑半径 0、0.75 mm 距离阈值；执行 VBC 使用相同格心支撑、0 mm 阈值；10 mm 作为额外的包络证据指标。",
        ),
        ("归因", json.dumps(counts, ensure_ascii=False)),
    ]:
        notes.append([a, b])
    notes.column_dimensions["A"].width = 18
    notes.column_dimensions["B"].width = 138
    for title, items in [
        ("逐体素", cells),
        ("逐轨迹与连杆", incidents),
        ("已签发扫掠内的查询点", matches),
    ]:
        ws = wb.create_sheet(title)
        if not items:
            continue
        keys = list(dict.fromkeys(k for item in items for k in item))
        ws.append(keys)
        for r in items:
            ws.append(
                [
                    str(r[k])
                    if k.endswith("_ns") and r.get(k) is not None
                    else r.get(k)
                    for k in keys
                ]
            )
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for n, k in enumerate(keys, 1):
            ws.column_dimensions[get_column_letter(n)].width = min(
                38, max(16, len(k) + 2)
            )
        for c in ws[1]:
            c.font = Font(bold=True)
    wb.save(out / "case014_a3_cell_attribution.xlsx")
    detail = dict(
        class_counts=counts,
        inputs=meta,
        cells=cells,
        intervals=incidents,
        signed_query_hits=matches,
    )
    (out / "case014_a3_cell_attribution.json").write_text(
        json.dumps(detail, indent=2, allow_nan=False) + "\n"
    )
    print(
        "A3",
        counts,
        "intervals",
        len(incidents),
        "signed query hits",
        len(matches),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "baseline", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument(
        "--body-folder",
        type=Path,
        help="Directory with the independently replayed per-tag whole_body JSONs",
    )
    ap.add_argument(
        "--score-folder",
        type=Path,
        help="Directory with per-tag trajectory timeline JSONs",
    )
    ap.add_argument("tags", nargs="*", default=ORIGINALS)
    args = ap.parse_args()
    if os.environ.get(SWITCH) != "true":
        ap.exit(
            0, SWITCH + " is off; set it to true to run this offline attribution.\n"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    export(
        args.workspace.resolve(),
        args.baseline.resolve(),
        args.output.resolve(),
        args.tags,
        args.body_folder,
        args.score_folder,
    )
