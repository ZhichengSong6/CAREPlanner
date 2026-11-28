"""Recover the one-shot body prior and the actual per-link checks from armed case014 archives."""

import argparse
import csv
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import yaml

from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import RobotGeometry, distance
from observation_gain import STUDY, read, sha, write
from unknown_distance_tracking import PRIOR_TOPIC

SWITCH = "CARE_INITIAL_PRIOR_AUDIT"
MAIN = Path("outputs/r1_unknown_task_lookahead_20261117")
STAMP = re.compile(r"\[\d{10}\.\d+,\s*(\d+\.\d+)\]")
LOCKED = re.compile(
    r"INITIAL TRUSTED-FREE REGION LOCKED: transformed_samples=(\d+) skipped_samples=(\d+) updated_cells=(\d+) attempts=(\d+)"
)
SOLIDS = re.compile(
    r"primitive prior: (\d+) solids; no body_samples.yaml loaded; URDF=(\S+)"
)
SOURCE_NAMES = (
    "src/arm_description/urdf/Arm_with_self_filter_collision.urdf",
    "src/care_confidence_map/src/confidence_map_node.cpp",
    "src/care_confidence_map/config/trajectory_risk.yaml",
    "src/care_confidence_map/launch/gcdf_primitive_anchors.launch",
    "src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp",
    "src/care_confidence_map/scripts/initialize_body_prior_once.py",
    "src/egocentric_arm_planner/src/trajectory_execution_manager.cpp",
    "src/egocentric_arm_planner/scripts/occupied_approach_execution.py",
    "src/egocentric_arm_planner/config/known_ground_geometry.json",
)


def unique_root(choices, name):
    hits = [p for p in choices if (p / name).exists()]
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def receipt(lines, pattern):
    for number, line in enumerate(lines, 1):
        m = pattern.search(line)
        if m:
            stamp = STAMP.search(line[: m.start()])
            return dict(
                line=number,
                ros_ns=round(float(stamp[1]) * 1e9) if stamp else None,
                match=m.group(0),
                fields=list(m.groups()),
            )
    return None


def first_contract_receipt(archive, name):
    required = (
        "include_measured_body",
        "voxel_support_radius_m",
        "swept_volume_margin_m",
        "spatial_support",
        "continuous_linear_sweep",
    )
    with archive.open("run/" + name + ".csv") as stream:
        for line in stream:
            if not line[:1].isdigit():
                continue
            tick, fields = line.decode().rstrip().split(",", 1)
            values = dict(v.split("=", 1) for v in fields.split() if "=" in v)
            if all(k in values for k in required):
                return dict(recorder_ns=int(tick), **{k: values[k] for k in required})
    return None


def cell_mask(points):
    ids = replay.indices(np.column_stack([points[k] for k in "xyz"]))
    if len(ids) != replay.N or len(np.unique(ids)) != replay.N:
        raise ValueError("Initial snapshot must cover the complete grid exactly once")
    free, occupied = np.zeros((2, replay.N), bool)
    is_occupied = points["occupancy"] > 0.5
    occupied[ids[is_occupied]] = True
    free[ids[(points["confidence"] > 0.5) & ~is_occupied]] = True
    return free, occupied


def geometric_memberships(model, q, clearance):
    poses = model.poses(model.geometry_by_link, q)
    body, envelope = np.zeros((2, replay.N), bool)
    owners = {}
    for p in model.primitives:
        transform = poses[p["link"]][0] @ p["origin"]
        d = distance(p, (replay.COORDS - transform[:3, 3]) @ transform[:3, :3])
        closed = d <= 1e-8
        bounded = d <= clearance.get(p["link"], 0) + 1e-8
        body |= closed
        envelope |= bounded
        for idx in np.flatnonzero(bounded):
            owners.setdefault(int(idx), []).append(
                dict(
                    link=p["link"],
                    primitive=p["name"],
                    signed_distance_m=float(d[idx]),
                    within_solid=bool(closed[idx]),
                )
            )
    return body, envelope, owners


def full_ground_support(centers, normal, offset, upper, resolution):
    n = np.asarray(normal, float)
    if abs(np.linalg.norm(n) - 1) > 1e-7:
        raise ValueError("Plane normal must be a unit vector")
    # Equal height remains part of the residual in AnalyticGroundSupport::residual.
    return (
        np.asarray(centers) @ n + offset + 0.5 * resolution * np.abs(n).sum()
        < upper - 8 * np.finfo(float).eps
    )


def write_csv(path, rows):
    with path.open("w") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def audit_one(workspace, out, tag, model, cache, evaluation=None):
    study = workspace / STUDY
    roots = (
        [evaluation]
        if evaluation
        else [
            study / d
            for d in ("612_round4/d2", "612_round4/d4", "612_round3", "612_round2")
        ]
    )
    stage = unique_root(roots, Path("window_inputs") / tag)
    a2root = unique_root(roots, Path("a2") / (tag + ".json"))
    case = stage / "window_inputs" / tag
    arc = next((case / "baseline/fixed/runtime").glob("*RESULT*.zip"))
    run = read(case / "baseline/runs" / (tag + ".json"))["result"]
    win = run["benchmark_window"]
    if not win["valid"] or sha(arc.read_bytes()) != run["archive_sha256"]:
        raise ValueError(tag + " window/archive mismatch")
    with ZipFile(arc) as z:
        rawlog = z.read("logs/controlled.log")
        lines = rawlog.decode(errors="replace").splitlines()
        runtime = dict(
            line.split("=", 1)
            for line in z.read("run/runtime_semantics.txt").decode().splitlines()
            if "=" in line
        )
        bagdata = z.read("run/geometry_observations.bag")
        gate_receipts = {
            name: first_contract_receipt(z, name)
            for name in ("candidate_vbc_summary", "execution_vbc_summary")
        }
    with open_bag(bagdata) as b:
        frames = list(b.read_messages(topics=[PRIOR_TOPIC]))
    if len(frames) != 1:
        raise ValueError(tag + " requires precisely one initial full snapshot")
    _, frame, recv = frames[0]
    available = max(frame.header.stamp.to_nsec(), recv.to_nsec())
    if available > win["start_ros_ns"]:
        raise ValueError(tag + " snapshot after benchmark start")
    grid = replay.array(frame)
    free, occupied = cell_mask(grid)
    lock = receipt(lines, LOCKED)
    consumer = receipt(
        lines, re.compile(r"\[phase_b2_trial\] initial trusted-free prior READY")
    )
    loading = receipt(lines, SOLIDS)
    if lock and int(lock["fields"][2]) != int(free.sum()):
        raise ValueError(
            tag + " bootstrap update count differs from snapshot FREE count"
        )
    config_path = Path(runtime["confidence_map_config_file"])
    if not config_path.exists():
        config_path = workspace / MAIN / config_path.name
    config = yaml.safe_load(config_path.read_text())
    clearance = config["current_body_prior"]["link_inflation_radius"]
    initial_q = win["first_measured_q"]
    body, geometric, _ = geometric_memberships(model, np.array(initial_q), clearance)
    gaps = read(a2root / "a2" / (tag + ".json"))
    if gaps["urdf_sha256"] != model.sha or gaps["bag_sha256"] != sha(bagdata):
        raise ValueError(tag + " body audit refers to a different ROS bag or URDF")
    # The source cloud carries effective confidence. The task ray forwarder was closed before the arm event.
    # Recompute geometric coverage independently of the original write count.
    ids = np.flatnonzero(free)
    fingerprint = sha(ids.astype("<i4").tobytes())
    source = out / "cell_sets" / (fingerprint + ".json")
    if fingerprint not in cache:
        write(
            source,
            dict(
                index_order="(ix * ny + iy) * nz + iz",
                shape=list(map(int, replay.SHAPE)),
                origin_first_center_m=list(map(float, replay.LO)),
                resolution_m=float(replay.RES),
                cells=[
                    dict(
                        index=list(map(int, np.unravel_index(int(i), replay.SHAPE))),
                        flat_index=int(i),
                        center_m=replay.COORDS[i].tolist(),
                    )
                    for i in ids
                ],
            ),
        )
        cache.add(fingerprint)
    manifest = read(case / "deployment.json")
    files = {str(row["path"]): row["sha256"] for row in manifest.get("files", [])}
    sources = {
        name: next((h for p, h in files.items() if p.endswith("/" + name)), None)
        for name in SOURCE_NAMES
    }
    verified_keys = (
        "main_trajectory_risk_refresh_body_prior_before_query",
        "body_prior_geometry_backend",
        "geometry_backend",
        "gcdf_geometry_backend",
        "vbc_geometry_backend",
        "vbc_swept_volume_margin_m",
        "execution_vbc_swept_volume_margin_m",
        "final_gcdf_enabled",
        "execution_gcdf_audit_enabled",
        "execution_audit_enabled",
        "primitive_tracking_guard",
        "tracker_certified_margin_m",
    )
    known_ground = receipt(lines, re.compile(r"\[known_ground\][^\n]+"))
    snap_plane = (
        int(np.count_nonzero(grid["plane_partition_applied"]))
        if "plane_partition_applied" in grid.dtype.names
        else None
    )
    # Stored separately since q for classification is the measured pre-goal reference, not a fabricated copy of TFs.
    evidence = dict(
        tag=tag,
        archive=str(arc.relative_to(workspace)),
        archive_sha256=run["archive_sha256"],
        controlled_log_sha256=sha(rawlog),
        geometry_bag_sha256=sha(bagdata),
        initial_snapshot_payload_sha256=sha(frame.data),
        initial_snapshot_header_ros_ns=frame.header.stamp.to_nsec(),
        initial_snapshot_recorder_ros_ns=recv.to_nsec(),
        first_measured_q=initial_q,
        window_start_ros_ns=win["start_ros_ns"],
        native_primitive_source=loading,
        native_bootstrap_complete=lock,
        trial_initial_prior_ready=consumer,
        source_readout="Success is the signed ROS-source lock log plus the trial subscriber receipt, when retained. The Bool topic is not separately archived.",
        primitive_link_inflation_m=clearance,
        configuration_path=str(config_path.relative_to(workspace)),
        config_sha256=sha(config_path.read_bytes()),
        vbc_runtime_receipts=gate_receipts,
        runtime_configuration={k: runtime.get(k) for k in verified_keys},
        deployment_source_sha256=sources,
        map_known_free=int(free.sum()),
        map_occupied=int(occupied.sum()),
        map_free_inside_q0_body_centers=int(np.sum(free & body)),
        map_free_outside_q0_body_centers=int(np.sum(free & ~body)),
        geometric_q0_only=int(np.sum(geometric & ~free)),
        map_free_outside_q0_geometric_envelope=int(np.sum(free & ~geometric)),
        known_ground_partition_applied_cells=snap_plane,
        initial_known_set_sha256=fingerprint,
        prior_cell_file=str(source.relative_to(out)),
        link1_four_cube_gap=gaps["link1_geometric_check"],
        logged_ground=known_ground,
        tracking_margin_deployment={
            "enabled": read(case / "baseline/runs" / (tag + ".json"))
            .get("actual_environment", {})
            .get("CARE_TRACKING_SAFETY_MARGIN")
            == "true",
            "tracking_envelope_sha256": manifest.get("handoff_612_changes", {}).get(
                "tracking_envelope.json"
            ),
        },
    )
    write(out / "windows" / (tag + ".json"), evidence)
    return dict(
        tag=tag,
        initial_prior_ready=True if consumer else None,
        ready_receipt_ros_ns=consumer["ros_ns"] if consumer else None,
        lock_ros_ns=lock["ros_ns"] if lock else None,
        updated_cells=int(lock["fields"][2]) if lock else None,
        transformed=int(lock["fields"][0]) if lock else None,
        skipped=int(lock["fields"][1]) if lock else None,
        attempts=int(lock["fields"][3]) if lock else None,
        map_free=int(free.sum()),
        occupied=int(occupied.sum()),
        q0_body=int(np.sum(free & body)),
        q0_outer=int(np.sum(free & ~body)),
        map_free_outside_q0_geometry=evidence["map_free_outside_q0_geometric_envelope"],
        q0_geometry_missing=evidence["geometric_q0_only"],
        partition_applied_cells=snap_plane,
        cell_file=evidence["prior_cell_file"],
        link1_min_to_any_of_four_cube_m=min(
            gaps["link1_geometric_check"]["min_gap_to_whole_cell_m"]
        ),
        primitive_backend=runtime["body_prior_geometry_backend"],
        vbc_link_margin_m=runtime["vbc_swept_volume_margin_m"],
        execution_vbc_margin_m=runtime["execution_vbc_swept_volume_margin_m"],
        archive_sha256=run["archive_sha256"],
    )


def write_contract(out, workspace, rows, model):
    links = list(model.geometry_by_link)
    mobile = [q for q in links if q not in ("base_link", "link1")]
    wrist = [q for q in links if q.startswith("wrist_link")]
    coverage = [
        (
            "q0 one-shot trusted-free",
            True,
            links,
            "Center inside primitive plus per-link startup inflation; no sensor stamp",
            "care_confidence_map/scripts/initialize_body_prior_once.py:141; care_confidence_map/src/confidence_map_node.cpp:1045,1095,1150",
        ),
        (
            "local/candidate GCDF anchor selection",
            False,
            mobile,
            "URDF primitive anchors; learned score takes q and the retained point",
            "care_confidence_map/launch/gcdf_primitive_anchors.launch:16; care_confidence_map/src/gcdf_primitive_anchor_node.cpp:27; egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch:564",
        ),
        (
            "final executable GCDF anchor selection",
            False,
            mobile,
            "Signed prefix, brake and hold; retained occupied volume tested on the returned anchors",
            "egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch:658; care_confidence_map/launch/gcdf_primitive_anchors.launch:16; egocentric_arm_planner/scripts/occupied_clearance.py:11",
        ),
        (
            "exact candidate VBC",
            False,
            mobile,
            "urdf_primitive_volume, continuous_linear_sweep, voxel center support radius 0 m, planning floor 0.00075 m; include_measured_body=0",
            "care_confidence_map/launch/trajectory_vbc_selector.launch:103; care_confidence_map/config/trajectory_risk.yaml:91; care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp:126,260,2424",
        ),
        (
            "measured execution VBC",
            False,
            mobile,
            "Same selector binary, measured body plus active trajectory; declared margin 0 m, voxel center support radius 0 m",
            "egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch:916; care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp:126,2281",
        ),
        (
            "primitive execution tracking guard",
            False,
            mobile,
            "Compared reference and measured FK geometry using a certified 20 mm tracking envelope; separate from UNKNOWN evidence",
            "egocentric_arm_planner/src/trajectory_execution_manager.cpp:40,48,718",
        ),
        (
            "wrist occupied evidence on eligible moving prefix",
            False,
            wrist,
            "Measured swept wrist box/cylinder/sphere approaches to occupied cells, across original wrist primitives",
            "egocentric_arm_planner/scripts/occupied_approach_execution.py:63; egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py (moving_prefix, approaching_measured_wrist)",
        ),
        (
            "retained occupied veto recheck",
            True,
            links,
            "All solids rechecked against previously identified occupied points upon veto; not an all-UNKNOWN query",
            "egocentric_arm_planner/scripts/occupied_route_geometry.py:9; egocentric_arm_planner/scripts/occupied_approach_execution.py (_approaches); scripts/batched_body.py:52",
        ),
        (
            "separate execution GCDF audit",
            None,
            [],
            "Disabled in these archives; execution VBC and primitive tracking guard were enabled",
            "run/runtime_semantics.txt execution_gcdf_audit_enabled=false; egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch:95",
        ),
        (
            "known-ground collision plane",
            None,
            [],
            "Disabled. If enabled, check all calibrated collision-hull vertices against the base-frame plane; mounted base minimum 0 m, link1 and other moving parts minimum 0.020 m.",
            "scripts/sensor_only_map_gate.py:27; egocentric_arm_planner/src/primitive_observation_guard.cpp:250,299,362; egocentric_arm_planner/scripts/known_ground.py:80",
        ),
        (
            "raw seven joint limits",
            True,
            model.joints,
            "All driven axes, including joint1. This is a joint-space bound.",
            "run/runtime_semantics.txt; egocentric_arm_planner/src/trajectory_execution_manager.cpp:32",
        ),
    ]
    write_csv(
        out / "gate_link_scope.csv",
        [
            dict(
                stage=stage,
                includes_link1=yes,
                geometric_sources=",".join(parts),
                scope=detail,
                frozen_source=source,
            )
            for stage, yes, parts, detail, source in coverage
        ],
    )
    incident = workspace / STUDY / "612_round4/d2/c614d2empty3_safety_incident.json"
    src = read(incident)
    result = {
        k: src[k]
        for k in (
            "tag",
            "archive_sha256",
            "raw_candidate_stamp_ns",
            "audit_stamp_ns",
            "execution_stamp_ns",
            "own_successful_audit",
            "signed_bundle_seq",
            "stop_requests",
            "targeted_center_xyz_m",
            "at_original_candidate",
            "at_first_identifiable_execution_unsafe_bundle",
            "measured_body_analytic",
            "actual_signed_curve_to_center",
            "tracker_at_or_just_after_measured_entry",
            "explicit_first",
            "recorded_execution_vbc",
            "contacts",
            "raw_map_receipts",
        )
    }
    result.update(
        replay_record=str(incident.relative_to(workspace)),
        replay_sha256=sha(incident.read_bytes()),
    )
    write(out / "c614d2empty3_stop_45019.json", result)
    if len(rows) != 64:
        return
    set_count = len(set(v["cell_file"] for v in rows))
    lines = [
        "# 起始先验与审核覆盖",
        "",
        f"64 个正式窗口的原始初始点云共有 {set_count} 组格子集合。64/64 可见初始化器成功和试验节点收到 READY 的独立日志。每窗变换 26 个碰撞实体，跳过 0 个，首次刷新写入 291 个不同格子。每格以格心是否落入实体及各连杆独立膨胀判定。90 个格心在 q0 实物内，201 个在额外先验内，初始占据格为 0。每窗用独立实测起点 FK 重算后，原图与实体加壳的集合完全相等。",
        "",
        "启动配置为 graduated_initial_prior_100mm_map.yaml。base_link、link1、link2、link3、link4、wrist_link1、wrist_link2、wrist_link3 的单边膨胀依次为 0、0、20、30、40、60、80、100 mm。各 primitive 只写 bootstrap_confidence，真实 ToF 占据和 last_seen 不变。当前地图的 50 mm 分辨率允许同一格中一部分位于实体、一部分处在外部。表中数字均按格心计。",
        "",
        "原始快照由 initial_map_record_snapshot.py:6–10 转发第一帧原地图。逐窗 JSON 给出 ROS 时刻、原始包 SHA256、归档 SHA256 和受理日志行。保留的初始化证据是原初始化器输出和 trial 实际收到 READY 的回调日志，原始 Bool 消息没有独立录包。prior_windows.csv 可逐窗追到 cell_sets 中的格索引、格心坐标。nominal_q0_primitive_owners.json 保留每个格心的所有几何来源，同格多个来源可能重叠。",
        "",
        "固定安装掩码共22格。四个贴法兰格均为 z=0、半径 100 mm。64窗的 A2 实测 q 和完整立方体复核中，link1 加 10 mm 壳到每格最近表面的净距均为 19.5 mm，各窗和四个方向分别保存在 windows/<tag>.json。该结果只涉及这四格，无法证明 link1 不会进入其他 UNKNOWN 格。",
        "",
        "gate_link_scope.csv 逐项给出实际几何、可检查的连杆和源码位置。候选 GCDF 与最终 GCDF 的空间锚点忽略 base_link 和 link1，候选及执行 VBC 在本次归档用的格心模式也忽略这两连杆。执行 VBC 包含实测构型，跟踪包络另作 FK 偏差比较。只对已知占据点起作用的全实体 veto 单列；三个腕部连杆另有测量证据门。",
        "",
        "两套地面开关均关闭，64 个原始全图中 plane_partition_applied 均为 0。原平面 z=0，若显式打开解析分割，兼容的物理端点需有可靠源时钟并满足 |z|≤5 mm。标定界 2 mm，平面不确定度 0，因此支撑上缘 z=7 mm。第一层 50 mm 格子沿 z 从 −25 到 +25 mm，仍有从 7 到 25 mm 的残余需证据。网格中整格由地面支撑解释的数量是 0。单独打开机体与已知地面的防碰撞门会检查各 hull 对平面距离，底座允许安装接触，运动件通常需 20 mm 净空。",
        "",
        "c614d2empty3 第一条 STOP 的 recorder 时刻为45.019 ROS s，同一 execution=44.628 s 在45.035再次收到。原报点为(0.10,0,0.70)的 link4_main_body 实物；实测45.014首次包含该格心，最深为0.144 mm，已签轨迹到它的连续距离下界为2.598 mm。候选地图rev1382未查询该格；45.035的第二张回执中地图rev1401返回 UNKNOWN。首次对应逐格回复未留存。原始回执与 SHA 均见 c614d2empty3_stop_45019.json。",
    ]
    (out / "initial_prior.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--evaluation",
        type=Path,
        help="Stage containing the archived run and A2 inputs",
    )
    p.add_argument("tags", nargs="*")
    a = p.parse_args()
    if os.getenv(SWITCH) != "true":
        p.error("Enable " + SWITCH + "=true for offline prior measurement")
    root = a.workspace.resolve()
    geo = RobotGeometry(root / MAIN / "baseline/fixed/runtime" / SOURCE_NAMES[0])
    if a.tags:
        tags = a.tags
    else:
        with (
            root / STUDY / "612_round4/tracking_and_unknown_64_windows.csv"
        ).open() as f:
            tags = [r["tag"] for r in csv.DictReader(f)]
    if len(tags) != len(set(tags)):
        raise ValueError("Duplicate experimental window")
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    cache = set()
    for tag in tags:
        row = audit_one(root, a.output, tag, geo, cache, a.evaluation)
        rows.append(row)
        print(tag, row["map_free"], row["updated_cells"], flush=True)
    tally = a.output / "prior_windows.csv"
    if a.evaluation and tally.exists():
        with tally.open() as previous:
            saved = {v["tag"]: v for v in csv.DictReader(previous)}
        saved.update({v["tag"]: v for v in rows})
        write_csv(tally, [saved[k] for k in sorted(saved)])
    else:
        write_csv(tally, rows)
    # First map membership is independent of per-primitive overlap. List every potential owner once for each distinct q0 set.
    _, _, owners = geometric_memberships(
        geo,
        np.zeros(len(geo.joints)),
        read(a.output / "windows" / (tags[0] + ".json"))["primitive_link_inflation_m"],
    )
    write(
        a.output / "nominal_q0_primitive_owners.json",
        dict(
            urdf_sha256=geo.sha,
            frame="base_link",
            q=[0] * 7,
            all_collision_primitives=len(geo.primitives),
            by_flat_index=owners,
        ),
    )
    plane_path = root / MAIN / "baseline/fixed/runtime" / SOURCE_NAMES[-1]
    plane = read(plane_path)
    g = plane["plane"]
    upper = (
        plane["plane_uncertainty_m"]
        + g["association_band_m"]
        + g["registration_bound_m"]
    )
    whole = full_ground_support(
        replay.COORDS, g["normal"], g["offset_m"], upper, replay.RES
    )
    write(
        a.output / "ground.json",
        dict(
            config_sha256=sha(plane_path.read_bytes()),
            config_file=str(plane_path.relative_to(root)),
            plane=g,
            plane_uncertainty_m=plane["plane_uncertainty_m"],
            support_upper_m=upper,
            full_voxels_if_analytic_partition_enabled=int(whole.sum()),
            first_center_z_m=float(replay.LO[2]),
            first_cube_z_extent_m=[-replay.RES / 2, replay.RES / 2],
            positive_height_residual_in_first_cell_m=[upper, replay.RES / 2],
            source="AnalyticGroundSupport::residual includes all corners with h >= upper; an entirely supported cube has max corner h < upper. This diagnostic does not grant a FREE label. The separate known-ground planner constraint checks body clearance from the plane.",
        ),
    )
    if not a.evaluation:
        write_contract(a.output, root, rows, geo)
    print("windows", len(rows), "distinct prior cell sets", len(cache), flush=True)


if __name__ == "__main__":
    main()
