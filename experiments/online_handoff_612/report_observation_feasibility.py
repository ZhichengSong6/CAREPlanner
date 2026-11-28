"""Join the historical request, frozen-map search, native receipts and endpoint D0 for D3."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_volumetric_unknown import CLASSES, audit_target_pose
from observation_feasibility import (
    CASE,
    FrozenObservation,
    kernel,
    read,
    save,
    sha,
    valid,
)


def joint_vector(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (7,) or not np.all(np.isfinite(q)):
        raise ValueError("Expected seven finite joint angles in deployed order")
    return tuple(q)


def assert_same_q(a, b):
    if not np.allclose(joint_vector(a), joint_vector(b), atol=2e-10, rtol=0):
        raise ValueError("Discontinuous joint poses or mismatched route endpoint")


class Representatives:
    """Share evaluations only for bitwise-numerically identical ordered joint values."""

    def __init__(self):
        self.rows = []
        self.by_q = {}

    def add(self, q, role, **source):
        values = joint_vector(q)
        if values not in self.by_q:
            i = len(self.rows)
            self.by_q[values] = i
            self.rows.append(dict(pose_id=i, q_rad=list(values), sources=[]))
        i = self.by_q[values]
        self.rows[i]["sources"].append(dict(role=role, **source))
        return i


def native_proofs(native, measured, routes, map_sha, poses):
    """Verify each stored native stamp, brake, q continuity, and claimed last endpoint."""
    if not native:
        return []
    config = native.get("native", {})
    if native["attempts"] and (
        config["map_sha256"] != map_sha
        or config["unknown_policy"] != "enforce"
        or not config["executable_task_research"]
    ):
        raise ValueError("Native gates used a different frozen map or policy")
    declared = {
        (q["candidate"], q["method"], q["sensor"]): q for q in native["qualified"]
    }
    complete = set()
    results = []
    stamps = set()
    for attempt in native["attempts"]:
        n, method, sensor = (attempt[k] for k in ("candidate", "method", "sensor"))
        route = routes["routes"][n]
        endpoint = (
            route["q_target"]
            if method == "direct"
            else route["search"]["route"]["terminal"]
        )
        if method not in ("direct", "native_roadmap"):
            raise ValueError("Unexpected path type")
        assert_same_q(endpoint, attempt["q_target"])
        endpoint_id = poses.add(
            endpoint, "native_attempt_target", candidate=n, method=method, head=sensor
        )
        prev = measured
        passed = True
        receipts = []
        for i, step in enumerate(
            [attempt["initial_measured_brake"]] + attempt["steps"]
        ):
            stamp, vbc = step["stamp"], step["vbc"]
            if (
                stamp <= 0
                or stamp != vbc["stamp"]
                or stamp in stamps
                or vbc["session"] != "frozen-d3"
                or vbc["sequence"] != len(stamps) + 1
                or (receipts and stamp <= receipts[-1]["stamp"])
                or not passed
            ):
                raise ValueError(
                    "Invalid native receipt stamp or route continued past rejection"
                )
            stamps.add(stamp)
            assert_same_q(prev, step["q0"])
            minimum = step["hard_learned_min"]
            if step["pairs"] < step["occupied_pairs"] or (minimum is None) != (
                step["occupied_pairs"] == 0
            ):
                raise ValueError("Missing native occupied-pair distance")
            gc = step["occupied_volume_rejects"] == 0 and (
                minimum is None or minimum >= config["occupied_gcdf_margin_m"]
            )
            if gc != step["final_gcdf_pass"]:
                raise ValueError("Inconsistent final GCDF gate")
            passed = (
                gc
                and not step["wrist_occupied_cells"]
                and vbc["success"]
                and not vbc["violation"]
            )
            if bool(passed) != step["passed"] or (
                vbc["success"] and (vbc["n"] > 0) != vbc["violation"]
            ):
                raise ValueError("Inconsistent native gate result")
            pose_id = poses.add(
                step["q1"],
                "native_brake_end" if i == 0 else "native_segment_end",
                candidate=n,
                method=method,
                head=sensor,
                segment=i,
            )
            receipts.append(
                dict(
                    segment=i,
                    phase="initial_brake" if i == 0 else "movement",
                    endpoint_pose_id=pose_id,
                    **step,
                )
            )
            prev = step["q1"]
        reached = bool(attempt["steps"] and passed)
        if reached != attempt["reached"]:
            raise ValueError(
                "Native reached status is inconsistent with segment receipts"
            )
        key = (n, method, sensor)
        if reached:
            assert_same_q(prev, endpoint)
            if key not in declared or declared[key]["steps"] != len(attempt["steps"]):
                raise ValueError("Missing matching qualified record")
            assert_same_q(declared[key]["q"], endpoint)
            complete.add(key)
        results.append(
            dict(
                candidate=n,
                method=method,
                head=sensor,
                target_pose_id=endpoint_id,
                reached=reached,
                passed_movements=sum(s["passed"] for s in receipts[1:]),
                attempted_movements=len(receipts) - 1,
                receipts=receipts,
            )
        )
    if complete != set(declared):
        raise ValueError("Qualified endpoint lacks a complete native receipt chain")
    return results


def reconstruct_curves(proofs, roadmap, measured, measured_velocity):
    from observation_native_replay import curves, measured_brake

    for chain in proofs:
        row = roadmap["routes"][chain["candidate"]]
        via = (
            [row["q_target"]]
            if chain["method"] == "direct"
            else row["search"]["route"]["waypoints"]
        )
        brake = measured_brake(np.asarray(measured), np.asarray(measured_velocity))
        frozen_curves = [brake]
        prev = brake[1][-1]
        for destination in via:
            frozen_curves.extend(curves(prev, np.asarray(destination)))
            prev = np.asarray(destination)
        if len(chain["receipts"]) > len(frozen_curves) or (
            chain["reached"] and len(chain["receipts"]) != len(frozen_curves)
        ):
            raise ValueError("Mismatch between tested and regenerated curve schedule")
        chain["planned_movements"] = len(frozen_curves) - 1
        chain["reconstructed_whole_schedule_s"] = sum(
            float(c[0][-1]) for c in frozen_curves
        )
        for receipt, (t, q, dq, ddq) in zip(chain["receipts"], frozen_curves):
            assert_same_q(receipt["q0"], q[0])
            assert_same_q(receipt["q1"], q[-1])
            values = np.column_stack([t, q, dq, ddq]).astype("<f8")
            receipt["reconstructed_curve"] = dict(
                knots=len(t),
                duration_s=float(t[-1]),
                sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                peak_abs_velocity_rad_s=float(np.max(abs(dq))),
                peak_abs_acceleration_rad_s2=float(np.max(abs(ddq))),
            )


def historic_request(round3, target, poses):
    tag, ns = target["tag"], target["at_ns"]
    path = round3 / "funnel" / (tag + ".json")
    (history,) = [
        r for r in read(path)["requests"] if r["request_id"] == target["request"]
    ]
    if (
        not history["native_granted"]
        or history["old_token"] != target["token"]
        or history["mode_epoch"] != target["epoch"]
        or history["query_stamp_ns"] != target["query_ns"]
        or round(history["terminal_ros_s"] * 1e9) != ns
        or history["final"] != target["failure"]
        or not any(
            np.allclose(p, target["center"], atol=1e-8, rtol=0)
            for p in history["blocked_points"]
        )
    ):
        raise ValueError("Historical request identity mismatch")
    for name in ("measured_seed", "selected_q"):
        if history.get(name) is not None:
            poses.add(
                history[name], "historical_" + name, request=history["request_id"]
            )
    entries = read(round3 / "window_scores" / (tag + ".json"))["timeline"][
        "trajectories"
    ]
    before = [
        x
        for x in entries
        if x["tracker_accept_ros_s"] is not None
        and round(x["tracker_accept_ros_s"] * 1e9) <= ns
    ]
    last = max(before, key=lambda x: x["tracker_accept_ros_s"]) if before else None
    last = (
        {
            k: last[k]
            for k in (
                "track_seq",
                "exec_ns",
                "plan",
                "trigger",
                "commit_ros_s",
                "tracker_accept_ros_s",
                "brake_ros_s",
                "end_ros_s",
            )
        }
        if last
        else None
    )
    return dict(
        source_sha256=sha(path),
        request=history,
        last_task_segment_accepted_by_cutoff=last,
    )


def frozen_identity(workspace, target, scene, frozen, component, cache, round3):
    tag, t = target["tag"], target["at_ns"]
    for doc in (frozen, component):
        if (
            doc["target"] != target
            or doc["archive_sha256"] != scene.archive_sha
            or doc["map_at_failure_sha256"] != scene.grid_sha
            or doc["measured_header_ns"] != scene.joint_ns
            or doc["map_counts"] != np.bincount(scene.grid, minlength=3).tolist()
        ):
            raise ValueError("Search provenance disagrees with measured freeze")
        assert_same_q(doc["q_measured"], scene.q0)
        assert_same_q(doc["dq_measured"], scene.dq)
    body = read(round3 / "repeated_body" / (tag + "_whole_body.json"))
    window = read(round3 / "window_inputs" / tag / "baseline/runs" / (tag + ".json"))[
        "result"
    ]["benchmark_window"]
    with ZipFile(scene.archive) as z:
        binding = json.loads(z.read("root/cdf_model_attestation.json"))
        with io.TextIOWrapper(z.open("run/joint_states.csv")) as src:
            joint = next(
                row
                for row in csv.DictReader(src)
                if row.get("field.header.stamp") == str(scene.joint_ns)
            )
        command_lines = z.read("run/actuator_command.csv").decode().splitlines()
        start = next(
            i for i, line in enumerate(command_lines) if line.startswith("%time,")
        )
        commands = (
            r
            for r in csv.DictReader(command_lines[start:])
            if r["%time"].isdigit() and int(r["%time"]) <= t
        )
        command = max(commands, key=lambda row: int(row["%time"]))
    if int(joint["%time"]) > t:
        raise ValueError("Selected joint state was received after freeze")
    with np.load(cache) as evidence:
        times, packet = evidence["measured_stamps"], evidence["packet_t"]
        m = np.searchsorted(times, t, side="right")
        n = np.searchsorted(packet, t, side="right")
        if (
            not m
            or times[m - 1] != scene.joint_ns
            or str(evidence["archive_sha256"]) != scene.archive_sha
            or str(evidence["bag_sha256"]) != body["raw_bag_source"]["sha256"]
            or str(evidence["urdf_sha256"]) != scene.body.sha
        ):
            raise ValueError("D0 archive, map evidence, or measured identity mismatch")
        cached = dict(
            prior_measured_frames=int(m),
            prior_available_packets=int(n),
            last_packet_ns=int(packet[n - 1]) if n else None,
            available_time="max(ray header stamp, bag receipt)",
            evidence_sha256=sha(cache),
        )
    return dict(
        archive=str(scene.archive.relative_to(workspace)),
        archive_sha256=scene.archive_sha,
        raw_bag=body["raw_bag_source"],
        urdf_collision_sha256=scene.body.sha,
        map_sha256=scene.grid_sha,
        map_counts=dict(zip(("free", "unknown", "occupied"), frozen["map_counts"])),
        target_map_state={0: "free", 1: "unknown", 2: "occupied"}[
            int(scene.grid[scene.target_id])
        ],
        target_grid_id=scene.target_id,
        initial_snapshot_ros_ns=scene.map_meta["initial_snapshot_ros_ns"],
        first_free_ledger_sha256=scene.map_meta["first_free_ledger_sha256"],
        measured_header_ns=scene.joint_ns,
        measured_receipt_ros_ns=int(joint["%time"]),
        measured_age_ms=(t - scene.joint_ns) / 1e6,
        command_receipt_ns=int(command["%time"]),
        command_rad_s=[float(command["field.data" + str(k)]) for k in range(7)],
        archive_checkpoint_sha256=binding["checkpoint_sha256"],
        archive_activation=binding["activation"],
        ordered_joints=list(scene.body.joints),
        q_measured=scene.q0,
        dq_measured=scene.dq,
        window_start_ros_ns=window["start_ros_ns"],
        window_end_ros_ns=window["end_ros_ns"],
        remaining_historical_window_ros_s=(window["end_ros_ns"] - t) * 1e-9,
        **cached,
    )


def search_rows(doc, domain, poses):
    rows = []
    for head in doc["heads"]:
        h = head["head"]
        meta = dict(head=h, frame=head["frame"], domain=domain)
        free = poses.add(head["best_unconstrained_q"], "best_optical_pose", **meta)
        allowed = (
            poses.add(head["best_admissible_q"], "best_fast_filter_pose", **meta)
            if head["best_admissible_q"] is not None
            else None
        )
        winners = [
            dict(
                pose_id=poses.add(
                    x["q"], "whole_cube_visible_endpoint", index=i, **meta
                ),
                **{k: v for k, v in x.items() if k != "q"},
            )
            for i, x in enumerate(head["endpoints"])
        ]
        rows.append(
            dict(
                **meta,
                evaluated_pose_rows=doc["counts"]["poses"],
                body_valid=doc["counts"]["body_valid"],
                optical_positive=doc["counts"]["positive"][h],
                body_optical_positive=doc["counts"]["body_positive"][h],
                los_tested=head["checked_los"],
                clear_endpoints=len(winners),
                best_unconstrained_G_m=head["best_unconstrained_G_m"],
                best_unconstrained_pose_id=free,
                best_fast_filter_G_m=head["best_admissible_G_m"],
                best_fast_filter_pose_id=allowed,
                endpoints=winners,
            )
        )
    if [r["head"] for r in rows] != list(range(8)):
        raise ValueError("All eight sensor frames must be present")
    return dict(
        domain=domain,
        seed=doc["seed"],
        rounds=doc["rounds"],
        q_min=doc["q_min"],
        q_max=doc["q_max"],
        counts=doc["counts"],
        heads=rows,
    )


def geometry_paths(roadmap, simulated, poses):
    routes = []
    if len(roadmap["routes"]) != len(roadmap["straight_edges"]):
        raise ValueError("Missing matched straight-edge attempt")
    for i, (route, edge) in enumerate(
        zip(roadmap["routes"], roadmap["straight_edges"])
    ):
        requested = poses.add(route["q_target"], "roadmap_requested", candidate=i)
        item = dict(
            candidate=i,
            requested_pose_id=requested,
            returned_route=route["returned_route"],
            straight_edge=edge,
            numeric_search=route["search"].get("diagnostics"),
        )
        if route["returned_route"]:
            path = route["search"]["route"]
            ids = [
                poses.add(q, "roadmap_waypoint", candidate=i, waypoint=j)
                for j, q in enumerate(path["waypoints"])
            ]
            actual = poses.add(path["terminal"], "roadmap_returned", candidate=i)
            if not ids:
                raise ValueError("Roadmap returned an empty path")
            assert_same_q(path["waypoints"][-1], path["terminal"])
            item.update(
                returned_pose_id=actual,
                waypoint_ids_after_initial_brake=ids,
                joint_inf_to_requested_rad=route["joint_distance_to_requested_inf"],
                returned_margins_m=route["whole_voxel_margins_at_returned_terminal_m"],
            )
        routes.append(item)
    model = dict(simulated)
    model["terminal_pose_id"] = poses.add(
        simulated["terminal_q"], "simulated_return_model_terminal"
    )
    model["route"] = [
        dict(
            pose_id=poses.add(s["q"], "simulated_return_waypoint", waypoint=i + 1),
            **{k: v for k, v in s.items() if k != "q"},
        )
        for i, s in enumerate(simulated["route"])
    ]
    return routes, model


def measure_poses(root, out, t, scene, catalog):
    qs = [p["q_rad"] for p in catalog.rows]
    d0 = audit_target_pose(root, t["tag"], qs, t["at_ns"], out.parent / "d0")
    margins, clearance = scene.margins(qs), scene.clearance(qs)
    admissible = valid(clearance)
    for i, row in enumerate(catalog.rows):
        sight = {
            int(h): scene.line_of_sight(qs[i], int(h))
            for h in np.flatnonzero(margins[i] >= 0)
        }
        clear_heads = [
            h
            for h, v in sight.items()
            if not any(
                v[k]
                for k in (
                    "center_self",
                    "corners_self",
                    "center_occupied",
                    "corners_occupied",
                )
            )
        ]
        row.update(
            margins_m=margins[i],
            fast_body_filter=bool(admissible[i]),
            fast_body_clearance=clearance[i],
            positive_head_los=sight,
            clear_positive_heads=clear_heads,
            d0=d0["poses"][i],
        )
    return d0["prior_measured_frames"]


def build_target(workspace, out, t, binary):
    i, tag = t["target"], t["tag"]
    files = {
        k: out / (k + "_" + str(i) + ".json")
        for k in ("pose", "component", "roadmap", "simulated", "separator", "native")
    }
    docs = {k: read(path) for k, path in files.items() if path.is_file()}
    p, component, roadmap = docs["pose"], docs["component"], docs["roadmap"]
    scene = FrozenObservation(workspace, t, binary)
    poses = Representatives()
    measured = poses.add(scene.q0, "measured_at_freeze")
    round3 = out.parent.parent / "612_round3"
    freeze = frozen_identity(
        workspace,
        t,
        scene,
        p,
        component,
        out.parent / "d0/evidence" / (tag + ".npz"),
        round3,
    )
    hist = historic_request(round3, t, poses)
    searches = [
        search_rows(p, "full_limits", poses),
        search_rows(component, "between_yaw_separators", poses),
    ]
    assert_same_q(roadmap["start"], scene.q0)
    stopped = poses.add(roadmap["stopped"], "measured_brake_projection")
    routes, simulated = geometry_paths(roadmap, docs["simulated"], poses)
    native = docs.get("native")
    if native and native["attempts"]:
        bound = native["native"]
        if (
            bound["model"] != freeze["archive_checkpoint_sha256"]
            or bound["activation"] != freeze["archive_activation"]
            or int(bound["first_command_receipt_ns"]) != freeze["command_receipt_ns"]
            or native["target"] != t
        ):
            raise ValueError(
                "Native replay does not match frozen source command, model or request"
            )
        assert_same_q(bound["first_command"], freeze["command_rad_s"])
    proofs = native_proofs(native, scene.q0, roadmap, scene.grid_sha, poses)
    reconstruct_curves(proofs, roadmap, scene.q0, scene.dq)
    observed = measure_poses(workspace, out, t, scene, poses)
    if observed != freeze["prior_measured_frames"]:
        raise ValueError("Endpoint audit used a different history cutoff")
    optical = 0
    for r in routes:
        if r["returned_route"]:
            row = poses.rows[r["returned_pose_id"]]
            if not np.allclose(
                r["returned_margins_m"], row["margins_m"], atol=2e-10, rtol=0
            ):
                raise ValueError("Returned endpoint margins changed")
            r["optical_heads_at_returned_pose"] = row["clear_positive_heads"]
            optical += bool(row["clear_positive_heads"])
        direct_heads = poses.rows[r["requested_pose_id"]]["clear_positive_heads"]
        r["direct_optical_heads_if_edge_passes"] = (
            direct_heads if r["straight_edge"]["passed"] else []
        )
        optical += bool(r["direct_optical_heads_if_edge_passes"])
    if native and (
        native["frozen_roadmap_inputs"] != len(routes)
        or native["optical_routes"] != optical
    ):
        raise ValueError(
            "Native search does not match the independently screened endpoint/path pairs"
        )
    if optical and (not native or native["stage"] != "finished"):
        raise ValueError("Native gate receipts are still pending for eligible routes")
    for item in proofs:
        if (
            item["head"]
            not in poses.rows[item["target_pose_id"]]["clear_positive_heads"]
        ):
            raise ValueError("Native route does not have a clear whole-cube endpoint")
    success = next((p for p in proofs if p["reached"]), None)
    if success:
        rep, head, role = (
            success["target_pose_id"],
            success["head"],
            "native_receipt_chain_endpoint",
        )
    else:
        options = [
            head
            for s in searches
            for head in s["heads"]
            if head["best_fast_filter_pose_id"] is not None
        ]
        winner = max(options, key=lambda h: h["best_fast_filter_G_m"])
        rep, head, role = (
            winner["best_fast_filter_pose_id"],
            winner["head"],
            "best_sampled_fast_filter_margin",
        )
    selected = poses.rows[rep]
    return dict(
        target=t,
        freeze=freeze,
        history=hist,
        searches=searches,
        separators=docs["separator"],
        files_sha256={k: sha(path) for k, path in files.items() if k in docs},
        measured_pose_id=measured,
        measured_brake_pose_id=stopped,
        geometric_routes=routes,
        simulated_finite_returns=simulated,
        independent_optical_route_count=optical,
        native_attempts=proofs,
        native=dict(
            stage=native["stage"],
            query_count=native.get("query_count", 0),
            provenance=native.get("native"),
        )
        if native
        else None,
        O1_frozen_native_path_found=bool(success),
        selected_representative=dict(
            pose_id=rep,
            head=head,
            frame=p["heads"][head]["frame"],
            role=role,
            G_m=float(selected["margins_m"][head]),
            q_rad=selected["q_rad"],
            d0=selected["d0"]["all_moving_links"],
        ),
        O2_historical_request_commits=len(hist["request"]["commits"]),
        O3_historical_verified_tof_packets=hist["request"]["verified_tof_packets"],
        O3_historical_echo=hist["request"]["echo"],
        representatives=poses.rows,
    )


def csv_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(val, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(val, (dict, list))
                    else val
                    for key, val in row.items()
                }
            )


def summarize(r):
    t, f, p = r["target"], r["freeze"], r["selected_representative"]
    a, b = r["searches"]
    visible = [
        q
        for q in r["representatives"]
        if q["clear_positive_heads"] and q["fast_body_filter"]
    ]
    never = [q["d0"]["all_moving_links"]["never_observed"] for q in visible]
    row = dict(
        target=t["target"],
        tag=t["tag"],
        voxel_center_m=t["center"],
        occurrences=t["occurrences"],
        request=t["request"],
        mode_epoch=t["epoch"],
        observation_token=t["token"],
        query_ros_ns=t["query_ns"],
        failure_ros_ns=t["at_ns"],
        historical_failure=t["failure"],
        measured_ros_ns=f["measured_header_ns"],
        prior_available_ray_packets=f["prior_available_packets"],
        target_state=f["target_map_state"],
        map_sha256=f["map_sha256"],
        full_limit_rows=a["counts"]["poses"],
        component_rows=b["counts"]["poses"],
        returned_roadmaps=sum(x["returned_route"] for x in r["geometric_routes"]),
        requested_roadmaps=len(r["geometric_routes"]),
        eligible_geometry_path_head_choices=r["independent_optical_route_count"],
        attempted_native_paths=len(r["native_attempts"]),
        O1_frozen_native_path_found=r["O1_frozen_native_path_found"],
        O2_historical_commits=r["O2_historical_request_commits"],
        O3_historical_verified_packets=r["O3_historical_verified_tof_packets"],
        representative_id=p["pose_id"],
        representative_role=p["role"],
        head=p["head"],
        frame=p["frame"],
        G_mm=p["G_m"] * 1000,
        q_rad=p["q_rad"],
        all_audited_poses=len(r["representatives"]),
        visible_body_filter_representatives=len(visible),
        visible_body_filter_distinct_at_10_decimal_rad=len(
            {tuple(round(v, 10) for v in q["q_rad"]) for q in visible}
        ),
        visible_representatives_without_never_surface_or_volume=sum(
            d["volume_cm3"] == 0 and d["max_depth_mm"] == 0 for d in never
        ),
        visible_representative_min_never_volume_cm3=min(
            (d["volume_cm3"] for d in never), default=None
        ),
    )
    for k in CLASSES:
        row.update({k + "_" + key: v for key, v in p["d0"][k].items()})
    return row


def render_markdown(records, summaries):
    lines = [
        "# 三个历史阻塞体素的冻结地图可观测性",
        "",
        "O1 衡量能否从失败时实测关节位置和速度，找到一条终点能看全该格、且每段通过现行 GCDF、精确 VBC、腕部占据检查的离线路线。O2 读取该次真实请求产生的签发。O3 读取历史记录中与该请求相符的有效 token、位姿和 ToF 包。",
        "",
        "|目标中心 (m)|历史申请与冻结 ROS 秒|全限位 / 限定肩部转角的姿态样本行|代表传感器 / 整格余量 (mm)|O1 通过路径 / 已逐段试验|O2 签发 / O3 匹配包|",
        "|---|---|---:|---|---:|---:|",
    ]
    for s in summaries:
        path_count = sum(
            a["reached"] for a in records[s["target"] - 1]["native_attempts"]
        )
        lines.append(
            "|{}|{} #{} / {:.3f}|{} / {}|{} / {:+.3f}|{} / {}|{} / {}|".format(
                s["voxel_center_m"],
                s["tag"],
                s["request"],
                s["failure_ros_ns"] * 1e-9,
                s["full_limit_rows"],
                s["component_rows"],
                s["frame"],
                s["G_mm"],
                path_count,
                s["attempted_native_paths"],
                s["O2_historical_commits"],
                s["O3_historical_verified_packets"],
            )
        )
    lines.extend(
        [
            "",
            "每组的七维限位搜索各自可能重复采样同一姿态。每头分别统计，两个域和八个头之间均有重叠。通过整格视野后，对格中心和八个角点分别检查机体与地图已占据格的遮挡。余量为到保守视锥六个平面的最小有符号距离，已计入 10 mm 视野余量。实际传感器回波另查原始 ToF 包。",
            "",
            "|代表姿态|七个关节角 (rad)|源窗冻结时已收到的射线包|",
            "|---|---|---:|",
        ]
    )
    for r in records:
        p = r["selected_representative"]
        angles = ", ".join(f"{q:.6f}" for q in p["q_rad"])
        lines.append(
            f"|#{r['target']['target']} / q{p['pose_id']}|{angles}|{r['freeze']['prior_available_packets']}|"
        )
    lines.extend(
        [
            "",
            "|代表姿态|self_swept (体积 cm³ / 深度 mm)|tof_partial (体积 cm³ / 深度 mm)|never_observed (体积 cm³ / 深度 mm)|",
            "|---|---|---|---|",
        ]
    )
    for r in records:
        rep = r["selected_representative"]
        fields = []
        for k in CLASSES:
            c = rep["d0"][k]
            fields.append(
                f"{c['volume_cm3']:.3f} / {c['max_depth_mm']:.3f}–{c['depth_upper_mm']:.3f}"
            )
        lines.append(
            "|#{} / q{}|{}|".format(
                r["target"]["target"], rep["pose_id"], "|".join(fields)
            )
        )
    lines.extend(
        [
            "",
            "这些数值均在源窗冻结瞬间复算。历史自身占据与原始射线证据均截至失败时刻。三类体积用同一世界位置的 5 mm 子格中心计数，汇总行取所有运动连杆几何的并集。深度区间下界来自真实 URDF 表面见证，上界来自同格几何。",
            "",
        ]
    )
    for r in records:
        t = r["target"]
        n = t["target"]
        if r["O1_frozen_native_path_found"]:
            s = summaries[n - 1]
            lines.append(
                f"- #{n} 的代表姿态中，{s['visible_body_filter_representatives']} 组原始关节数值同时满足机体快筛和整格可见，按每关节 1e-10 rad 合并后为 {s['visible_body_filter_distinct_at_10_decimal_rad']} 个。其 never_observed 的最小体积为 {s['visible_representative_min_never_volume_cm3']:.3f} cm³。该范围只覆盖已保存的代表姿态。"
            )
            for attempt in r["native_attempts"]:
                if attempt["reached"]:
                    lines.append(
                        f"- #{n} 的原生数值路线返回了候选 {attempt['candidate']} 的终点，S{attempt['head']} 是该终点的 ToF 传感器编号。初始实测刹车和随后 {attempt['passed_movements']} 段均取得同 stamp 的原生 GCDF 约束和精确 VBC 收据。重建动作时间为 {attempt['reconstructed_whole_schedule_s']:.3f} 秒，含每段保持。源窗口在冻结时尚余 {r['freeze']['remaining_historical_window_ros_s']:.3f} ROS 秒。"
                    )
                else:
                    failed = next(s for s in attempt["receipts"] if not s["passed"])
                    witness = failed["vbc"]["leading_witness"]
                    lines.append(
                        f"- #{n} 的候选 {attempt['candidate']} 在第 {failed['segment']} 段被拒。VBC 给出 {failed['vbc']['reason']}。首个证据为 {witness[0]['source_collision_name'] if witness else '空'}，完整坐标、扫掠时间和置信度见逐段表。"
                    )
        else:
            s = max(
                h["best_fast_filter_G_m"] for v in r["searches"] for h in v["heads"]
            )
            lines.append(
                f"- #{n} 采样中，满足机体快筛的最大整格视野余量为 {1000 * s:.3f} mm。几何返回路径未达到整格可见终点，进入原生逐段检查的路径数为 {len(r['native_attempts'])}。有限姿态和路线搜索仍留有未采样的连续关节空间。"
            )
    lines.extend(
        [
            "",
            "原生收据来自私有 ROS 重放，使用历史参数、模型与冻结地图。首段采用实测位置、速度和控制指令，后续关节状态按各段理想起始保持提供。每段的轨迹 stamp 是重放关联标识。原始请求的 token、实际签发和匹配 ToF 包独立列示。S0 对完整 UNKNOWN 方格审核。",
            "",
            "每头的采样及视线计数见 [search_heads.csv](search_heads.csv)。路线筛选和查无可行终点的定位见 [geometry_paths.csv](geometry_paths.csv)。[native_segments.csv](native_segments.csv) 给出每段审核和制动收据，[representative_d0.csv](representative_d0.csv) 给出每个候选和运动连杆的分栏审核。三个 dossier JSON 保存原始身份、关节角、地图哈希、模拟回波分支和所有收据。",
            "",
        ]
    )
    return "\n".join(lines)


def publish(out, records):
    rows = [summarize(r) for r in records]
    csv_table(out / "feasibility_summary.csv", rows)
    heads, geometry, segments, d0 = [], [], [], []
    for r in records:
        n = r["target"]["target"]
        for s in r["searches"]:
            for h in s["heads"]:
                heads.append(
                    dict(
                        target=n,
                        **{k: v for k, v in h.items() if k != "endpoints"},
                        clear_pose_ids=[x["pose_id"] for x in h["endpoints"]],
                    )
                )
        for g in r["geometric_routes"]:
            edge = g["straight_edge"]
            geometry.append(
                dict(
                    target=n,
                    candidate=g["candidate"],
                    requested_pose_id=g["requested_pose_id"],
                    returned_route=g["returned_route"],
                    returned_pose_id=g.get("returned_pose_id"),
                    route_waypoints=g.get("waypoint_ids_after_initial_brake", []),
                    returned_visible_heads=g.get("optical_heads_at_returned_pose", []),
                    returned_margins_m=g.get("returned_margins_m"),
                    straight_passed=edge["passed"],
                    straight_samples=edge["samples"],
                    first_invalid_sample=edge.get("first_invalid_sample"),
                    limiting_center_m=edge.get("limiting_center"),
                    first_invalid_clearance=edge.get("clearance"),
                    direct_visible_heads=g["direct_optical_heads_if_edge_passes"],
                    native_attempts=[
                        dict(
                            method=a["method"],
                            head=a["head"],
                            reached=a["reached"],
                            movements=a["attempted_movements"],
                        )
                        for a in r["native_attempts"]
                        if a["candidate"] == g["candidate"]
                    ],
                )
            )
        for chain in r["native_attempts"]:
            for s in chain["receipts"]:
                v = s["vbc"]
                segments.append(
                    dict(
                        target=n,
                        candidate=chain["candidate"],
                        method=chain["method"],
                        head=chain["head"],
                        phase=s["phase"],
                        segment=s["segment"],
                        curve_stamp_ns=s["stamp"],
                        vbc_stamp_ns=v["stamp"],
                        replay_session=v["session"],
                        replay_sequence=v["sequence"],
                        occupied_gcdf_margin_m=r["native"]["provenance"][
                            "occupied_gcdf_margin_m"
                        ],
                        q0=s["q0"],
                        q1=s["q1"],
                        endpoint_pose_id=s["endpoint_pose_id"],
                        passed=s["passed"],
                        native_gcdf_pairs=s["pairs"],
                        occupied_pairs=s["occupied_pairs"],
                        hard_learned_min_m=s["hard_learned_min"],
                        occupied_volume_min_m=s["occupied_volume_min_m"],
                        occupied_volume_rejects=s["occupied_volume_rejects"],
                        final_gcdf_pass=s["final_gcdf_pass"],
                        wrist_occupied_cells=s["wrist_occupied_cells"],
                        vbc_success=v["success"],
                        vbc_violation=v["violation"],
                        vbc_count=v["n"],
                        vbc_reason=v["reason"],
                        vbc_leading_witness=v["leading_witness"],
                        **s["reconstructed_curve"],
                    )
                )
        for p in r["representatives"]:
            for link, cats in p["d0"].items():
                d = dict(
                    target=n,
                    pose_id=p["pose_id"],
                    role_refs=p["sources"],
                    q_rad=p["q_rad"],
                    link=link,
                )
                for name in CLASSES:
                    d.update({name + "_" + k: v for k, v in cats[name].items()})
                d0.append(d)
    for name, table in (
        ("search_heads", heads),
        ("geometry_paths", geometry),
        ("native_segments", segments),
        ("representative_d0", d0),
    ):
        csv_table(out / (name + ".csv"), table)
    for r in records:
        save(out / ("dossier_" + str(r["target"]["target"]) + ".json"), r)
    (out / "feasibility_report.md").write_text(render_markdown(records, rows))
    names = (
        "feasibility_report.md",
        "feasibility_summary.csv",
        "search_heads.csv",
        "geometry_paths.csv",
        "native_segments.csv",
        "representative_d0.csv",
    )
    names += tuple("dossier_" + str(r["target"]["target"]) + ".json" for r in records)
    save(
        out / "feasibility_report.json",
        dict(
            targets=rows,
            data_sha256={name: sha(out / name) for name in names},
            O1={
                "found": sum(r["O1_frozen_native_path_found"] for r in records),
                "eligible_geometry_path_count_unit": "one method and endpoint with at least one geometrically valid head. The native search submits the first qualifying head per method.",
                "negative_scope": "finite two-domain sampling and explicitly screened geometric routes, without a completeness theorem",
            },
            O2="Historical signed segments tied to this exact observation request.",
            O3="Historical verified ToF packets tied to this request.",
            S0="5 mm center-volume estimate in cm3. Depth in mm is verified URDF surface lower witness to analytic upper bound inside a 50 mm UNKNOWN cube. Freeze uses only earlier measured body and available raw rays.",
            curve_hash="SHA256 of C-order little-endian float64 rows [t, q(7), dq(7), ddq(7)] regenerated from the private replay generator. Native stamps associate receipts with these independently reconstructed curves.",
            source_sha256={
                n: sha(Path(__file__).with_name(n))
                for n in (
                    "report_observation_feasibility.py",
                    "observation_feasibility.py",
                    "observation_native_replay.py",
                    "observation_routes.py",
                    "observation_pose_geometry.cpp",
                    "audit_volumetric_unknown.py",
                    "volumetric_unknown_kernel.cpp",
                )
            },
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.workspace.resolve()
    out = args.output.resolve() if args.output else root / CASE / "612_round4/d3"
    targets = read(out / "selected_targets.json")
    if [t["target"] for t in targets] != [1, 2, 3]:
        raise ValueError("Expected the three preselected targets")
    binary = kernel(root, root / ".runtime_tmp/c614d3")
    records = [build_target(root, out, t, binary) for t in targets]
    # Normalize NumPy values just once before rendering tables and the report.
    records = json.loads(
        json.dumps(
            records,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item(),
            allow_nan=False,
        )
    )
    publish(out, records)


if __name__ == "__main__":
    main()
