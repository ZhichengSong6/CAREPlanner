"""Replay rejected wire trajectories and their native SCP linearization on the recorded grids."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rosbag
import rospy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from c1_hold_timeline import fields
from c4_validate_solver import NAMES, NativeReferenceAudit, sha
from c_intervention_provenance import file_hash
from signed_path_clearance import SignedGeometry
from score_speed_stops import native_segments
from slow_motion_attribution import messages
from unified_margin import LINKS, UnifiedMargin


def wire(row):
    n, remainder = divmod(len(row) - 11, 22)
    if remainder or n < 2 or tuple(row[4:11]) != NAMES:
        raise ValueError("Incomplete trajectory wire or unexpected joint order")
    msg = JointTrajectory()
    ns = int(row[2])
    msg.header.stamp = rospy.Time(ns // 10**9, ns % 10**9)
    msg.header.frame_id = row[3]
    msg.header.seq = int(row[1])
    msg.joint_names = list(NAMES)
    for i in range(n):
        start = 11 + 22 * i
        p = JointTrajectoryPoint()
        p.positions = list(map(float, row[start : start + 7]))
        p.velocities = list(map(float, row[start + 7 : start + 14]))
        p.accelerations = list(map(float, row[start + 14 : start + 21]))
        t = int(row[start + 21])
        p.time_from_start = rospy.Duration(t // 10**9, t % 10**9)
        msg.points.append(p)
    return msg


def wires(archive, name, wanted):
    out = {}
    with archive.open("run/" + name + ".csv") as f:
        for row in csv.reader(io.TextIOWrapper(f)):
            if row and row[0].isdigit() and int(row[2]) in wanted:
                msg = wire(row)
                if int(row[2]) in out and out[int(row[2])] != msg:
                    raise ValueError("Conflicting trajectory with same source stamp")
                out[int(row[2])] = msg
    return out


def outcome(checker, msg):
    try:
        checker.check_trajectory(msg)
        return "pass"
    except ValueError as error:
        return str(error)


def grid_payload(cloud):
    dims = np.array([cloud.height, cloud.width, cloud.fields[4].count], np.int32)
    meta = np.frombuffer(cloud.data, dtype="<f8", count=4)
    packed = np.frombuffer(cloud.data, np.uint8).reshape(
        cloud.height, cloud.width, cloud.point_step
    )
    state = np.ascontiguousarray(packed[:, :, cloud.fields[4].offset :].ravel())
    if state.size != int(np.prod(dims)):
        raise ValueError("Original tracking grid dimensions disagree with payload")
    return (
        state,
        dims,
        np.ascontiguousarray(meta[:3]),
        float(meta[3]),
        cloud.header.stamp.to_nsec(),
    )


def inversion(table, link, gap, half_dt):
    _, max_speed, bins = table.rows[link]
    limit = 0.0
    for edge, row in zip(table.edges, bins):
        if row is None or gap < row.r_m:
            break
        end = min(edge, max_speed)
        inside = (gap - row.r_m) / half_dt if half_dt else end
        limit = max(limit, min(end, inside))
        if inside < end or end == max_speed:
            break
    return limit


def native_interval_witness(table, link, msg, stamp_s, primitive_levers):
    q = np.array([p.positions for p in msg.points])
    v = np.array([p.velocities for p in msg.points])
    times = np.array([p.time_from_start.to_sec() for p in msg.points])
    knot, curvature, left, right = native_segments(q, v, times, primitive_levers)
    dt = np.diff(times)[knot]
    starts = times[knot] + left * dt
    ix = int(np.argmin(abs(starts - stamp_s)))
    # VBC serializes sweep_time_s at the stream's default six significant digits.
    if abs(starts[ix] - stamp_s) > max(5e-7, 1e-5 * abs(stamp_s)):
        raise ValueError("Final wire does not contain the source sweep interval")
    k = int(knot[ix])
    h = dt[ix]
    delta = q[k + 1] - q[k]
    v0 = (delta + (4.0 - 8.0 * left[ix]) * curvature[ix]) / h
    v1 = (delta + (4.0 - 8.0 * right[ix]) * curvature[ix]) / h
    components = np.maximum(abs(v0), abs(v1))
    if ix == 0:
        components = np.maximum(components, abs(v[0]))
    if ix == len(knot) - 1:
        components = np.maximum(components, abs(v[-1]))
    levers = table.rows[link][0]
    native_speed = float(components @ levers)
    end0 = float(abs(v0) @ levers)
    end1 = float(abs(v1) @ levers)
    final_margin = table.at_speed(link, native_speed)
    end_margin = table.at_speed(link, max(end0, end1))
    return dict(
        knot_index=k,
        start_s=float(starts[ix]),
        end_s=float(times[k] + right[ix] * h),
        derivative_left_rad_s=v0.tolist(),
        derivative_right_rad_s=v1.tolist(),
        left_speed_mps=end0,
        right_speed_mps=end1,
        interval_componentwise_speed_mps=native_speed,
        separate_endpoints_reserve_m=end_margin.r_m,
        interval_reserve_m=final_margin.r_m,
        interval_stop_m=final_margin.s_m,
        mixed_components_select_larger_bin=final_margin.r_m > end_margin.r_m + 1e-12,
    )


def control_limits(checker, table, reference, raw, link):
    # Nodal mode at these deployments: raw node k+1 carries the velocity
    # variable for interval k. Query extra poses appended for GCDF are not SCP knots.
    nq = len(raw.points)
    knots = reference.points[:nq]
    if len(knots) != nq or nq < 2:
        raise ValueError("linearization does not contain each solver knot")
    q = np.array([p.positions for p in knots])
    qraw = np.array([p.positions for p in raw.points])
    distances = checker.distances(q)[:, LINKS.index(link)]
    t = np.array([p.time_from_start.to_sec() for p in knots])
    dt = t[1] - t[0]
    if not np.allclose(np.diff(t), dt, rtol=0, atol=1e-8):
        raise ValueError("unexpected nonuniform SCP spacing")
    limits = np.array(
        [
            inversion(table, link, np.min(distances[k : min(nq, k + 3)]), 0.5 * dt)
            for k in range(nq - 1)
        ]
    )
    lever = table.rows[link][0]
    velocities = np.array([np.dot(lever, np.abs(p.velocities)) for p in raw.points[1:]])
    diff = velocities - limits
    k = int(diff.argmax())
    all_knots = np.abs(np.array([p.velocities for p in raw.points]))
    native_joint_max = np.maximum(all_knots[:-1], all_knots[1:]) @ lever
    interval_caps = np.array(
        [
            inversion(table, link, min(a, b), 0.5 * dt)
            for a, b in zip(distances, distances[1:])
        ]
    )
    interval_delta = native_joint_max - interval_caps
    return dict(
        qbar_minus_published_max_rad=float(np.max(np.abs(q - qraw))),
        min_qbar_witness_link_distance_m=float(np.min(distances)),
        max_wire_over_solver_limit_mps=float(diff[k]),
        most_excess_knot=k + 1,
        wire_speed_at_knot_mps=float(velocities[k]),
        solver_limit_for_knot_mps=float(limits[k]),
        same_link_limit_by_interval_mps=limits.tolist(),
        wire_variable_speed_by_interval_mps=velocities.tolist(),
        corrected_cap_by_interval_mps=interval_caps.tolist(),
        wire_joint_max_by_interval_mps=native_joint_max.tolist(),
        max_wire_over_corrected_cap_mps=float(np.max(interval_delta)),
        violates_corrected_rows=bool(np.max(interval_delta) > 1e-6),
        raw_to_physical_limit_test="Uses physical upper bound before QP numerical tightening. Positive excess above 1e-6 is beyond the reconstructed unshrunk bound, conditional on the issuing QP identity.",
    )


def select_query(summary, solver, plan, raw_stamp):
    qs = {
        int(s["query_stamp_ns"])
        for t, s in summary
        if t <= raw_stamp
        and s.get("plan_seq") == str(plan)
        and s.get("event") == "cdf_query_armed"
        and s.get("query_stamp_ns", "").isdigit()
    }
    matches = [
        s for s in solver if int(s["query_ns"]) in qs and s["logged_ns"] <= raw_stamp
    ]
    return max(
        matches, key=lambda s: (int(s["query_ns"]), s["logged_ns"]), default=None
    )


def collect(root, directory, tag, limit=None):
    rt = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    bag = next(rt.glob("outputs/*/*live_" + tag + "/run/geometry_observations.bag"))
    arc = next(rt.glob("*live_" + tag + ".zip"))
    original = json.loads((directory / "c4" / (tag + ".json")).read_bytes())
    rejected = [
        s
        for s in original["terminal_records"]
        if s["class"].startswith("dynamic_margin/")
    ]
    if limit is not None:
        rejected = rejected[:limit]
    logs = sorted(
        (rt / "outputs/cdf_model_ab" / (tag + "_ros_logs")).rglob("rosout.log*")
    )
    sol = []
    from decimal import Decimal

    for path in logs:
        with path.open(errors="replace") as f:
            for l in f:
                if " /local_sparse_scp_planner_node " in l and "[SOLVER_MARGIN]" in l:
                    s = fields(l.partition("[SOLVER_MARGIN]")[2])
                    if "query_ns" in s:
                        sol.append(
                            dict(s, logged_ns=int(Decimal(l.split(" ", 1)[0]) * 10**9))
                        )
    with ZipFile(arc) as z:
        local = list(messages(z, "local_planner_summary"))
        audrep = defaultdict(list)
        for t, report in messages(z, "candidate_vbc_summary"):
            if report.get("unified_check") in (
                "tracking_clearance",
                "monitor_infeasible",
            ):
                audrep[report.get("trajectory_stamp_ns")].append((t, report))
        outcome_by_raw = {
            s.get("audited_trajectory_stamp_ns"): s
            for _, s in messages(z, "verification_outcome")
        }
        raw = wires(
            z,
            "raw_candidate_trajectory",
            {int(row["raw_stamp_ns"]) for row in rejected},
        )
        audited = wires(
            z,
            "audited_candidate_trajectory",
            {int(row["audited_stamp_ns"]) for row in rejected},
        )
        owners = [
            select_query(local, sol, row["plan"], int(row["raw_stamp_ns"]))
            for row in rejected
        ]
        queries = wires(
            z, "local_gcdf_query", {int(s["query_ns"]) for s in owners if s}
        )
    finalids = {int(row["witness"]["map_stamp_ns"]) for row in rejected}
    need = finalids | {int(s["map_ns"]) for s in owners if s}
    maps = {}
    map_hashes = {}
    with rosbag.Bag(str(bag)) as b:
        for _, cloud, _ in b.read_messages(
            topics=["/care_planner/confidence_map/tracking_evidence"]
        ):
            ns = cloud.header.stamp.to_nsec()
            if ns in need:
                grid = grid_payload(cloud)
                digest = sha256(grid[0].tobytes()).hexdigest()
                if ns in map_hashes and map_hashes[ns] != digest:
                    raise ValueError("ambiguous source map stamp")
                maps[ns] = grid
                map_hashes[ns] = digest
    study = directory.parent.parent
    envelope = study / "612_round9/i1/g2_measured_brake_envelope.json"
    old = study / "612_round5/e1/tracking_envelope.json"
    collision = rt / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    kin = rt / "src/arm_description/urdf/Arm.urdf"
    library = root / ".runtime_tmp/c619_i2_final/libcare_certified_reference.so"
    os.environ.update(
        CARE_BRAKE_START_ENVELOPE_FILE=str(envelope),
        CARE_TRACKING_ENVELOPE_FILE=str(old),
        CARE_CERTIFIED_KINEMATIC_URDF=str(kin),
        CARE_CERTIFIED_REFERENCE_LIBRARY=str(library),
        CARE_PHASE_ENVELOPE="false",
        CARE_KNOWN_GROUND_ENABLED="false",
        CARE_UNKNOWN_HARD_FLOOR_M=".005",
    )
    checker = NativeReferenceAudit(str(collision), sha(envelope))
    table = UnifiedMargin.load(envelope, collision, NAMES)
    geometry = SignedGeometry(rt, root)
    primitive_levers = geometry.lever[[p["link"] in LINKS for p in geometry.primitives]]
    result = []
    for original, owner in zip(rejected, owners):
        rs = int(original["raw_stamp_ns"])
        au = int(original["audited_stamp_ns"])
        w = original["witness"]
        matching = [
            r
            for _, r in audrep.get(str(au), [])
            if r.get("map_stamp_ns") == w["map_stamp_ns"]
            and r["unified_check"] == w["unified_check"]
        ]
        if not matching:
            raise ValueError("No original VBC witness for transaction " + str(au))
        audit = matching[-1]
        ver = outcome_by_raw[str(au)]
        t = float(audit["sweep_time_s"])
        prefix = float(
            ver.get("planned_prefix_s", "nan")
            if ver.get("verification_view") == "repair_prefix_brake_hold"
            else ver.get("task_execution_prefix_s", "nan")
        )
        if not math.isfinite(prefix):
            end = float(ver.get("constructed_executable_duration_s", "nan"))
            brake = float(ver.get("brake_duration_s", "nan"))
            # The final hold is an actual constant joint-position run. Recover
            # braking start only when its positive duration is explicitly known.
            if au in audited and math.isfinite(end) and math.isfinite(brake):
                points = audited[au].points
                last = points[-1].positions
                k = len(points) - 1
                while k > 0 and np.array_equal(points[k - 1].positions, last):
                    k -= 1
                prefix = points[k].time_from_start.to_sec() - brake
        prefix = prefix if math.isfinite(prefix) and prefix >= 0 else None
        row = dict(
            plan=original["plan"],
            raw_ns=rs,
            audited_ns=au,
            session=original["session"],
            transaction=original["transaction"],
            final_witness=w,
            final_native_subcondition=audit.get("native_state_subcondition"),
            measured_joint_stamp_ns=audit.get("native_joint_stamp_ns"),
            final_time_s=t,
            prefix_s=prefix,
            final_location=(
                "measured_start"
                if audit.get("native_state_subcondition") == "measured_frame_check"
                else "unknown_prefix"
                if prefix is None
                else "motion_prefix"
                if t < prefix - 1e-9
                else "brake_or_hold"
            ),
            final_map_ns=int(w["map_stamp_ns"]),
            solver_iteration=owner,
        )
        result.append(row)
        if rs not in raw or au not in audited:
            row["missing_wire"] = [
                k for k, v in (("raw", rs in raw), ("audited", au in audited)) if not v
            ]
            continue
        raw_msg, final_msg = raw[rs], audited[au]
        if audit.get("native_state_subcondition", "").startswith("path_"):
            native = native_interval_witness(
                table, w["unified_link"], final_msg, t, primitive_levers
            )
            row["native_interval"] = native
            native["matches_recorded_reserve"] = (
                abs(
                    native["interval_reserve_m"]
                    - float(w["unified_planning_reserve_m"])
                )
                < 1e-11
            )
            native["matches_recorded_stop"] = (
                abs(
                    native["interval_stop_m"]
                    - (
                        float(w["unified_distance_lower_m"])
                        - float(w["unified_predicted_min_m"])
                    )
                )
                < 1e-11
            )
        row["raw_points"] = len(raw_msg.points)
        row["audited_points"] = len(final_msg.points)
        row["rebase_shift_max_rad"] = (
            float(ver.get("handoff_rebase_shift_inf", "0"))
            if ver.get("handoff_rebase_shift_inf", "0") not in ("nan", "None")
            else None
        )

        def replay(grid, rx, fx):
            checker.set_grid(*grid)
            return dict(raw=outcome(checker, rx), audited=outcome(checker, fx))

        m = row["final_map_ns"]
        if m in maps:
            row["on_final_grid"] = replay(maps[m], raw_msg, final_msg)
        sm = int(owner["map_ns"]) if owner else None
        qt = int(owner["query_ns"]) if owner else None
        if sm not in maps or qt not in queries:
            continue
        if m in maps:
            cell = tuple(map(int, w["blocker_cell"].split(",")))
            delta = np.flatnonzero(maps[sm][0] != maps[m][0])
            row["whole_map_changed_cells"] = int(len(delta))
            row["witness_cell_solver_state"] = int(
                maps[sm][0].reshape(tuple(maps[sm][1]))[cell]
            )
            row["witness_cell_final_state"] = int(
                maps[m][0].reshape(tuple(maps[m][1]))[cell]
            )
        if m in maps and map_hashes[m] == map_hashes[sm]:
            row["on_solver_grid"] = row["on_final_grid"]
            checker.set_grid(*maps[sm])
        else:
            row["on_solver_grid"] = replay(maps[sm], raw_msg, final_msg)
        row["solver_knot_test"] = control_limits(
            checker, table, queries[qt], raw_msg, w["unified_link"]
        )
        row["local_events_near_emission"] = [
            s["event"]
            for t_, s in local
            if s.get("plan_seq") == str(row["plan"]) and abs(t_ - rs) <= 5_000_000
        ]
    counts = Counter()
    for r in result:
        counts["refused"] += 1
        counts["native/" + str(r["final_native_subcondition"])] += 1
        counts["phase/" + r["final_location"]] += 1
        on = r.get("on_final_grid", {})
        if on:
            counts["raw/" + on["raw"].split()[0]] += 1
            counts["audited/" + on["audited"].split()[0]] += 1
            counts["final_wire_pure_check_same_class"] += (
                on["audited"].split()[0] == r["final_native_subcondition"]
            )
            counts["raw_pass_audited_fail"] += (
                on["raw"] == "pass" and on["audited"] != "pass"
            )
        if "whole_map_changed_cells" in r:
            counts["same_full_map"] += r["whole_map_changed_cells"] == 0
        if "witness_cell_solver_state" in r:
            counts["same_witness_cell_state"] += (
                r["witness_cell_solver_state"] == r["witness_cell_final_state"]
            )
        if "solver_knot_test" in r:
            counts["solver_emitted_speed_above_physical_map_limit"] += (
                r["solver_knot_test"]["max_wire_over_solver_limit_mps"] > 1e-6
            )
            counts["solver_knot_test"] += 1
            counts["old_wire_fails_new_qp_constraint_on_terminal_link"] += r[
                "solver_knot_test"
            ]["violates_corrected_rows"]
        if "native_interval" in r:
            model = r["native_interval"]
            counts["reconstructed_native_interval_reserve_matches"] += model[
                "matches_recorded_reserve"
            ]
            counts["reconstructed_native_interval_stop_matches"] += model[
                "matches_recorded_stop"
            ]
            counts["terminal_witness_mixed_components_select_larger_bin"] += model[
                "mixed_components_select_larger_bin"
            ]
    return dict(
        tag=tag,
        records=result,
        counts=dict(counts),
        map_state_sha256_by_ns=map_hashes,
        input_archive_sha256=sha(arc),
        source_paths={"archive": str(arc), "tracking_map_bag": str(bag)},
        native_reference_sha256=file_hash(library),
        table_sha256=table.sha256,
        urdf_sha256=file_hash(collision),
        scope="Separated native measured-start and continuous-reference outcomes. Reference-only replay applies the same per-interval motion, stop and signing geometry to each recorded raw/audited wire. The original shared source maps are matched on ROS stamp. Last solver query is constrained to a native cdf_query_armed of the same plan before the raw publication; retained candidates can originate from an earlier solve. Grid states: 0 UNKNOWN, 1 FREE, 2 OCCUPIED.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("tags", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--probe-output", type=Path)
    a = p.parse_args()
    for tag in a.tags:
        scored = collect(a.root, a.directory, tag, a.limit)
        out = a.probe_output or a.directory / "c4_sample_comparison" / (tag + ".json")
        if a.limit is not None and not a.probe_output:
            raise ValueError("partial probe requires separate output")
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_text(
            json.dumps(scored, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        print(tag, scored["counts"], flush=True)
