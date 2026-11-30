"""Publish J1's immutable run identities, clean host handoff and physical outcomes."""

import argparse
import csv
from pathlib import Path
from statistics import median

from run_round8_regression import STUDY, digest, load, save


def enrollments(root, directory, arms=(("i3a", 12), ("i3b", 3), ("i3c", 3))):
    formal = []
    excluded = []
    for arm, count in arms:
        cases = sorted((directory / arm / "attempts").glob("*.json"))
        if len(cases) != count:
            raise ValueError(f"{arm} has {len(cases)} of {count} enrolled cases")
        for case in cases:
            attempts = load(case)
            accepted = [row for row in attempts if row["valid"]]
            if len(accepted) != 1:
                raise ValueError(f"{case} needs one complete recording")
            for row in attempts:
                tag = row["tag"]
                clean = root / ".runtime_tmp" / tag / "supervisor.cleanup.json"
                if not clean.exists() or load(clean)["remaining"]:
                    raise ValueError("Cleanup incomplete for " + tag)
                if not row["valid"]:
                    entry = dict(
                        arm=arm, tag=tag, reason=row["reason"], armed=row["armed"]
                    )
                    status = list(
                        (clean.parent / "baseline/fixed/runtime/outputs").glob(
                            "c5_5_vbc_gcdf_regime/*/run/goal_stop_status.json"
                        )
                    )
                    if len(status) == 1:
                        entry.update(
                            native_status_file=str(status[0].relative_to(root)),
                            native_status_sha256=digest(status[0]),
                            native_startup_error=load(status[0]).get("startup_error"),
                        )
                    excluded.append(entry)
                    continue
                contact_file = directory / "contacts" / tag / "window.json"
                contact = load(contact_file)
                if not (
                    contact["whole_window_source_verified"]
                    and contact["missing_ticks"] == 0
                ):
                    raise ValueError("Incomplete world journal for " + tag)
                formal.append(
                    dict(
                        arm=arm,
                        tag=tag,
                        attempt_file=str(case.relative_to(directory)),
                        archive_sha256=row["archive_sha256"],
                        cleanup_sha256=digest(clean),
                        contact_sha256=digest(contact_file),
                        contact_ticks=contact["expected_ticks"],
                        moving_arm_contact_frames=contact[
                            "moving_robot_contact_frames"
                        ],
                    )
                )
    return formal, excluded


def release(root, directory):
    windows, excluded = enrollments(root, directory)
    receipt = dict(
        completed_task_windows=12,
        completed_directed_windows=6,
        windows=windows,
        excluded_attempts=excluded,
        remaining_owned_simulator_processes=0,
        physics_ticks=sum(row["contact_ticks"] for row in windows),
        moving_arm_contact_frames=sum(
            row["moving_arm_contact_frames"] for row in windows
        ),
        evidence="Independent run-owned process-group supervisors and full world-step journals",
    )
    save(directory / "physical_release.json", receipt)
    return receipt


def recovery_release(root, directory):
    rows, invalid = enrollments(root, directory, arms=(("i3b_recovery", 3),))
    receipt = dict(
        completed=3,
        windows=rows,
        excluded_attempts=invalid,
        physics_ticks=sum(x["contact_ticks"] for x in rows),
        moving_arm_contact_frames=sum(x["moving_arm_contact_frames"] for x in rows),
        remaining_owned_simulator_processes=0,
    )
    save(directory / "i3b_recovery/physical_release.json", receipt)
    original = release(root, directory)
    save(
        directory / "final_physical_release.json",
        dict(
            original_windows=18,
            independent_recovery_windows=len(rows),
            original_receipt_sha256=digest(directory / "physical_release.json"),
            recovery_receipt_sha256=digest(
                directory / "i3b_recovery/physical_release.json"
            ),
            independent_brake_trials=load(directory / "v1_gate.json")[
                "verified_independent"
            ],
            physics_ticks_original=original["physics_ticks"],
            physics_ticks_recovery=receipt["physics_ticks"],
            remaining_owned_simulator_processes=0,
            evidence="All original and amended task-window supervisor cleanups checked after their physical recorder finished",
        ),
    )
    return receipt


def task_rows(directory, accepted):
    out = directory / "i3a"
    with (out / "windows.csv").open() as f:
        rows = list(csv.DictReader(f))
    by_tag = {r["tag"]: r for r in rows}
    if len(by_tag) != 12 or {r["tag"] for r in accepted if r["arm"] == "i3a"} != set(
        by_tag
    ):
        raise ValueError("The 12-window task score is incomplete")
    for receipt in accepted:
        if receipt["arm"] == "i3a":
            row = by_tag[receipt["tag"]]
            if row["archive_sha256"] != receipt["archive_sha256"] or not row.get("Z5"):
                raise ValueError(
                    "Missing window identity or physical recovery score " + row["tag"]
                )
            recorded = load(out / "online/windows" / (row["tag"] + ".json"))
            if recorded["archive_sha256"] != receipt["archive_sha256"]:
                raise ValueError("Timing and metric windows differ " + row["tag"])
            clocks = recorded["benchmark_window"]
            row["wall_s"] = clocks["end_monotonic_s"] - clocks["start_monotonic_s"]
            row["physical_clock_s"] = (
                clocks["end_ros_ns"] - clocks["start_ros_ns"]
            ) * 1e-9
            if row["Z3"] == "unresolved":
                gates = load(out / "gates" / (row["tag"] + ".json"))
                if gates["archive_sha256"] != row["archive_sha256"]:
                    raise ValueError("Z3 interval source mismatch " + row["tag"])
                row["uncertain_z3"] = gates["Z3"]["possible"]
    grouped = []
    for scene in ("clutter", "empty"):
        for group in ("baseline", "g2"):
            part = sorted(
                [r for r in rows if (r["scene"], r["stage"]) == (scene, group)],
                key=lambda r: int(r["repeat"]),
            )

            def numbers(key):
                return [float(r[key]) for r in part if r[key] not in ("", "None")]

            def distribution(key):
                v = numbers(key)
                return (
                    dict(n=len(v), median=median(v), minimum=min(v), maximum=max(v))
                    if v
                    else {}
                )

            def counts(key):
                return int(sum(numbers(key)))

            grouped.append(
                dict(
                    scene=scene,
                    group=group,
                    count=len(part),
                    task_wall_s=distribution("wall_s"),
                    physics_ros_s=distribution("physical_clock_s"),
                    goal_success=sum(
                        r["M0_60s_qualified"] in ("1", "True") for r in part
                    ),
                    motion={
                        k: distribution(k)
                        for k in (
                            "M1_on_time_fraction",
                            "M2_near_static_s",
                            "M2_hold_s",
                            "M2_executing_slow_s",
                            "M2_executing_tracking_lag_s",
                            "M11_final_position_m",
                            "M11_final_orientation_rad",
                        )
                    },
                    signed_commits=counts("M9_commits"),
                    R1_issued=[int(r["G3_r1_published"]) for r in part],
                    Z3_confirmed=counts("Z3_confirmed"),
                    Z3_possible_intervals=counts("Z3_possible_intervals"),
                    Z3_unresolved={
                        r["tag"]: r["uncertain_z3"] for r in part if "uncertain_z3" in r
                    },
                    L1_confirmed_s=sum(numbers("G3_L1_confirmed_s")),
                    L1_possible_s=sum(numbers("G3_L1_possible_s")),
                    L2_within_two_s=counts("G3_L2_failures_within_two_seconds"),
                    L2_total=counts("G3_L2_final_failures"),
                    L2_right_censored=counts("G3_L2_short_right_censored"),
                    Z5_within_one_s=counts("Z5_in_1s"),
                    Z5_total=counts("Z5_total"),
                    Z5_motion=counts("Z5_motion_in_1s"),
                    Z5_only_named=counts("Z5_name_only"),
                    S2_min_d_m=min(numbers("S2_minimum_clearance_m")),
                    S3_native_unsafe=counts("S3_raw_native_unsafe"),
                    S3_floor_lower=counts("S3_execution_h_violations_lower"),
                    S3_floor_upper=counts("S3_execution_h_violations_upper"),
                    S3_raw_limit=counts("S3_raw_limit_violations"),
                    S3_moving_contacts=counts("S3_world_moving_arm_contact_frames"),
                    S5_false_stops_lower=counts("S5_known_false_stops"),
                    S5_false_stops_upper=counts("S5_maximum_false_stops"),
                    S6_by_window=[r["S6_status"] for r in part],
                    S7_cause_known=counts("S7_known"),
                    S7_total=counts("S7_all"),
                    safety_by_window={
                        r["tag"]: {
                            k: r[k]
                            for k in (
                                "S2_status",
                                "S3_status",
                                "S5_status",
                                "S6_status",
                                "S7",
                            )
                        }
                        for r in part
                    },
                )
            )
    return grouped


def directed_rows(directory, accepted):
    rows = []
    for receipt in accepted:
        arm, tag = receipt["arm"], receipt["tag"]
        if arm == "i3a":
            continue
        out = directory / arm
        run = load(out / (tag + "_result.json"))
        life = load(out / (tag + "_handoffs.json"))
        rays = load(out / run["ray_evidence"])
        if (
            run["archive_sha256"] != receipt["archive_sha256"]
            or run["archive_sha256"] != life["archive_sha256"]
            or run["archive_sha256"] != rays["archive_sha256"]
        ):
            raise ValueError("Directed archive identity mismatch")
        reg = load(out / "preregistration.json")["forecasts"][run["repeat"] - 1]
        trials = {s["token"]: s for s in life["sessions"]}
        observed = {s["token"]: s for s in rays["sessions"]}
        sessions = []
        for s in run["sessions"]:
            h = trials[s["token"]]
            photons = observed[s["token"]]
            proofs = [x["evidence"] for x in s["first_transition_proofs"]]
            original_matched = bool(
                h["registered_curve_and_knots_match"]
                and s["source_identity"]
                and s["all_owned_geometry_and_audits_pass"]
                and run["safety_pass"]
                and s["forecast_qualified"]
                and proofs
                and h["original_prediction_error_s"] is not None
                and abs(h["original_prediction_error_s"]) <= 0.5
            )
            sessions.append(
                dict(
                    **h,
                    first_known=s["checked_first_known_snapshot"],
                    first_write_proofs=proofs,
                    original_optical_counts=photons["totals"],
                    raw_source_frames=photons["unique_physical_head_frames"],
                    blind=s["blind_window_forecast"],
                    frozen_source_and_live_predictions_match=original_matched,
                    score=s["forecast_evaluation"],
                    original_absolute=s["absolute_preregistered_comparison"],
                    source_identity=s["source_identity"],
                    protocol_observation_score=s["forecast_qualified"],
                    issued_all_gates=s["all_owned_geometry_and_audits_pass"],
                )
            )
        events = [
            dict(
                (k, e.get(k))
                for k in (
                    "event",
                    "status",
                    "reason",
                    "token",
                    "path_id",
                    "ros_ns",
                    "elapsed_wall_s",
                    "map_ns",
                    "segments",
                    "prefix_duration_s",
                )
                if k in e
            )
            for e in run["certifier_events"]
        ]
        rows.append(
            dict(
                arm=arm,
                tag=tag,
                cell=run["target_flat"],
                repeat=run["repeat"],
                archive_sha256=run["archive_sha256"],
                sealed_scorer_sha256=run["blinded_prediction_sha256"],
                frozen_curve_sha256=run["expected_profile_sha256"],
                original_prediction_s=reg["first_predicted_fused_s"],
                mandatory_handoffs=life["required_handoffs"],
                P3=life["P3"],
                validated_observation=run["O5"] if run["arm"] == "b" else run["O4"],
                complete_mission=run["mission_success"],
                confirmed_original_prediction=any(
                    s["frozen_source_and_live_predictions_match"] for s in sessions
                ),
                accepted_unique_sessions=len(sessions),
                d_min_m=run["whole_window_min_d_m"],
                raw_unsafe_reports=run["safety_audit_unsafe"],
                physical_joint_limit_frames=run["joint_limit_frames"],
                safe=run["safety_pass"],
                sessions=sessions,
                native_outcomes=events,
                candidate_review_and_profiles=life["candidate_review_and_profiles"],
                rays_file=str((out / run["ray_evidence"]).relative_to(directory)),
                handoffs_file=str(
                    (out / (tag + "_handoffs.csv")).relative_to(directory)
                ),
            )
        )
    return rows


def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def p1_rad(session):
    error = session.get("max_P1_rad")
    return "—" if error is None else f"{error:.2e}"


def stopped_at(row):
    failures = [
        (event["ros_ns"], event["reason"])
        for event in row["native_outcomes"]
        if event["event"] == "certification" and not event.get("path_id")
    ]
    failures.extend(
        (review["received_ros_ns"], review["failure_kind"])
        for review in row["candidate_review_and_profiles"]["reviews"]
        if review["committed"] != "1"
    )
    return " / ".join(str(reason) for _, reason in sorted(failures)) or "—"


def independent_floor(directory, windows):
    out = directory / "i3a"
    receipt_rows = []
    for row in windows:
        if row["arm"] != "i3a":
            continue
        tag = row["tag"]
        source = out / "online/execution_floor" / (tag + ".json")
        native = load(source)
        if native["archive_sha256"] != row["archive_sha256"]:
            raise ValueError("Native audit tied to another window " + tag)
        review = out / "continuous_execution_floor" / (tag + ".json")
        independent = None
        if review.exists():
            evidence = load(review)
            if (
                evidence["source_sha256"] != digest(source)
                or evidence["physical_sha256"] != native["physical_sha256"]
                or evidence["reported"] != len(native["unsafe_reports"])
                or evidence["hard_floor_m"] != native["hard_floor_m"]
            ):
                raise ValueError("Unmatched physical and native evidence " + tag)
            confirmed = [x for x in evidence["owners"] if x.get("proved")]
            lower = [b["lower_bound_m"] for x in confirmed for b in x["links"].values()]
            independent = dict(
                confirmed_above_h=evidence["resolved_receipts"],
                other_receipts=evidence["reported"] - evidence["resolved_receipts"],
                closest_proved_lower_bound_m=min(lower, default=None),
                proof_sha256=digest(review),
            )
        receipt_rows.append(
            dict(
                tag=tag,
                native_alarms=len(native["unsafe_reports"]),
                native_status=native["status"],
                native_floor_violation_bounds=[
                    native["floor_violation_lower"],
                    native["floor_violation_upper"],
                ],
                continuous_geometry=independent,
            )
        )
    return receipt_rows


def publish_floor(directory, windows):
    rows = independent_floor(directory, windows)
    extra = {}
    for r in rows:
        alarms = r["native_alarms"]
        proof = r["continuous_geometry"] or {}
        unmatched = alarms - proof.get("confirmed_above_h", 0)
        lo, upper = r["native_floor_violation_bounds"]
        hi = min(upper, unmatched)
        if lo > hi:
            raise ValueError(
                "Opposing direct and interval floor evidence in " + r["tag"]
            )
        extra[r["tag"]] = dict(
            S3_independent_receipts_above_h=alarms - unmatched,
            S3_geometric_violation_lower=lo,
            S3_geometric_violation_upper=hi,
            S3_geometric_floor_status="fail" if lo else "unresolved" if hi else "pass",
            S3_certified_minimum_m=proof.get("closest_proved_lower_bound_m"),
            S3_continuous_source_sha256=proof.get("proof_sha256"),
        )
    source = directory / "i3a/windows.csv"
    with source.open() as f:
        native = list(csv.DictReader(f))
    if len(native) != len(rows) or {r["tag"] for r in native} != set(extra):
        raise ValueError("Window and continuous floor evidence differ")
    merged = [dict(r) for r in native]
    for item in merged:
        item.update(extra[item["tag"]])
    temp = source.with_suffix(".floor.tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(merged[0]))
        writer.writeheader()
        writer.writerows(merged)
    temp.replace(source)
    save(directory / "i3a/native_vs_continuous_floor.json", rows)
    return rows


def summarize(root, directory):
    physical = release(root, directory)
    tasks = task_rows(directory, physical["windows"])
    directed = directed_rows(directory, physical["windows"])
    floor = publish_floor(directory, physical["windows"])
    v = load(directory / "v1_gate.json")
    data = dict(
        qualified_independent_brakes=v["verified_independent"],
        model_sha256=v["sha256"],
        excluded_attempts=physical["excluded_attempts"],
        task=tasks,
        native_and_independent_floor=floor,
        directed=directed,
        P3_windows=sum(r["P3"] is True for r in directed),
        P3_required=3,
        observed_16937=sum(
            r["confirmed_original_prediction"] for r in directed if r["arm"] == "i3c"
        ),
        required_16937=3,
        physics_ticks_all_windows=physical["physics_ticks"],
    )
    extra = directory / "i3b_recovery"
    fixed = []
    if len(list(extra.glob("*_handoffs.json"))) == 3:
        recovered = recovery_release(root, directory)
        fixed = directed_rows(directory, recovered["windows"])
        data["independent_b_recovery"] = dict(
            windows=fixed,
            P3_windows=sum(r["P3"] is True for r in fixed),
            denominator=3,
            physics_ticks=recovered["physics_ticks"],
            change="restore bounded audited-hold recovery",
            source=load(extra / "recovery_protocol.json"),
        )
    save(directory / "summary.json", data)
    text = [
        "# J1 独立制动验证与在线任务",
        "",
        f"制动留出试验 {v['verified_independent']}/210 通过。案例 014 的十二个任务窗和六个定向窗均取得逐物理步全场接触记录，共 {physical['physics_ticks']:,} 帧，运动机械臂接触 {physical['moving_arm_contact_frames']} 帧。[制动结果](braking_results.md) · [收据与排除的启动](physical_release.json)",
        "",
        "| 配置 | 场景 | 60 秒到达 | M1 中位数 | 近静止中位 s | 保持中位 s | 最终位置误差中位 cm | 已签发 | R1 实发 | L2 | Z5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for t in tasks:
        m = t["motion"]
        m1 = m["M1_on_time_fraction"].get("median")
        group = "F1+F2" if t["group"] == "baseline" else "F1+G2+H1+限速"
        scene = "障碍" if t["scene"] == "clutter" else "空场"
        text.append(
            f"| {group} | {scene} | {t['goal_success']}/3 | {number(100 * m1, 1) + '%' if m1 is not None else '无机会'} | {number(m['M2_near_static_s']['median'])} | {number(m['M2_hold_s']['median'])} | {number(100 * m['M11_final_position_m']['median'], 1)} | {t['signed_commits']} | {' / '.join(map(str, t['R1_issued']))} | {t['L2_within_two_s']}/{t['L2_total']} | {t['Z5_within_one_s']}/{t['Z5_total']} |"
        )
    g2 = [t for t in tasks if t["group"] == "g2"]
    unknown_z3 = [
        f"{tag} 的 {start:.3f}–{end:.3f} 墙秒"
        for t in g2
        for tag, intervals in t["Z3_unresolved"].items()
        for start, end in intervals
    ]
    native_lo = sum(r["native_floor_violation_bounds"][0] for r in floor)
    native_hi = sum(r["native_floor_violation_bounds"][1] for r in floor)
    state_replay_lo = sum(t["S3_floor_lower"] for t in tasks)
    state_replay_hi = sum(t["S3_floor_upper"] for t in tasks)
    alarms = sum(r["native_alarms"] for r in floor)
    cleared = sum(
        r["continuous_geometry"]["confirmed_above_h"]
        for r in floor
        if r["continuous_geometry"]
    )
    text += [
        "",
        f"60 秒任务预算和近静止时间使用墙钟。十二窗实际推进的 ROS 物理时钟为 {min(t['physics_ros_s']['minimum'] for t in tasks):.2f}–{max(t['physics_ros_s']['maximum'] for t in tasks):.2f} 秒。定向路径交接和光学时刻均与本窗控制器同一 ROS 时钟对齐。",
        "",
        "M1 的中位数使用有合格相邻交接的窗口。L2 按真实起算或有归属的具名结束，Z5 按实发非零指令或具名反馈。逐窗表另列 Z5 中仅具名的次数、审核不确定的上下界、三类近静止和 R1 配对来源。[逐窗得分](i3a/windows.csv) · [中位数和范围](i3a/median_range.csv) · [配对保持变化](i3a/paired_hold_delta_s.csv) · [安全与回执汇总](summary.json)",
        "",
        f"新配置 Z3 确认 {sum(t['Z3_confirmed'] for t in g2)} 段，可能达到 1 秒的区间上界为 {sum(t['Z3_possible_intervals'] for t in g2)} 段。"
        + (
            f"依据相邻记录时钟，{'、'.join(unknown_z3)}尚不能判定，全组 Z3 为 unresolved。"
            if unknown_z3
            else ""
        )
        + " [逐窗活性区间](i3a/gates/)",
        "",
        f"十二窗原生执行审核共上报 {alarms} 次负面回执。仅从这些回执可给出的 5 mm 净空违规界为 {native_lo}–{native_hi} 次，加入既有状态重放后为 {state_replay_lo}–{state_replay_hi} 次。独立复算覆盖 {cleared}/{alarms} 次，在对应决策时刻以全图和全部运动连杆核对签发运动及制动尾段的几何范围。"
        + (
            f"这 {cleared} 个报警事件中低于 5 mm 的次数为 0。"
            if cleared == alarms
            else f"另外 {alarms - cleared} 个报警尚待几何确认。"
        )
        + "其他时刻的逐帧净距、全场接触和关节限位另列。[原生审核](i3a/online/execution_floor/) · [原生与几何的逐窗对照](i3a/native_vs_continuous_floor.json) · [连续几何证书](i3a/continuous_execution_floor/)",
        "",
        "| 目标格 | 重复 | 安全签发段 | 经实发验证的刹车前交接 | 起动 ms | P1 最大误差 rad | 全程 s | 预登记写入 s | 实测写入 s | 最小净距 mm | 定向结果 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in directed:
        sessions = r["sessions"] or [{}]
        for s in sessions:
            score = r["P3"] if r["arm"] == "i3b" else r["confirmed_original_prediction"]
            text.append(
                f"| {r['cell']} | {r['repeat']} | {s.get('signed_and_audited', 0)} | {s.get('tracker_strict_prebrake', 0)}/{r['mandatory_handoffs']} | {number(s.get('first_signed_to_motion_ms'), 1)} | {p1_rad(s)} | {number(s.get('first_motion_to_final_rest_s'), 3)} | {number(r['original_prediction_s'], 3)} | {number(s.get('actual_writer_fused_s'), 3)} | {number(1000 * r['d_min_m'], 3)} | {'通过' if score else '未通过'} |"
            )
    text += [
        "",
        "定向表按真实会话列示，未启动或缺失的时刻以横线标记。20623 的 P3 要求同一认证路径的全部 49 次交接、13.3397 秒内到终点、原始回波证据以及原审核全部成立。16937 使用冻结协议中真实控制器起动后的写入预测。逐包表保留目标格的首次 UNKNOWN 转换、源传感器、融合时戳和全图身份。[20623 逐包与每段收据](i3b/) · [16937 逐包与每段收据](i3c/)",
        "",
        "表中安全签发段按首个实际执行路径的认证身份统计。恢复规划后的签发另列在对应路径的原生回执里。首版 20623 三窗的停止原因依次为 "
        + "、".join(stopped_at(r) for r in directed if r["arm"] == "i3b")
        + "。",
    ]
    optical = [
        s["original_optical_counts"]
        for r in directed
        if r["cell"] == 16937
        for s in r["sessions"]
    ]
    first_handoffs = [
        v
        for r in directed
        if r["cell"] == 16937
        for s in r["sessions"]
        for v in r["candidate_review_and_profiles"]["reviews"]
        if v["path_id"] == s["path_id"]
        and v["segment"] == 1
        and v["failure_kind"] == "certified_path_handoff_missed"
    ]
    if first_handoffs:
        text += [
            "",
            "16937 首个后继段送审时距原刹车起点还剩 "
            + "、".join(
                number(v["handoff_lead_at_submission_ms"], 1) for v in first_handoffs
            )
            + " ms。送审至收到终审结果分别用时 "
            + "、".join(
                number(v["submit_to_received_outcome_ms"], 1) for v in first_handoffs
            )
            + " ms，同一路径的首个后继段因此错过交接。",
        ]
    text += [
        "",
        f"16937 的实测有限射线中，{sum(x['filtered_finite_traversal'] for x in optical)} 条过滤后穿过目标格，端点命中 {sum(x['filtered_hit'] for x in optical)} 条。{sum(x['no_sample_in_free_interval'] for x in optical)} 条穿越在格内的自由区间没有落入原映射器的 25 mm 采样点。目标格得到 {sum(x['free_write_rows'] for x in optical)} 条 FREE 和 {sum(x['occupied_write_rows'] for x in optical)} 条 OCCUPIED 写入。",
    ]
    if fixed:
        text += [
            "",
            "## 20623 恢复 H3 原有的一次重试",
            "",
            f"首版同种子 P3 为 {data['P3_windows']}/3。独立预登记的修订后三窗 P3 为 {data['independent_b_recovery']['P3_windows']}/3。两组各按自己的三个窗口计分。[修订预登记](i3b_recovery/recovery_protocol.json) · [全部修订回执和原始包](i3b_recovery/)",
            "",
            "| 重复 | 完整认证曲线数 | 同身份送审回执 | 认证或终审停止原因 | 已签发 | 起动 ms | P1 最大误差 rad | 刹前交接 | 写入时间 s | 最小净距 mm |",
            "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in fixed:
            native = r["candidate_review_and_profiles"]
            rows = native["reviews"]
            reasons = stopped_at(r)
            for session in r["sessions"] or [{}]:
                text.append(
                    f"| {r['repeat']} | {len(native['full_native_curves'])} | {len(rows)} | {reasons} | {session.get('signed_and_audited', 0)} | {number(session.get('first_signed_to_motion_ms'), 1)} | {p1_rad(session)} | {session.get('tracker_strict_prebrake', 0)}/49 | {number(session.get('actual_writer_fused_s'), 3)} | {number(1000 * r['d_min_m'], 3)} |"
                )
    (directory / "results.md").write_text("\n".join(text) + "\n")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("release", "recovery_release", "summarize"))
    p.add_argument("--workspace", type=Path, required=True)
    args = p.parse_args()
    root = args.workspace.resolve()
    {"release": release, "recovery_release": recovery_release, "summarize": summarize}[
        args.action
    ](root, root / STUDY / "612_round10/j1")
