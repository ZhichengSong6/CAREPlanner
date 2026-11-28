"""Summarize exclusive M2 classes and co-active native QP families by scenario."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from slow_motion_attribution import (
    CATEGORIES,
    STUDY,
    archive_case,
    messages,
    read,
    write_csv,
)


def distribution(values):
    x = [float(v) for v in values if v not in ("", None) and np.isfinite(float(v))]
    return (
        {"median": float(np.median(x)), "min": min(x), "max": max(x), "n": len(x)}
        if x
        else None
    )


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze(root, out, tag):
    from retain_round2 import link
    from run_baseline import round3_switches

    case, arc, trace = archive_case(root, tag)
    dest = out / "window_inputs" / tag
    files = [
        arc,
        trace,
        *(
            case / x
            for x in (
                "comparison.json",
                "deployment.json",
                "protocol.json",
                "supervisor.cleanup.json",
            )
        ),
        case / "baseline/runs" / (tag + ".json"),
    ]
    checks = {}
    for p in files:
        target = dest / p.relative_to(case)
        if p.resolve() != target.resolve():
            link(p, target)
        checks[str(target.relative_to(out))] = sha(target)
    receipt = read(dest / "baseline/runs" / (tag + ".json"))
    if receipt["status"] != "COMPLETE" or not receipt["result"]["valid_window"]:
        raise ValueError("Unarmed or incomplete D2 window")
    for key, expected in round3_switches("slow_measure").items():
        if receipt["actual_environment"].get(key) != expected:
            raise ValueError("Frozen switch differs from final operating point: " + key)
    if receipt["actual_environment"]["CARE_VBC_UNKNOWN_POLICY"] != "enforce":
        raise ValueError("UNKNOWN enforcement differs from the frozen configuration")
    saved = out / "deployment/round3_sources.json"
    if not saved.exists():
        link(root / ".runtime_tmp/c614_d2_snapshot/round3_sources.json", saved)
    manifest = read(saved)
    deploy = read(dest / "deployment.json")
    binary = deploy["handoff_612_changes"][
        "devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node"
    ]
    if (
        manifest["native_sha256"] != binary
        or manifest["revision"] != deploy["round3_source_revision"]
    ):
        raise ValueError("The actual binary differs from the D2 deployment")
    if any(
        deploy["handoff_612_changes"].get(relative) != expected
        for relative, expected in manifest["files"].items()
    ):
        raise ValueError("Installed source differs from the D2 deployment")

    if (
        checks[str((dest / arc.relative_to(case)).relative_to(out))]
        != receipt["result"]["archive_sha256"]
    ):
        raise ValueError("Original archive does not match sealed run")
    return {
        "seed": read(dest / "comparison.json")["seed"],
        "sources": checks,
        "native_binary_sha256": binary,
        "source_revision": manifest["revision"],
        "native_solve_receipts_sha256": sha(out / (tag + "_native.log.gz")),
        "actual_switches": {
            k: v
            for k, v in receipt["actual_environment"].items()
            if k.startswith(
                ("CARE_REPLACEMENT_", "CARE_SLOW_MOTION", "CARE_VBC_UNKNOWN_POLICY")
            )
        },
        "strict_success": receipt["result"]["strict_success"],
        "sampled_absolute_body_unknown": {
            k: v
            for k, v in read(out / "a2" / (tag + ".json"))["absolute_body"].items()
            if k in ("samples", "unobserved_samples", "unobserved_unique")
        },
        "final_position_error_m": receipt["result"]["final_position_error_m"],
        "contacts": receipt["result"]["contact_events"],
        "execution_vbc": receipt["result"]["execution_vbc"],
    }


def measured_signed_progress(root, out, tag, signed):
    from slow_motion_attribution import rows as telemetry
    from slow_motion_solves import positions
    from compute_fixed_mount_mask import RobotGeometry
    from unknown_distance_tracking import aligned_positions

    case, archive, _ = archive_case(root, tag)
    relative = Path("src/arm_description/urdf/Arm_with_self_filter_collision.urdf")
    urdf = next(
        p
        for p in (
            case / "baseline/fixed/runtime" / relative,
            root / STUDY / "612_round2/replay_runtime" / relative,
        )
        if p.is_file()
    )
    geo = RobotGeometry(urdf)
    with ZipFile(archive) as z:
        win = json.loads(z.read("run/goal_stop_status.json"))["benchmark_window"]
        start, end = win["start_ros_ns"], win["end_ros_ns"]
        q = {
            int(d["field.header.stamp"]): [
                float(d["field.position" + str(j)]) for j in range(7)
            ]
            for d in telemetry(z, "joint_states")
        }
        order = np.array(sorted(q), dtype=np.int64)
        pose = np.array([q[t] for t in order])
        owned = defaultdict(list)
        for _, d in messages(z, "tracker_summary"):
            stamp = int(d["sample_ros_ns"])
            if (
                d["source"] == "active_trajectory"
                and d["execution_state"] == "EXECUTING"
                and start <= stamp <= end
                and order[0] <= stamp <= order[-1]
            ):
                owned[d["execution_stamp_ns"]].append(stamp)
        goal = sorted(
            (
                int(d["field.header.stamp"]),
                [float(d["field.pose.position." + n]) for n in "xyz"],
            )
            for d in telemetry(z, "ee_target_pose")
            if d["field.header.frame_id"] == "base_link"
        )
    target_stamps = np.array([g[0] for g in goal])
    targets = np.array([g[1] for g in goal])
    active = [st for st in signed if owned[st]]
    res = {}
    if active:
        first = np.array([min(owned[st]) for st in active])
        last = np.array([max(owned[st]) for st in active])
        first_q, g0 = aligned_positions(order, pose, first)
        last_q, g1 = aligned_positions(order, pose, last)
        progress = positions(geo, target_stamps, targets, first_q, last_q, first)
        for st, t, u, (d0, d1), a, b in zip(active, first, last, progress, g0, g1):
            same = np.searchsorted(target_stamps, t, side="right") == np.searchsorted(
                target_stamps, u, side="right"
            ) or (len(targets) > 0 and np.allclose(targets, targets[0]))
            res[st] = dict(
                measured_first_observed_ros_ns=int(t),
                measured_last_observed_ros_ns=int(u),
                active_tracker_samples=len(set(owned[st])),
                measured_start_goal_m=d0,
                measured_end_goal_m=d1,
                measured_goal_reduction_m=d0 - d1
                if same and d0 is not None and t < u
                else None,
                observed_duration_ros_s=(u - t) * 1e-9,
                joint_alignment_max_bracket_ros_s=max(a, b) * 1e-9,
            )
    output = [
        dict(
            execution_stamp_ns=st,
            raw_candidate_stamp_ns=s["raw_candidate_stamp_ns"],
            predicted_signed_prefix_goal_reduction_m=s[
                "signed_prefix_goal_reduction_m"
            ],
            predicted_signed_stop_goal_reduction_m=s["signed_stop_goal_reduction_m"],
            **res.get(st, {"active_tracker_samples": 0}),
        )
        for st, s in signed.items()
    ]
    write_csv(out / (tag + "_signed_measured_progress.csv"), output)
    return distribution(r.get("measured_goal_reduction_m") for r in output)


def signed_gcdf_policy(root, out, tag, signed):
    from slow_motion_solves import PUBLISHED

    pub = defaultdict(list)
    with ZipFile(archive_case(root, tag)[1]) as z:
        for _, d in messages(z, "local_planner_summary"):
            if d.get("event") in PUBLISHED:
                pub[(d["plan_seq"], d["query_stamp_ns"])].append(d)
    result = {}
    for execid, r in signed.items():
        key = (r.get("plan_seq"), r.get("query_stamp_ns"))
        matched = pub.get(key, [])
        info = matched[0] if len(matched) == 1 else {}
        n = int(info.get("cdf_rows", 0))
        all_soft = (
            n > 0
            and r["same_qp_solution"] == "1"
            and info.get("repair_unknown_soft") == "1"
            and int(info["unknown_cdf_rows"]) == n
            and int(info["occupied_cdf_rows"]) == 0
        )
        result[execid] = dict(
            execution_stamp_ns=execid,
            raw_stamp_ns=r["raw_candidate_stamp_ns"],
            query_stamp_ns=key[1],
            plan_seq=key[0],
            matching_native_publication_summaries=len(matched),
            all_gcdf_rows_soft_unknown=all_soft,
            selected_cdf_rows=info.get("cdf_rows"),
            unknown_cdf_rows=info.get("unknown_cdf_rows"),
            occupied_cdf_rows=info.get("occupied_cdf_rows"),
            gcdf_soft_slack_max_model=info.get("max_slack"),
            gcdf_soft_slack_mean_model=info.get("mean_slack"),
            gcdf_rows_with_tight_positive_dual=r.get("gcdf_dual_active"),
            obligation_rows_with_tight_positive_dual=r.get(
                "gcdf_obligation_dual_active"
            ),
        )
    write_csv(out / (tag + "_signed_gcdf_evidence.csv"), list(result.values()))
    return result


def write_report(out, record, group, slow_groups):
    def values(items, key):
        d = distribution(e[key] for e in items)
        return "%.2f [%.2f, %.2f]" % (d["median"], d["min"], d["max"])

    native = record["native"]
    total = sum(v["rows"] for v in native.values())
    vbc_present = sum(v["rows_with_qp_vbc"] for v in native.values())
    vbc_tight = sum(v["rows_with_positive_tight_qp_vbc"] for v in native.values())
    coverage = sum(v["full_grid_start_distance_covered"] for v in native.values())
    lines = [
        "# case014 的近静止时间与局部求解约束",
        "",
        f"历史 52 窗及新增 {len(native)} 窗采用同一测量口径。下表每格为每窗中位数 [最小值，最大值]，单位为墙钟秒。",
        "",
        "| 配置 | 场景 | 窗口数 | 跟踪器保持 | 执行中低参考 | 参考已动、实测近静止 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    failures = [
        (tag, r)
        for tag, r in record["frozen_new_runs"].items()
        if r["execution_vbc"]["unsafe"]
        or r["sampled_absolute_body_unknown"]["unobserved_samples"]
    ]
    for tag, r in failures:
        b = r["sampled_absolute_body_unknown"]
        v = r["execution_vbc"]
        text = f"**{tag} 未通过绝对护栏。** 执行 VBC 判违规 {v['unsafe']}/{v['records']} 条，实测机体覆盖未先观测中心 {b['unobserved_samples']}/{b['samples']} 个样本，共 {b['unobserved_unique']} 个体素，接触事件 {len(r['contacts'])} 次。"
        incident = out / (tag + "_safety_incident.json")
        if incident.exists():
            e = read(incident)
            c = e["actual_signed_curve_to_center"]
            m = e["measured_body_analytic"]
            text += f"已签发曲线距该中心的连续最小净距介于 {1000 * c['continuous_lower_m']:.3f} 与 {1000 * c['sampled_upper_m']:.3f} mm，实际机体最深越过该中心 {abs(1000 * m['most_inside_distance_m']):.3f} mm。[原图回执与逐轨迹核查]({incident.name})"
        lines[2:2] = [text, ""]
    for (stage, scene), items in sorted(group.items()):
        if stage not in ("D2 native measurement", "snapshot", "C5", "C5 snapshot"):
            continue
        lines.append(
            "| %s | %s | %s | %s | %s | %s |"
            % (
                stage,
                "障碍" if scene == "clutter" else "空场",
                len(items),
                values(items, "hold_s"),
                values(items, "executing_slow_s"),
                values(items, "executing_tracking_lag_s"),
            )
        )
    lines += [
        "",
        "两组各三次、种子一致。其余历史配置的计算结果保存在 [分组表](m2_by_group_and_scene.csv)。",
        "",
        "| 新增场景 | 任务前缀低速 | 认证刹车中低速 | 零速尾段 | 前缀内 GCDF 约束有正乘子 | 当时所有 GCDF 行都是软 UNKNOWN | 独立 VBC 几何行有正乘子 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, items in sorted(slow_groups.items()):
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s |"
            % (
                "障碍" if scene == "clutter" else "空场",
                *(
                    values(items, k)
                    for k in (
                        "task_prefix_s",
                        "brake_s",
                        "hold_tail_s",
                        "gcdf",
                        "gcdf_soft_unknown_only",
                        "vbc",
                    )
                ),
            )
        )
    cert = sum(v["signed_exact_qp_curves"] for v in native.values())
    signed = sum(v["signed_rows"] for v in native.values())
    lines += [
        "",
        f"新增窗口内记录了 {total} 次 PIQP 数值成功，{coverage} 次能在完整因果网格回放上重算真实起点的 UNKNOWN 中心距离。其中 {vbc_present} 次构造过独立的 VBC 几何行，{vbc_tight} 次至少有一行在数值边界上且同侧对偶乘子为正。整个归档中的 {signed} 个签发执行记录里，{cert} 个可将发布前的 q、u 与原始解逐点对应。",
        "",
        "GCDF 一列在每一条命中轨迹上区分 UNKNOWN、OCCUPIED 和观测义务行。当整轮 GCDF 行都是可带松弛的 UNKNOWN 时，正对偶说明约束在目标代价里起了作用。硬执行保护另以实际签发记录中的精确 VBC 审核核查。单一约束族、多个族同时有证据、固定坐标重审和未定位到约束分别保留。约束乘子属于整条 QP，识别单个时刻的唯一减速原因仍需反事实求解。",
        "",
        f"全部测得的近静止时间中缺少参考或跟踪器状态 {record['missing_telemetry_s']:.3f} s。对齐旧表的单窗最大差为 {record['historical_max_M2_reproduction_error_s']:.2g} s。10 ms 改 2 ms 时间格后，单窗单类最大变化 {record['largest_2ms_vs_10ms_class_difference_s']:.3f} s，切换到独立时钟锚点后最大变化 {record['largest_two_clock_alignments_class_difference_s']:.3f} s。这两项刻画采样敏感度，不能当成最坏误差上界。",
        "",
        "参考和实测各取七关节绝对速度最大值，阈值为 0.01 rad/s。显式外部安全保持计入保持，跟踪器缺样或参考年龄超过 50 ms 时单列缺证据。使用实测 JointState 的时间戳插值，并沿最终签发的 execution_stamp_ns 区分运动前缀、认证刹车和零速保持。实际下发参考峰速按前后跟踪器样本都归属同条轨迹的时间戳计算，边界处指令另列。",
        "",
        "QP 原始峰速以整条已求解轨迹的参考节点定义。目标进展采用笛卡尔位置距离的减少量，另外报告实际签发前缀和认证停点的预测进展。GCDF 值保留模型单位，VBC 几何松弛和 UNKNOWN 中心距离使用米。逐解全图回放使用同一已验证 URDF、查询时间的 q0 和来源可核实的 ToF 时序，固定和运动连杆分别报告。历史原始文件通常只保存被选择的 SCP 解、部分 CDF 摘要和后来发布的参考轨迹，未保存的矩阵对偶和内部试算用空值表示。",
        "",
        "逐窗主表与身份链见 [M2 总表](m2_58_windows.csv)、[各约束与低速重合的每窗时长](native_constraint_seconds_per_run.csv) 和 [分析与来源摘要](d2_summary.json)。每窗的 solves、raw、signed、issued_reference_per_execution、slow_attribution、signed_measured_progress 与 signed_gcdf_evidence 文件组成可连接的数据表。逐段关联以 solve_id、raw_candidate_stamp_ns 和 execution_stamp_ns 为键。",
    ]
    (out / "D2_report.md").write_text("\n".join(lines) + "\n")


def report(root, out, complete):
    historic = {
        r["tag"]: r for r in rows(root / STUDY / "612_round3/round3_windows.csv")
    }
    recorded = [read(p) for p in sorted(out.glob("*_categories.json"))]
    group = defaultdict(list)
    slow_groups = defaultdict(list)
    native = {}
    coverage = {}
    frozen = {}
    for item in recorded:
        tag = item["tag"]
        stage = historic.get(tag, {}).get("group", "D2 native measurement")
        item["group"] = stage
        group[stage, item["scene"]].append(item)
        p = out / (tag + "_solve_coverage.json")
        if p.is_file():
            coverage[tag] = c = read(p)
        else:
            continue
        if not c["native_enabled"]:
            continue
        frozen[tag] = freeze(root, out, tag)
        e = rows(out / (tag + "_slow_attribution.csv"))
        sols = rows(out / (tag + "_solves.csv"))
        hits = {r["execution_stamp_ns"]: r for r in rows(out / (tag + "_signed.csv"))}
        policies = signed_gcdf_policy(root, out, tag, hits)
        measured_progress = measured_signed_progress(root, out, tag, hits)
        sums = Counter()
        seconds = Counter()
        all_prefix = 0.0
        for event in e:
            wt = float(event["wall_s"])
            ident = event["attribution"]
            phase = event["phase"]
            sums[ident] += wt
            if phase != "task_prefix":
                continue
            all_prefix += wt
            sig = event["qp_families"]
            seconds[sig] += wt
            r = hits.get(event["execution_stamp_ns"], {})
            policy = policies.get(event["execution_stamp_ns"], {})
            if (
                r.get("fixed_recheck") == "0"
                and policy.get("all_gcdf_rows_soft_unknown")
                and int(r.get("gcdf_dual_active") or 0) > 0
            ):
                sums["prefix_any_gcdf_soft_unknown_only"] += wt
            for family in (
                "gcdf_obligation",
                "vbc",
                "trust",
                "velocity_trust",
                "speed",
                "accel",
                "gcdf",
            ):
                if (
                    r.get("fixed_recheck") == "0"
                    and r.get("same_qp_solution") == "1"
                    and int(r.get(family + "_dual_active") or 0) > 0
                ):
                    sums["prefix_any_" + family] += wt
        if abs(sum(seconds.values()) - all_prefix) > 1e-6:
            raise ValueError("Overlapping exclusives")
        if (
            abs(
                sum(c["seconds_by_executing_slow_attribution"].values())
                - item["executing_slow_s"]
            )
            > 1e-6
        ):
            raise ValueError("Lost slow intervals")
        prim = [s for s in sols if int(s["query_in_window"])]
        outcomes = dict(
            tag=tag,
            scene=item["scene"],
            mode="NORMAL+REPAIR",
            total_executing_slow_s=item["executing_slow_s"],
            task_prefix_s=all_prefix,
            brake_s=sums["certified_brake"],
            hold_tail_s=sums["certified_hold_tail"],
            joint_family_s=sums["joint_constraint_evidence"],
            one_family_s=sums["one_constraint_family_with_evidence"],
            unidentified_prefix_s=all_prefix
            - sums["joint_constraint_evidence"]
            - sums["one_constraint_family_with_evidence"],
            **{
                k: sums["prefix_any_" + k]
                for k in (
                    "gcdf",
                    "gcdf_soft_unknown_only",
                    "gcdf_obligation",
                    "vbc",
                    "trust",
                    "velocity_trust",
                    "speed",
                    "accel",
                )
            },
        )
        slow_groups[item["scene"]].append(outcomes)
        native[tag] = dict(
            prefix_family_combinations_s=seconds,
            all_phases_s=sums,
            rows=len(prim),
            rows_with_qp_vbc=sum(int(x["vbc_sides"]) > 0 for x in prim),
            rows_with_tight_qp_vbc=sum(int(x["vbc_tight"]) > 0 for x in prim),
            rows_with_positive_tight_qp_vbc=sum(
                int(x["vbc_dual_active"]) > 0 for x in prim
            ),
            rows_with_positive_tight_gcdf_obligation=sum(
                int(x["gcdf_obligation_dual_active"]) > 0 for x in prim
            ),
            full_grid_start_distance_covered=c[
                "in_window_successes_with_full_grid_clearance"
            ],
            signed_exact_qp_curves=sum(
                x.get("same_qp_solution") == "1" for x in hits.values()
            ),
            signed_rows=len(hits),
            start_unknown_center_all_m=distribution(
                x["all_unknown_center_distance_m"] for x in prim
            ),
            start_unknown_center_moving_m=distribution(
                x["moving_unknown_center_distance_m"] for x in prim
            ),
            raw_reference_peak_rad_s=distribution(x["peak_ref_rad_s"] for x in prim),
            nominal_goal_reduction_m=distribution(x["goal_reduction_m"] for x in prim),
            measured_goal_reduction_m_while_tracked=measured_progress,
        )
    if complete and (len(historic) != 52 or len(native) != 6 or len(coverage) != 58):
        raise ValueError("Analysis cohort incomplete")
    stats = []
    metrics = [c + "_s" for c in CATEGORIES] + [
        "M2_s",
        "slow_task_prefix_s",
        "slow_certified_brake_s",
        "slow_certified_hold_tail_s",
        "max_class_grid_delta_s",
        "max_class_alt_clock_delta_s",
    ]
    for (stage, scene), subset in sorted(group.items()):
        for name in metrics:
            stats.append(
                dict(
                    group=stage,
                    scene=scene,
                    measure=name,
                    **distribution(i[name] for i in subset),
                )
            )
    summary = []
    for scene, ss in slow_groups.items():
        for k in ss[0]:
            if k not in ("tag", "scene", "mode"):
                summary.append(
                    dict(scene=scene, measure=k, **distribution(x[k] for x in ss))
                )
    write_csv(out / "m2_58_windows.csv", recorded)
    write_csv(out / "m2_by_group_and_scene.csv", stats)
    write_csv(
        out / "native_constraint_seconds_per_run.csv",
        [x for ss in slow_groups.values() for x in ss],
    )
    write_csv(out / "native_constraint_seconds_by_scene.csv", summary)
    result = dict(
        historical_count=len(historic),
        m2_decomposed_windows=len(recorded),
        qp_replayed_windows=len(coverage),
        current_native_windows=len(native),
        native=native,
        historical_max_M2_reproduction_error_s=max(
            abs(x["delta_original_M2_s"]) for x in recorded if x["tag"] in historic
        ),
        largest_2ms_vs_10ms_class_difference_s=max(
            x["max_class_grid_delta_s"] for x in recorded
        ),
        largest_two_clock_alignments_class_difference_s=max(
            x["max_class_alt_clock_delta_s"] for x in recorded
        ),
        missing_telemetry_s=sum(x["missing_evidence_s"] for x in recorded),
        historical_evidence=dict(
            raw_successes_native_absent=True,
            selected_sparse_solutions_in_window=sum(
                v["in_window_successes"] for k, v in coverage.items() if k in historic
            ),
            selected_sparse_with_full_grid=sum(
                v["in_window_successes_with_full_grid_clearance"]
                for k, v in coverage.items()
                if k in historic
            ),
        ),
        measurements=dict(
            velocity_threshold_rad_s=0.01,
            fresh_reference_tracker_header_ceiling_ros_s=0.05,
            hold="tracker HOLD or an explicit held-command source including external VBC hold; counted only while measured quiet",
            executing="active_trajectory and EXECUTING and recent issued seven-joint reference; below/equal 0.01 is slow, greater is lag",
            lag_scope="Observed command/measured speed mismatch; controller fault is not inferred",
            main_grid="10 ms wall bin midpoints; joint velocities interpolated by ROS header, previous reference and tracker source sampled causally",
            sensitivity="2 ms grid and separate clock-anchor map are empirical sensitivity, not hard confidence bounds; sampling may miss subframe changes",
            phases="The signed REPAIR prefix uses cycle_recovery_prefix_s; other signed prefixes use task_execution_prefix_s. brake_duration_s and tracker phase locate the certified zero-speed tail.",
            qp="Native successful PIQP subproblem, including successful internal trials. Exact raw linkage requires equal solved q and u at 1e-10 and real raw->signed audit; historical selected scp_solved records miss internal trials.",
            active="Same-side primal margin <= max(1e-5,PIQP eps_abs) with identifiable dual >1e-6. Acceleration residuals/division and multipliers/multiplication by dt express rad/s² and its dual. Tight rows and dual-active rows are reported separately. Identical/pinned variable bounds are not attributed.",
            vbc="Primitive UNKNOWN/observation guard residual in m, distinct from occupied/ground and from GCDF obligation rows in model units; final exact VBC evidence keyed by audited trajectory stamp.",
            gcdf="Local GCDF batch minimum at linearization and minimum linearized solution distance before soft slack, both in model units. A binding soft row includes possible slack penalty.",
            causal_limits="Family labels describe whole-QP KKT co-activity on the exact delivered curve. They do not uniquely identify why a finite prefix moved slowly; changing a constraint or objective has not been tested.",
            unknown="For the actual q0 at its exact QP query stamp, nearest UNKNOWN center from complete, source-verified causal grid replay; all solids and moving solids reported separately. Full online snapshots during motion are not available.",
            reference="Raw peak over all commanded nodal velocities; signed prefix peak separately. Goal reduction uses position distance to the recorded Cartesian target, in metres; positive means closer.",
        ),
        frozen_new_runs=frozen,
    )
    (out / "d2_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    if complete:
        write_report(out, result, group, slow_groups)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--complete", action="store_true")
    args = ap.parse_args()
    report(args.workspace.resolve(), args.output.resolve(), args.complete)
