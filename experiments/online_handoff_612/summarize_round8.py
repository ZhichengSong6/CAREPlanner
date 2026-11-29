"""Join the round-eight physical, component and optical results with their distinct denominators."""

import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def report(folder):
    h1 = read(folder / "h1/gate.json")
    replay = read(folder / "h3/ros_service_replay.json")
    optics = rows(folder / "h4/results.csv")
    base = next(
        r
        for r in optics
        if (r["scene"], r["margin"], r["mapper"])
        == ("height_clutter", "g2", "native25")
    )
    hold = read(folder / "h2/held_endpoint_observations.json")
    limits = read(folder / "h2/capabilities.json")
    durations = read(folder / "h2/phase_durations.json")
    parity = read(folder / "h2/native_phase_parity.json")
    calibration = read(folder / "h2/freeze.json")
    physical = read(folder / "h2/physical_resource_released.json")
    valid_file = folder / "h2/independent_validation.json"
    valid = read(valid_file) if valid_file.is_file() else {}
    if (valid and valid["model_sha256"] != calibration["model_sha256"]) or parity[
        "model_sha256"
    ] != calibration["model_sha256"]:
        raise ValueError("Mixed envelope provenance")
    h5 = rows(folder / "h5/windows.csv")
    h6 = read(folder / "h6/status.json")
    completed = {
        str(target): [
            r
            for r in h5
            if r["complete_contacts"] == "True" and int(r["target"]) == target
        ]
        for target in (16937, 20623)
    }
    release = {
        "H1_component": h1["release"],
        "H2_independent_K1": valid.get("K1"),
        "H2_K2": parity["K2"],
        "H2_independent_K3": valid.get("K3"),
        "H5_valid_target_trials": {t: len(group) for t, group in completed.items()},
        "H5_successes": {
            t: sum(r["outcome"] == "success" for r in group) if group else None
            for t, group in completed.items()
        },
        "H6_valid": h6["valid"],
        "H6_scored": h6["scored"],
        "H6_target": h6["target"],
        "H4_goal_any_certified": any(
            r["original_goal_approach_and_hold_verified"] == "True"
            or r.get("extra_body_targeted_task") == "True"
            for r in optics
        ),
    }
    (folder / "round8_status.json").write_text(json.dumps(release, indent=2) + "\n")
    low, high = h1["primary_component_latency_ms_range"]
    sample = hold["observed_fixed_goal_windows"]
    h5a, h5b = [release["H5_valid_target_trials"][str(t)] for t in (16937, 20623)]
    phase_rows = [
        r for r in optics if r["margin"] == "h2" and r["mapper"] == "native25"
    ]
    ind = sum(physical[k]["trials"] for k in ("independent", "independent_long"))
    p50, p90 = [1000 * f for f in replay["p50_p90_rpc_s"]]
    lines = [
        "# CAREPlanner 第八轮结果",
        "",
        "case014，任务种子 2026112620。实测运动连杆到 UNKNOWN 格心的硬底线为 5 mm。原生在线地图沿用 50 mm 体素、25 mm 射线步距和 25 mm 端点保护。固定安装掩码含 22 格，起始先验含 291 格。",
        "",
        "|步骤|实测或回放结果|原始数据|",
        "|---|---|---|",
        f"|H1 终审恢复|两起零签发窗均在第二次求解后被同形检测拦下，之后未排队。组件回放 {h1['distinct_issued_or_named_cases']}/{h1['component_cases']} 改变求解输入并实际发出 CDF 查询，{low:.2f}–{high:.2f} ms。|[逐次时间线](h1/recovery.md) · [原生回执](h1/exact_start/native_component.json)|",
        f"|H2 包络|训练 {calibration['training_trials']} 次，另采 {ind} 次独立物理试验。保持满 {durations['T_settle_s']:.2f} s 的 {sample} 次固定终点试验，腕部末连杆保持误差最大 {hold['link_max_e_m']['wrist_link3'] * 1000:.3f} mm，静止裕量 {limits['links']['wrist_link3']['hold']['r_m'] * 1000:.3f} mm。对 20623 单格的净余量为 {limits['wrist_terminal_scalar_margin_m'] * 1000:.3f} mm。|[固定终点测量](h2/held_endpoint_observations.json) · [逐连杆分档](h2/phase_link_bins.csv) · [速度域](h2/capabilities.json)|",
        f"|H3 认证执行|生产 ROS 服务回放 {replay['total_calls']} 次，端到端 p50/p90 为 {p50:.2f}/{p90:.2f} ms。三张真实地图均拒绝初始状态，原始 G2 全速度域要求有五条连杆超出 1.15 m 高地图的半高。|[路径与具名回执](h3/report.md) · [几何上界](h4/g2_full_speed_workspace_bound.json)|",
        f"|H4 定向搜索|障碍场景找到了原生 25 mm 规则下写入 20623 的单步，三套真实传感器采样时刻重放中，首次融合出现在 {float(base['first_fused_s_min']):.3f}–{float(base['first_fused_s_max']):.3f} s。|[两场景、两套裕量和三种写格模型](h4/report.md) · [观测失败原因图](h4/optical_histogram.svg) · [16937 原包反事实](h4/g5_actual_16937.csv)|",
        f"|H5 定向在线|已完成完整物理计分的窗口，16937 为 {h5a}/3，20623 为 {h5b}/3。|[在线窗口](h5/results.md) · [目标与预测原包](h5/target20623/)|",
        f"|H6 在线回归|有效窗口 {h6['valid']}/{h6['target']}，其中 {h6['scored']} 个已计分。|[M0–M11、接触和活性](h6/results.md) · [历史两类停顿](h6/historical_round7/report.md)|",
        "",
        f"C++ 与 Python 逐项核对 {parity['native_lookup_queries']:,} 次，其中 {parity['bitwise_equal_supported']:,} 个查询返回完全一致的数值，{parity['identical_unsupported']:,} 个查询一致拒绝。两个实现使用同一份冻结包络。[K2 原始记录](h2/native_phase_parity.json)",
    ]
    matched = next(
        r
        for r in rows(folder / "h6/round7_clutter_component_changes.csv")
        if r["matched_repeat"] == "mean_matched_difference"
    )
    lines += [
        "",
        f"第七轮障碍场景从 F2 切到 G2 后，三次配对重复平均每窗近静止增加 {float(matched['M2_near_static_s']):.2f} s。保持增加 {float(matched['M2_hold_s']):.2f} s，执行低速减少 {-float(matched['M2_executing_slow_s']):.2f} s，跟踪滞后减少 {-float(matched['M2_executing_tracking_lag_s']):.2f} s。这三个分量在配对均值下可相加。三次中有一次总近静止缩短。[逐窗配对差](h6/round7_clutter_component_changes.csv)",
    ]
    if valid:
        verdict = lambda b: "通过" if b else "未通过"
        lines += [
            "",
            f"全新独立试验的 K1（速度覆盖）{verdict(valid['K1'])}，{valid['actual_over_cap_frames']} 个物理帧超过速度上限。K3（分阶段包络覆盖）{verdict(valid['K3'])}。{valid['bound_exceeding_trials']}/{valid['trials']} 次至少一项跟踪、刹停或响应时延实测超过冻结分档值，{valid['unsupported_trials']} 次涉及未标定的组合。这些计数按试次分别统计。原始 G2 表在同批试次中的超限数为 {valid['original_g1_contract']['trials_with_old_bound_exceedance']}。分量超限与任务中实测越过 5 mm 硬底线分别计量。[独立验证](h2/independent_validation.json)",
        ]
        path = folder / "h2/independent_combined_radius.json"
        if path.is_file():
            combined = read(path)
            if combined["frozen_phase_model_sha256"] != calibration["model_sha256"]:
                raise ValueError("Combined displacement uses a different model")
            groups = combined["cohorts"].values()
            confirmed = sum(x["confirmed_exceeding_trials"] for x in groups)
            excess = max(x["max_positive_lower_excess_m"] for x in groups)
            lines += [
                "",
                f"按同一连杆材料点、同一参考来源和制动时刻复算，{confirmed}/{valid['trials']} 次实际位移超过 e+s，最大确认超额 {1000 * excess:.3f} mm。这批标定在空场测量机械响应，没有任务 UNKNOWN 地图。[逐物理时刻联合核查](h2/independent_combined_radius.json)",
            ]
    else:
        lines += [
            "",
            "独立物理试次已采齐，K1、K3 等待冻结表评分。[采集与进程清场回执](h2/physical_resource_released.json)",
        ]
    if phase_rows:
        for r in phase_rows:
            label = "障碍场景" if r["scene"] == "height_clutter" else "空场"
            lines += [
                "",
                f"{label}的 H2 有限搜索中，进入任务容差仍缺的终点格最少为 {r['extra_body_targeted_remaining']} 个。link1 的 10 mm 包络到四个法兰体素的最小净距为 {float(r['S6_min_mm']):.2f} mm。[搜索明细](h4/results.csv)",
            ]
    if not h6["valid"] and (folder / "h6/prelaunch_approval.json").is_file():
        lines += [
            "",
            "H6 的两次启动请求均在创建 Gazebo 进程前被自动审批拒绝。正式在线指标保留未测状态。H1 组件重放、H4 路径模拟和 H2 裸控制器标定各自单独计数。[启动审批记录](h6/prelaunch_approval.json)",
        ]
    lines += [
        "",
        "[冻结实验协议](experiment_protocol.json) · [机器可读状态](round8_status.json)",
    ]
    if (folder / "changes/manifest.json").is_file():
        lines += [
            "",
            "各步的源码变更和测试均保留在本地研究分支。两个步骤共用的提交在索引中双列，完整补丁按实际提交顺序导出。[源代码与测试补丁](changes/round8.patch) · [逐步提交索引](changes/commits.csv) · [基点、版本和 SHA256](changes/manifest.json)",
        ]
    (folder / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("round", type=Path)
    report(cli.parse_args().round)
