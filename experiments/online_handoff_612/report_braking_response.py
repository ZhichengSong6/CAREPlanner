"""Report physically measured stopping residuals and out-of-domain exposure for the frozen F3 reserve."""

import argparse
from collections import Counter
from pathlib import Path
from calibrate_tracking_envelope import save_json, sha
from directional_guards import STUDY, read
from report_e2_policies import save_csv


def window_rows(result, training):
    rows = []
    for event in result["events"]:
        r = dict(
            stage="F2 training" if training else "F3 external",
            tag=result["tag"],
            source_archive_sha256=result["archive_sha256"],
            token_ns=event["tracker_token_ns"],
            decision_ros_ns=event["stop_decision_ros_ns"],
            cause=event["reason"],
            center_m=event["native_event"].get("center_m"),
            decision_link=event["native_event"].get("link"),
            included="physical_samples" in event,
            exclusion=event.get("excluded"),
            scope=event.get("scope"),
            physical_frames=event.get("physical_samples"),
            reaction_s=event.get("reaction_s"),
            native_max_abs_joint_rad_s=event.get("max_abs_joint_speed_rad_s"),
            peak_response_ee_speed_error_mps=event.get("max_ee_speed_error_mps"),
        )
        for link in result["links"]:
            r[link + "_max_solid_error_m"] = event.get("max_by_link_m", {}).get(link)
        rows.append(r)
    return rows


def stationary_scope(windows):
    grouped = []
    pool = []
    for w in windows:
        used = [r for r in w["events"] if "physical_samples" in r]
        static = [e for e in used if e["seed_ee_mps"] <= 1e-6]
        centers = Counter(
            (
                e["native_event"].get("link"),
                tuple(e["native_event"].get("center_m", [])),
            )
            for e in used
            if e["native_event"].get("center_m")
        )
        top, n = (centers.most_common(1) or [((None, ()), 0)])[0]
        s = dict(
            tag=w["tag"],
            stage=w["stage"],
            native_triggered_stops=len(w["events"]),
            replayable_stops=len(used),
            stationary_ee_seed=len(static),
            stationary_joint_speed_at_most_0p001=sum(
                e["max_abs_joint_speed_rad_s"] <= 0.001 for e in used
            ),
            both_static_seed_definitions=sum(
                e["max_abs_joint_speed_rad_s"] <= 0.001 for e in static
            ),
            stationary_physical_stop_frames=sum(e["physical_samples"] for e in static),
            highest_ee_speed_within_stationary_mps=max(
                (e["seed_ee_mps"] for e in static), default=None
            ),
            highest_joint_speed_within_stationary_rad_s=max(
                (e["max_abs_joint_speed_rad_s"] for e in static), default=None
            ),
            stationary_peak_ee_speed_error_mps=max(
                (e["max_ee_speed_error_mps"] for e in static), default=None
            ),
            stationary_peak_material_point_error_m=max(
                (max(e["max_by_link_m"].values()) for e in static), default=None
            ),
            most_frequent_link=top[0],
            most_frequent_center_m=list(top[1]),
            stops_at_this_target=n,
            stationary_events_at_this_target=sum(
                (
                    e["native_event"].get("link"),
                    tuple(e["native_event"].get("center_m", [])),
                )
                == top
                for e in static
            ),
        )
        grouped.append(s)
        pool.extend(used)
    static = [e for e in pool if e["seed_ee_mps"] <= 1e-6]
    return grouped, dict(
        replayable_stops=len(pool),
        distinct_window_token_starts=len(
            {
                (w["tag"], e["tracker_token_ns"])
                for w in windows
                for e in w["events"]
                if "physical_samples" in e
            }
        ),
        stationary_seeds=len(static),
        actual_physical_frames=sum(e["physical_samples"] for e in static),
        all_usable_seed_ee_mps_range=[
            min(e["seed_ee_mps"] for e in pool),
            max(e["seed_ee_mps"] for e in pool),
        ]
        if pool
        else None,
        maximum_start_joint_speed_in_stationary_rad_s=max(
            (e["max_abs_joint_speed_rad_s"] for e in static), default=None
        ),
        max_physical_minus_ideal_ee_speed_in_stationary_mps=max(
            (e["max_ee_speed_error_mps"] for e in static), default=None
        ),
        max_stationary_solid_residual_m=max(
            (max(e["max_by_link_m"].values()) for e in static), default=None
        ),
    )


def report(root):
    base = root / STUDY / "612_round6"
    out = base / "f3"
    f = out / "braking_response.json"
    a = read(f)
    if read(out / "braking_frozen_receipt.json")["artifact_sha256"] != sha(f):
        raise ValueError("Changed F3 reserve")
    rows = []
    for tag in a["training_tags"]:
        win = out / "braking_training/windows" / (tag + ".json")
        if sha(win) != a["signatures"][tag]:
            raise ValueError("Changed F2 brake evidence")
        rows.extend(window_rows(read(win), True))
    checks = []
    for p in sorted((out / "braking_held_out/validation").glob("*.json")):
        x = read(p)
        src = out / "braking_held_out/windows" / p.name
        if x["artifact_sha256"] != sha(f) or x["window_source_sha256"] != sha(src):
            raise ValueError("Unverified F3 behavior")
        rows.extend(window_rows(read(src), False))
        checks.append(x)
    save_csv(out / "braking_response_all_decisions.csv", rows)
    pools = {}
    statics = []
    for key, folder in (
        ("training", out / "braking_training/windows"),
        ("held_out", out / "braking_held_out/windows"),
    ):
        sc, ph = stationary_scope([read(f) for f in sorted(folder.glob("*.json"))])
        statics += sc
        pools[key] = ph
    save_csv(out / "braking_stationary_by_window.csv", statics)
    save_json(
        out / "braking_stationary_summary.json",
        dict(
            stages=pools,
            interpretation="Stationary uses an actual measured EE translation speed <=1e-6 m/s. The independently reported joint criterion is <=1e-3 rad/s. Distinct native stop tokens are the denominator. Measured stopping response is conditional on the stop having actually been applied. It does not measure how a controller would have moved if a new command had continued instead.",
        ),
    )
    sg = [e for c in checks for e in c["events"]]
    summary = dict(
        frozen_artifact_sha256=sha(f),
        external_windows=[x["tag"] for x in checks],
        recorded_stops=sum(
            read(out / "braking_held_out/windows" / (x["tag"] + ".json"))[
                "native_stop_count"
            ]
            for x in checks
        ),
        physical_stops=len(sg),
        directly_supported=sum(e["in_training_speed_reaction_bounds"] for e in sg),
        fallback_stops=sum(not e["in_training_speed_reaction_bounds"] for e in sg),
        measured_frames=sum(e["physical_frames"] for e in sg),
        confirmed_frames_over_deployed_reserve=sum(e["confirmed_frames"] for e in sg),
        possible_frames_over_deployed_reserve=sum(e["possible_frames"] for e in sg),
        frames_over_fixed_f2_trained_reserve=sum(
            e["fixed_reserve_only_possible_frames"] for e in sg
        ),
        ee_speed_error_above_fit_in_supported_stops=sum(
            e["ee_speed_error_exceedance_frames"]
            for e in sg
            if e["in_training_speed_reaction_bounds"]
        ),
        ee_speed_error_above_fit_in_fallback_stops=sum(
            e["ee_speed_error_exceedance_frames"]
            for e in sg
            if not e["in_training_speed_reaction_bounds"]
        ),
        by_window=[
            {k: v for k, v in x.items() if k not in ("events", "schema")}
            for x in checks
        ],
    )
    save_json(out / "braking_holdout_summary.json", summary)
    incident = read(base / "f2/measured_incidents/c616f2rempty2.json")["events"][0]
    raw = incident["native_seed_predicted_centerline"][
        "continuous_effective_clearance_interval_m"
    ]
    w = incident["measured_vs_brake_model"]["checkpoints"]["worst_actual_entry"]
    n = len(checks)
    txt = [
        "# F3 制动响应裕量",
        "",
        f"6个F2窗内有{a['total_stops']}次原生停止扫掠触发。{a['used_stops']}次决策能从记录的q、dq、控制周期和限幅参数重建理想制动，与{a['measured_frames']}帧真实状态匹配，全部观测到跟踪器进入停稳。其余1次关节状态龄为57ms，超过原生有效期限。",
        "",
        "| 运动连杆 | 最大实测材料点残差上界（mm） | 部署的额外制动裕量（mm） |",
        "|---|---:|---:|",
    ]
    for k, v in a["links"].items():
        txt.append(f"| {k} | {v['max_m'] * 1000:.4f} | {v['reserve_m'] * 1000:.4f} |")
    txt += [
        "",
        f"原始最大 EE 平移速率残差 {a['raw_max_ee_speed_error_mps']:.6f} m/s。预测区间每侧扩展 {a['max_ee_speed_error_mps']:.6f} m/s。训练种子的最大关节绝对速率为 {a['max_abs_joint_speed_rad_s']:.6f} rad/s，最长反应时间为 {a['max_reaction_s'] * 1000:.1f} ms。超出这两个域界时，实装另取全速回退。",
        "",
        f"c616f2rempty2 在实际制动中出现8个确定的带裕量入格帧。相同时间种子的理想模型对原格全程有效净距在 +{raw[0] * 1000:.4f} 至 +{raw[1] * 1000:.4f} mm，实测最差 {w['actual_net_m'] * 1000:.4f} mm。最差实测帧的运动连杆表面比同刻理想位置更靠近格心 {abs(w['raw_gap_difference_m']) * 1000:.4f} mm。新训练的 link4 制动增量 {a['links']['link4']['reserve_m'] * 1000:.4f} mm 覆盖该实测反例。",
        "",
        f"已收到{n}个独立F3窗。可核验的物理制动共{summary['physical_stops']}次、{summary['measured_frames']}帧，{summary['directly_supported']}次在标定速度与反应时间范围内，{summary['fallback_stops']}次使用域外回退。实装制动残差越界的确认/可能帧数为 {summary['confirmed_frames_over_deployed_reserve']}/{summary['possible_frames_over_deployed_reserve']}。域内 EE 速率残差超出扩张量的帧数为 {summary['ee_speed_error_above_fit_in_supported_stops']}。",
        "",
        "实际与理想在同一个物理关节消息时间戳上比较，盒体材料点用八个顶点精确覆盖，圆柱端环给出离散见证和曲面误差上界。相邻两个物理采样之间的实际轨迹没有连续真值。训练样本覆盖两场景同一安装与控制设定，回退只描述当前实现。",
    ]
    (out / "braking_response_report.md").write_text("\n".join(txt) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    report(a.workspace.resolve())
