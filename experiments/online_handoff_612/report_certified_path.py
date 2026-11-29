"""Summarize the actual H3 service replay and bounded H5 physical recordings."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def dump_csv(path, fields, records):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def replay(folder):
    src = read(folder / "h3/ros_service_replay.json")
    bounds = read(folder / "h4/g2_full_speed_workspace_bound.json")
    grids = read(folder / "h4/g5_global_speed_start.json")
    if not src["cases"] or [r["tag"] for r in src["cases"]] != [
        g["tag"] for g in grids
    ]:
        raise ValueError("H3 service replay and clearance scan use different episodes")
    p50, p90 = src["p50_p90_rpc_s"]
    lines = [
        "# 认证路径执行与回放",
        "",
        f"原生 ROS 服务在三张归档地图上收到 {src['total_calls']} 次请求。端到端耗时 p50 为 {1000 * p50:.2f} ms，p90 为 {1000 * p90:.2f} ms。服务先在请求指定的地图上认证实测起点，再尝试搜索路径。",
        "",
        "|归档窗口|地图 ROS 时间（s）|服务结果|首个阻挡部件|签发段数|仅重参数化的最大关节偏差（rad）|",
        "|---|---:|---|---|---:|---:|",
    ]
    for r, g in zip(src["cases"], grids):
        if r["map_sha256"] != g["grid_sha256"] or r["map_ns"] != g["map_ns"]:
            raise ValueError("H3 clearance scan used a different map")
        verdict = r["full_speed_verdict"]
        lines.append(
            f"|{r['tag']}|{r['map_ns'] / 1e9:.3f}|{verdict['reason']}|{verdict['witness']['primitive']}|{r['signed_count']}|{r['time_parameterization_only_max_error_rad']:.2e}|"
        )
    lines += [
        "",
        "第一张起始地图中，每条运动连杆都存在全速度域裕量无法满足的真实 UNKNOWN 格心。原生几何检查还要求加上裕量后的连杆处于地图边界内。下表中的局部路径裕量仅用于解释 H4 的离线结果。",
        "",
        "|连杆|最近 UNKNOWN 格索引|实测起点净距（mm）|H3 全速度域所需（mm）|H4 脚本路径起点所需（mm）|",
        "|---|---|---:|---:|---:|",
    ]
    for link in grids[0]["links"]:
        lines.append(
            f"|{link['link']}|{link['cell']}|{1000 * link['clearance_m']:.2f}|{1000 * link['global_reserve_m']:.2f}|{1000 * link['scripted_edge_reserve_m']:.2f}|"
        )
    blocked = sum(
        r["rejected_for_every_pose_even_for_a_point"] for r in bounds["links"]
    )
    lines += [
        "",
        f"地图高度 {bounds['grid_width_m'][2]:.2f} m，任一点到较近上下边界的距离最多 {1000 * bounds['grid_width_m'][2] / 2:.0f} mm。原始 G2 包络中有 {blocked} 条连杆的全速度域裕量单独就超过这个距离。这给出了与采样量无关的地图边界判据。硬底线仍为 5 mm。",
        "",
        "开关 `CARE_CERTIFIED_PATH_EXEC=true` 启用按地图和包络 SHA 绑定的认证服务及分段执行。认证后使用同一直线关节路径生成梯形速度、刹车和保持尾段。每段通过原有终审，后继段需在前段刹车点前通过。超时或地图变化引发拒绝时先执行已审尾段，再从实测停点重新认证一次。默认关闭。",
        "",
        "三张地图上都没有取得在线签发样本。几何单测还覆盖单关节路径、转角、签发曲线身份、刹车期限和已知占据拒绝。表中关节偏差来自对归档路径的时间参数化；在线 P1 另计实际签发段。",
        "",
        "[ROS 服务原始记录](ros_service_replay.json) · [逐连杆净距与地图 SHA](../h4/g5_global_speed_start.json) · [全域判据](../h4/g2_full_speed_workspace_bound.json) · [单元测试](test.log)",
    ]
    lifecycle = folder / "h3/owner_replay.json"
    if lifecycle.is_file():
        episodes = read(lifecycle)["episodes"]
        returns = sum(
            len(r["return_requests"]) == 1
            and r["return_requests"][0]["reason"] == "certified_path_invalidated"
            and r["raw_submissions"] == 0
            for r in episodes
        )
        lines += [
            "",
            f"把原始观测请求、受理回执、地图和实测关节状态交给生产执行器做内存回放，{returns}/{len(episodes)} 次均通过原 token 返回具名结果 certified_path_invalidated，提交运动候选数为零。[逐事件回执](owner_replay.json)",
        ]
    phased = folder / "h3/phase_owner_replay.json"
    if phased.is_file():
        checks = [
            event
            for episode in read(phased)["episodes"]
            for event in episode["events"]
            if event["event"] == "certification"
        ]
        if (
            all(e["reason"] == "certified_phase_without_evidence" for e in checks)
            and checks
        ):
            lines += [
                "",
                f"使用冻结 H2 表重放同一组三次原生请求时，完整速度域内有 {len(checks[0]['missing_phase_bins'])} 个连杆、阶段与速度分档的组合缺少标定。服务逐项回报缺证，规划器收到具名退出。腕部保持档单独通过的姿态仍受完整路径认证约束。[H2 执行器回放](phase_owner_replay.json) · [各连杆实测包络](../h2/capabilities.json)",
            ]
    (folder / "h3/report.md").write_text("\n".join(lines) + "\n")


def live(folder):
    rows, certificates = [], []
    fields = [
        "tag",
        "target",
        "complete_contacts",
        "certification_calls",
        "signed",
        "p1_peak_rad",
        "first_motion_ms",
        "d_min_mm",
        "volume_upper_mm",
        "unsafe",
        "robot_contact_frames",
        "packet_writes",
        "outcome",
    ]
    for p in sorted((folder / "h5").glob("*_h5.json")):
        run = read(p)
        trials = run["sessions"]
        motion = [
            s["sign_to_motion_ms"] for s in trials if s["sign_to_motion_ms"] is not None
        ]
        record = dict(
            tag=run["tag"],
            target=run["cell"],
            complete_contacts=run["complete_contacts"],
            certification_calls=len(run["certifier_elapsed_s"]),
            signed=len(run["signed"]),
            p1_peak_rad=max((s["path_error_rad"] for s in run["signed"]), default=None),
            first_motion_ms=min(motion, default=None),
            d_min_mm=1000 * run["d_min_m"],
            volume_upper_mm=1000 * run["penetration_upper_m"],
            unsafe=run["execution_audit_unsafe"],
            robot_contact_frames=run["moving_contact_frames"],
            packet_writes=run["raw_packet_writes"],
            outcome="success"
            if run["success"]
            else run["benchmark_window"].get("directed_termination") or "window_ended",
        )
        for event in run["events"]:
            if event["event"] == "certification":
                witness = event.get("witness") or {}
                certificates.append(
                    dict(
                        tag=run["tag"],
                        token=event["token"],
                        map_ns=event.get("map_ns"),
                        map_sha256=event.get("map_sha256"),
                        elapsed_wall_ms=1000 * event["elapsed_wall_s"],
                        reason=event["reason"],
                        primitive=witness.get("primitive"),
                        reserve_m=witness.get("signed_reserve_m"),
                    )
                )
        rows.append(record)
    dump_csv(folder / "h5/windows.csv", fields, rows)
    dump_csv(
        folder / "h5/certifications.csv",
        [
            "tag",
            "token",
            "map_ns",
            "map_sha256",
            "elapsed_wall_ms",
            "reason",
            "primitive",
            "reserve_m",
        ],
        certificates,
    )
    lines = [
        "# 定向观测窗口",
        "",
        f"已完成源归因的物理窗口共 {len(rows)} 个。每个窗口关联实测运动、执行审核、全场接触和原始 ToF 写入。",
        "",
        "|目标格|有完整接触的窗口数|成功|认证请求数|签发段数|可溯源写入包|最小实测净距（mm）|",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for target in (16937, 20623):
        valid = [r for r in rows if r["complete_contacts"] and r["target"] == target]
        measured = min((r["d_min_mm"] for r in valid), default=None)
        val = "待测" if measured is None else f"{measured:.3f}"
        lines.append(
            f"|{target}|{len(valid)}|{sum(r['outcome'] == 'success' for r in valid) if valid else '待测'}|{sum(r['certification_calls'] for r in valid)}|{sum(r['signed'] for r in valid)}|{sum(r['packet_writes'] for r in valid)}|{val}|"
        )
    if certificates:
        import numpy as np

        times = [c["elapsed_wall_ms"] for c in certificates]
        lines += [
            "",
            f"在线认证耗时的 p50 / p90 为 {median(times):.2f} / {np.percentile(times, 90):.2f} ms，分母为 {len(times)} 个真实请求。",
        ]
    lines += [
        "",
        "[逐窗记录](windows.csv) · [逐次认证、地图来源和拒绝依据](certifications.csv) · [物理接触计数](../contacts/)",
    ]
    (folder / "h5/results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("round", type=Path)
    args = cli.parse_args()
    replay(args.round)
    live(args.round)
