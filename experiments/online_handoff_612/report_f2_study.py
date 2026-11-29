"""Report per-bin validation support, stationary residuals and reproducible URDF speed lookup cases."""

import argparse
import csv
from pathlib import Path
import numpy as np

from audit_volumetric_unknown import URDF
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import RobotGeometry, distance
from directional_guards import STUDY, read
from f2_speed_calibration import BINS, EDGES, ee_speed, group_speed
from f2_speed_margins import margin_at_state, read_set
from report_e2_policies import save_csv
from unknown_distance_tracking import endpoint_transform


def lookup_examples(g, art):
    endpoint = endpoint_transform(g)
    q = np.array([0.12, -0.18, 0.22, -0.09, 0.17, -0.07, 0.11])
    v = np.array([0.1, -0.3, 0.2, 0.1, 0.2, -0.08, 0.44])
    unit = ee_speed(g, q[None], v[None], endpoint)[0]
    result = []
    for target in (0.0, 0.0000005, 0.001, 0.015, 0.025, 0.06, 0.13, 0.25):
        dq = v * target / unit
        speed, b, m = margin_at_state(g, art, q, dq, endpoint=endpoint)
        result.append(
            dict(
                q=q.tolist(),
                dq=dq.tolist(),
                ee_speed_mps=speed,
                bin=b,
                link_margins_m=m,
            )
        )
    return result


def three_mm(g, art):
    q = np.zeros(7)
    center = np.array([0.078, 0.0, 0.072])
    geom = g.poses(art["links"], q[None])
    per = {}
    for p in g.primitives:
        if p["link"] not in geom:
            continue
        mat = geom[p["link"]][0] @ p["origin"]
        s = float(distance(p, (center - mat[:3, 3]) @ mat[:3, :3]))
        per[p["link"]] = min(s, per.get(p["link"], np.inf))
    kin = endpoint_transform(g)
    dq = np.eye(7)[1]
    v = ee_speed(g, q[None], dq[None], kin)[0]
    states = {}
    for name, vel in (("static", np.zeros(7)), ("moving", dq * 0.03 / v)):
        speed, bin_num, margin = margin_at_state(g, art, q, vel, endpoint=kin)
        net = {link: per[link] - m for link, m in margin.items()}
        states[name] = dict(
            speed_mps=speed,
            bin=bin_num,
            min_clearance_m=min(net.values()),
            link_margin_m=margin["link1"],
            accept=all(v > 1e-8 for v in net.values()),
            dq=vel.tolist(),
        )
    if (
        abs(per["link1"] - 0.003) > 1e-10
        or not states["static"]["accept"]
        or states["moving"]["accept"]
    ):
        raise ValueError("Three millimetre fixture failed real-geometry replay")
    return dict(
        type="deterministic geometric fixture",
        q_rad=q.tolist(),
        target_center_m=center.tolist(),
        support="single hypothetical UNKNOWN lattice center on a 50 mm grid translated to this point. It is not a measured case014 map or an online issuance.",
        distances_to_moving_link_solids_m=per,
        static=states["static"],
        moving=states["moving"],
    )


def study(root, out):
    art = read(out / "tracking_speed_envelope.json")
    receipt = read(out / "frozen_receipt.json")
    if sha(out / "tracking_speed_envelope.json") != receipt["sha256"]:
        raise ValueError("Artifact identity mismatch")
    split = read(out / "window_split.json")["windows"]
    data = read_set(out, list(split))
    bands = []
    res = []
    allscope = {}
    for role in ("train", "calibration", "holdout"):
        group = {t: d for t, d in data.items() if split[t]["role"] == role}
        reference = np.concatenate([d["reference_mps"] for d in group.values()])
        actual = np.concatenate([d["measured_mps"] for d in group.values()])
        src = {
            k: group_speed(x)
            for k, x in [("reference", reference), ("delivered_measured", actual)]
        }
        lo = np.vstack([d["lower_m"] for d in group.values()])
        hi = np.vstack([d["upper_m"] for d in group.values()])
        allscope[role] = dict(
            samples=len(lo),
            windows=len(group),
            max_reference_ee_speed_mps=float(reference.max()),
            max_measured_ee_speed_mps=float(actual.max()),
        )
        for b, label in enumerate(BINS):
            take = (src["reference"] == b) | (src["delivered_measured"] == b)
            n = int(take.sum())
            for j, (link, v) in enumerate(art["links"].items()):
                bounded = hi[take, j]
                surface = lo[take, j]
                m = v["margin_m"][b]
                bands.append(
                    dict(
                        role=role,
                        link=link,
                        bin=label,
                        frames=n,
                        reference_frames=int((src["reference"] == b).sum()),
                        delivered_measured_frames=int(
                            (src["delivered_measured"] == b).sum()
                        ),
                        confirmed_overruns=int((surface > m + 1e-12).sum()),
                        bound_only_overruns=int(
                            ((bounded > m + 1e-12) & (surface <= m + 1e-12)).sum()
                        ),
                        max_sampled_error_m=float(surface.max()) if n else None,
                        max_solid_error_bound_m=float(bounded.max()) if n else None,
                        p999_solid_error_bound_m=float(np.percentile(bounded, 99.9))
                        if n
                        else None,
                        margin_m=m,
                        support=v["support"][b],
                        max_upper_minus_lower_m=float(max(bounded - surface))
                        if n
                        else None,
                    )
                )
        with (out / (role + "_stationary.csv")).open() as f:
            samples = list(csv.DictReader(f))
        for link in art["links"]:
            for scope in [
                "stationary_all",
                "stationary_within_100ms_of_moving",
                "stationary_after_100ms",
            ]:
                for source in ("reference", "measured"):
                    rs = [
                        r
                        for r in samples
                        if (r["source"], r["scope"], r["link"]) == (source, scope, link)
                    ]
                    worst = (
                        max(rs, key=lambda r: float(r["max_upper_m"])) if rs else None
                    )
                    res.append(
                        dict(
                            role=role,
                            source=source,
                            scope=scope,
                            link=link,
                            windows=len(rs),
                            frames=sum(int(r["frames"]) for r in rs),
                            max_upper_m=float(worst["max_upper_m"]) if worst else None,
                            tag=worst["tag"] if worst else None,
                            ros_ns=int(worst["ros_ns"]) if worst else None,
                        )
                    )
    save_csv(out / "all_splits_per_link_speed.csv", bands)
    save_csv(out / "all_splits_stationary_residuals.csv", res)
    g = RobotGeometry(root / STUDY / "612_round3/replay_runtime" / URDF)
    fixture = three_mm(g, art)
    save_json(
        out / "lookup_golden_cases.json",
        dict(
            artifact_sha256=receipt["sha256"],
            edges_mps=list(EDGES),
            cases=lookup_examples(g, art),
            three_mm=fixture,
        ),
    )
    cohorts = {
        role: read(out / (role + "_report.json"))
        for role in ("train", "calibration", "holdout")
    }
    old = read(root / STUDY / "612_round5/e1/tracking_envelope.json")
    legacy = {
        link: dict(
            old_e1_m=old["links"][link]["tracking_inflation_m"],
            new_fallback_m=v["fallback_m"],
        )
        for link, v in art["links"].items()
    }
    if not all(v["new_fallback_m"] > v["old_e1_m"] for v in legacy.values()):
        raise ValueError(
            "Global E1 floor influenced F2 fitting; disclose this dependency"
        )
    detail = dict(
        schema="care_f2_study_v1",
        artifact_sha256=receipt["sha256"],
        geometry_sha256=g.sha,
        partitions=allscope,
        legacy_floors_nonbinding=legacy,
        reference_and_measured_result={
            k: {
                a: b
                for a, b in v.items()
                if a
                in (
                    "windows",
                    "samples",
                    "confirmed_overruns",
                    "bound_only_overrun_frames",
                    "worst_signed_excess_m",
                )
            }
            for k, v in cohorts.items()
        },
        maximum_unrounded_speed_mps=max(
            max(r["max_reference_ee_speed_mps"], r["max_measured_ee_speed_mps"])
            for r in allscope.values()
        ),
        independent_scope="No F2 measurements from the holdout were accessed before freezing. The same historical windows were previously used in E1 research. The previous E1 global margin is a nonbinding fallback floor on every link. New online windows are separate prospective evidence.",
    )
    save_json(out / "historical_summary.json", detail)
    lines = [
        "# F2 历史标定与盲检",
        "",
        f"冻结的模型 SHA256 为 `{receipt['sha256']}`。首个真实新窗另外计分。",
        "",
        "| 用途 | 整窗 | 同步样本 | 确认越界 | 仅曲面上界越界 | 最小剩余裕量（mm） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, title in [
        ("train", "训练"),
        ("calibration", "校准"),
        ("holdout", "历史盲检"),
    ]:
        v = cohorts[k]
        lines.append(
            f"| {title} | {v['windows']} | {v['samples']:,} | {v['confirmed_overruns']} | {v['bound_only_overrun_frames']} | {-v['worst_signed_excess_m'] * 1000:.3f} |"
        )
    lines += [
        "",
        "按阶段与场景分层，在读取 F2 跟踪误差前以窗口标识的 SHA256 排序分组。19 个历史盲窗在模型冻结后首次用于 F2 计算。这些历史数据在前轮参与过 E1 研究。此前 E1 给出的全速裕量在七个连杆上都小于本轮独立训练与校准的回退值。",
        "",
        "| 运动连杆 | 静止 | 至 0.02 | 至 0.05 | 至 0.10 | 至 0.20 | 超过 0.20 的回退 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for link, row in art["links"].items():
        lines.append(
            "| "
            + link
            + " | "
            + " | ".join(f"{x * 1000:.3f}" for x in row["margin_m"])
            + " |"
        )
    lines += [
        "",
        "表内裕量单位为 mm，分档速度单位为 m/s。静止上限 10⁻⁶ m/s，各档包含其右端点。每个同步样本分别按已下发参考速度、当时已到达跟踪器的最新实测状态速度检验。关节转动而 EE 平移速度接近零，以及进入保持后的残余误差均保留。",
        "",
        f"历史实测覆盖的最高 EE 平移速度为 {detail['maximum_unrounded_speed_mps']:.6f} m/s。高于 0.20 m/s 的档没有训练、校准或盲检样本，使用各连杆的全速保守回退值。该速度域的覆盖性仍待实测。",
        "",
        f"3 mm 几何判例使用 link1 的真实法兰模型，且给出独立平移的测试地图格心。静止裕量 {fixture['static']['link_margin_m'] * 1000:.3f} mm，有效净距 {fixture['static']['min_clearance_m'] * 1000:.3f} mm。相同姿态以 0.03 m/s 通过时，裕量 {fixture['moving']['link_margin_m'] * 1000:.3f} mm，有效净距 {fixture['moving']['min_clearance_m'] * 1000:.3f} mm。其余六连杆的静止裕量均超过 3 mm。",
        "",
        "逐连杆的经验极值、p99.9、上下界与样本分母见 `all_splits_per_link_speed.csv`。保持切换后头 100 ms 的统计单列在 `all_splits_stationary_residuals.csv`。单帧查询的 q、dq、速度、各连杆裕量及 3 mm 几何姿态见 `lookup_golden_cases.json`。",
    ]
    (out / "historical_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    root = a.workspace.resolve()
    study(root, root / STUDY / "612_round6/f2")
