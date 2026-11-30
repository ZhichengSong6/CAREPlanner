"""Join finite optical searches and continuous exclusions for the starting component."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from j4_start_aperture import CELLS
from oracle_exploration import STUDY, read


def bank_counts(folder, cuts):
    frozen = read(folder / "result.json")
    seen = set()
    counts = {c: np.zeros(4, int) for c in CELLS}
    for name, info in frozen["sources"].items():
        path = folder / (name + ".npz")
        if sha(path) != info["source"]:
            raise ValueError("Branch index changed")
        with np.load(path) as z:
            q, idx, values = z["q"], z["free_index"], z["free"]
            for j, state in enumerate(q):
                key = tuple(state.round(8))
                if key in seen:
                    continue
                seen.add(key)
                cells = set(np.intersect1d(values[idx[j] : idx[j + 1]], CELLS))
                inside = True
                flags = [True]
                for a in (0, 1, 3):
                    lo, hi = cuts[str(a)]
                    inside = inside and lo < state[a] < hi
                    flags.append(inside)
                for target in cells:
                    counts[target] += flags
    return len(seen), {k: list(map(int, v)) for k, v in counts.items()}


def summarize(root):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline/start_aperture"
    rec = p / "continuous/relaxed_union_of_verified_transits/result.json"
    cuts = read(rec)
    cl = p.parent / "closure"
    n, counts = bank_counts(cl, cuts["q_bounds_for_reachable_motion"])
    paths = dict(
        separators=rec,
        frusta=p / "continuous/frusta.json",
        native_samples=p / "6202591/result.json",
        inverse_from_inside=p / "inverse_inside.json",
        inverse_reflector=p / "inverse_reflector.json",
        inverse_hinge_positive=p / "hinge_inverse/17875/result.json",
        inverse_hinge_negative=p / "hinge_inverse/16127/result.json",
        previous_cell_bank=cl / "result.json",
    )
    source = {k: read(f) for k, f in paths.items()}
    fr = source["frusta"]["rows"]
    near = source["native_samples"]
    ik = source["inverse_from_inside"]["results"]
    refl = source["inverse_reflector"]["trials"]
    cells = {}
    for c in CELLS:
        rs = [x for x in fr if x["cell"] == c]
        ip = [v for v in ik if v["cell"] == c]
        valid = [
            v
            for v in ip
            if not (v["unknown"] or v["occupied"] or v["geometric_issues"])
        ]
        virtual = [
            v
            for v in valid
            if v["final_virtual_miss_variable_m"] < 0
            and v["minimum_final_constraint_m"] >= -1e-6
        ]
        v = near["best_original_map"].get(str(c))
        cells[c] = dict(
            writers_after_all_then_q1_q2_q4_filters=counts[c],
            frustum_excluded_heads=[v["head"] for v in rs if v["fully_excluded"]],
            frustum_unresolved_heads=[v["head"] for v in rs if not v["fully_excluded"]],
            original_map_signed_cube_margin_m=(None if v is None else v["margin_m"]),
            physical_native_sample_writers=near["accepted_unique_counts"][str(c)],
            inverse_proposals=len(ip),
            geometrically_clear_inverse=len(valid),
            clear_poses_with_virtual_sample_certainly_inside=len(virtual),
            native_writes_from_inverse=sum(
                bool(v["native_original_map_writes"]) for v in ip
            ),
        )
        if c != 20623:
            key = "inverse_hinge_positive" if c == 17875 else "inverse_hinge_negative"
            donor = source[key]["proposals"]
            cells[c].update(
                inverse_from_outside_with_physical_returns=len(donor),
                fewest_unknown_on_frozen_map=min(
                    [len(v["unknown"]) for v in donor], default=None
                ),
                fewest_unknown_after_previous_physical_pool=min(
                    [len(v["remaining_after_previous_closure"]) for v in donor],
                    default=None,
                ),
            )
    surface = {}
    for h in [4, 5]:
        valid = [
            v
            for v in refl
            if v["head"] == h
            and not (v["occupied"] or v["missing"] or v["issues"])
            and v["minimum_constraint_m"] >= -1e-6
        ]
        best = min(valid, key=lambda x: x["final_surface_slack_m"]) if valid else None
        surface[h] = dict(
            tested=sum(r["head"] == h for r in refl),
            native_clear=len(valid),
            best_surface_gap_m=None
            if best is None
            else best["final_surface_slack_m"] - 0.0001,
            native_writes=sum(bool(r["native_original_map_writes"]) for r in valid),
        )
    writes = sum(
        v["physical_native_sample_writers"] + v["native_writes_from_inverse"]
        for v in cells.values()
    ) + sum(v["native_writes"] for v in surface.values())
    result = dict(
        original_unique_poses=n,
        source_map_sha256=cuts["original_native_map_sha256"],
        on_background_cpu_only=True,
        ceiling_map="physical_q0 and finite 46909-view optimistic closure plus all retained prior certified transits",
        continuous_bounds_rad=cuts["q_bounds_for_reachable_motion"],
        cells=cells,
        reflector=surface,
        initial_native_clear_q=near["initial_unique_source_eligible_poses"],
        new_perturbation_proposals=sum(v["proposed"] for v in near["history"][1:]),
        evaluated_native_after_initial_geometry_filter=sum(
            v["evaluated_after_initial_clearance"] for v in near["history"]
        ),
        inverse_eligible_start_seeds=source["inverse_from_inside"]["eligible_seeds"],
        native_focused_pose_writes=writes,
        verified_new_paths=None
        if not writes
        else "requires route-specific independent verification",
        input_sha256={k: sha(f) for k, f in paths.items()},
    )
    save_json(p / "summary.json", result)
    if writes:
        raise ValueError(
            "An admissible write requires a fresh timed route and native audits before reporting"
        )
    a = cells
    lines = [
        "# 空场起始连通区域的定向观测核查",
        "",
        "原始 case014 空场地图冻结于任务开始。完整 50 mm 体素、25 mm 写格与端点保护、八个真实传感器及七个运动连杆均沿用部署数据。三格定向搜索获得的新可签发观测路线为 0。",
        "",
        "| 目标格 | 原库可写姿态 | 通过 q1 | 再通过 q2 | 再通过 q4 | 在连续角域内整个视锥避开目标格的头 | 仍待物理证据的头 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for c, row in cells.items():
        counts_ = " | ".join(
            str(k) for k in row["writers_after_all_then_q1_q2_q4_filters"]
        )
        closed = ", ".join(map(str, row["frustum_excluded_heads"]))
        open_ = ", ".join(map(str, row["frustum_unresolved_heads"]))
        lines.append(f"| {c} | {counts_} | {closed} | {open_} |")
    proofs = [r for r in cuts["tested"] if r["full_section_excluded"]]
    n_boxes = sum(v["blocked_leaf_count"] for v in proofs)
    lines += [
        "",
        f"起点满足 q1=q2=q4=0。先前的 ±0.24 rad 第一关节截面之外，这次又用 {n_boxes:,} 个区间叶盒封闭了 q2=±0.22 rad 和 q4=±0.95 rad 四个截面。每个盒至少有一条近端连杆违反静止安全半径。每个关节对材料点的臂长界覆盖了盒内的连续姿态，所有远端关节保留全物理区间。截面在把既有来源能提供的格都乐观置为 FREE 后仍然成立；未搜索的新观测若能打开其他格，必须重算这些边界。 [逐截面证据](continuous/relaxed_union_of_verified_transits/result.json) · [逐头视锥证据](continuous/frusta.json)",
        "",
        f"从原地图可用的 {result['initial_native_clear_q']:,} 个姿态出发，另外提出 {result['new_perturbation_proposals']:,} 个定向扰动，{result['evaluated_native_after_initial_geometry_filter']:,} 个初始及新增姿态通过距离预筛后实际渲染。20623 在本组可用输入中未找到距完整格 140 mm 以内的写格样点。17875、16127 样点离格的最小切比雪夫间距分别为 {-1000 * a[17875]['original_map_signed_cube_margin_m']:.3f}、{-1000 * a[16127]['original_map_signed_cube_margin_m']:.3f} mm。这两个数只描述所查姿态。 [实际样点与源像素](6202591/result.json)",
        "",
        f"对剩余传感头在起始角域中做了 {len(ik)} 次固定像素反解。在头 4、5 上，{a[20623]['clear_poses_with_virtual_sample_certainly_inside']} 次找到可将虚拟格点放入 20623 的无碰姿态；用物理反射器重建后，八头原生地图在这些姿态均未写入 20623。另优化 {len(refl)} 组真实材料反射位置；静态合格且符合约束的结果中，头4、5的最佳射线上反射点距所选材料表面仍有 {surface[4]['best_surface_gap_m'] * 1000:.1f}、{surface[5]['best_surface_gap_m'] * 1000:.1f} mm。这是本次优化的最小实得间距，不能外推成全域下界。 [域内像素反解](inverse_inside.json) · [指定实体反射器的结果](inverse_reflector.json)",
        "",
        f"从能真实写入支撑格的另一侧反解，17875 得到 {a[17875]['inverse_from_outside_with_physical_returns']} 个保留了真实自由样点的解，原图最少仍缺 {a[17875]['fewest_unknown_on_frozen_map']} 格；16127 得到 {a[16127]['inverse_from_outside_with_physical_returns']} 个，最少缺 {a[16127]['fewest_unknown_on_frozen_map']} 格。两个方向均没有可交给原始曝光时钟重放的新增合格路径。[17875](hinge_inverse/17875/result.json) · [16127](hinge_inverse/16127/result.json)",
        "",
        "20623 的外部地面回波在原空场已由独立几何证据排除。这次仅排除表中给出的所有姿态或传感器组合。剩余头的其他自遮挡和自身回波构型、先写新支撑格后再移动的时序仍未穷尽。原报告中能在原始时钟按时写入 14409 的部分路径仍成立，空场安全到达 X1 仍缺完整见证。[原始部分路径](../../shared_observation_receipts.json) · [逐项原始数据摘要](summary.json)",
    ]
    (p / "report.md").write_text("\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    summarize(p.parse_args().workspace)
