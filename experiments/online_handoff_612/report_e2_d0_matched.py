"""Compare the old D0 and E2 classifications on identical recorded joint-state ROS stamps."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from directional_guards import STUDY, read
from e2_evidence_replay import VARIANTS
from e2_window_inputs import write

EPS_M = 1e-12


def join_stamps(old, new):
    if (
        not len(old)
        or not len(new)
        or np.any(np.diff(old) <= 0)
        or np.any(np.diff(new) <= 0)
    ):
        raise ValueError("One real joint state is required per unique timestamp")
    times, ix, iy = np.intersect1d(old, new, return_indices=True)
    nearest = np.searchsorted(new, old)
    error = np.minimum(
        abs(old - new[np.clip(nearest, 0, len(new) - 1)]),
        abs(old - new[np.clip(nearest - 1, 0, len(new) - 1)]),
    )
    return (
        times,
        ix,
        iy,
        dict(
            old_recorded=len(old),
            new_recorded=len(new),
            exact_matches=len(times),
            unmatched_old=len(old) - len(times),
            unmatched_new=len(new) - len(times),
            maximum_matched_error_ns=0 if len(times) else None,
            maximum_nearest_new_error_all_old_ns=int(error.max()),
            p50_nearest_new_error_all_old_ns=float(np.median(error)),
            old_stamp_sequence_sha256=hashlib.sha256(
                np.asarray(old, "<i8").tobytes()
            ).hexdigest(),
            new_stamp_sequence_sha256=hashlib.sha256(
                np.asarray(new, "<i8").tobytes()
            ).hexdigest(),
        ),
    )


def signs(values):
    vol = values[:, 0] > 0
    surface = values[:, 1] > EPS_M
    return {
        "volume_center_only": vol,
        "surface_positive": surface,
        "center_or_surface": vol | surface,
        "archived_zero_center_or_surface": vol | (values[:, 1] > 0),
    }


def events_mask(mask, ix, iy):
    separated = (np.diff(ix) > 1) | (np.diff(iy) > 1)
    return int(np.sum(mask & np.r_[True, (~mask[:-1]) | separated])) if len(mask) else 0


def generate(root, out, tags):
    from report_e2_policies import digest, save_csv

    d0 = root / STUDY / "612_round4/d0"
    by = []
    checks = []
    examples = []
    for tag in sorted(tags):
        f = d0 / "frames" / (tag + ".npz")
        g = out / "measured" / (tag + ".npz")
        with np.load(f) as x:
            old = x["measured_ros_ns"]
            o = x["stats"][:, -1, list(x["categories"]).index("never_observed")]
        with np.load(g) as x:
            new = x["measured_ros_ns"]
            n = x["stats"][
                :, len(x["links"]), :, list(x["classes"]).index("never_observed")
            ]
        stamps, i, j, check = join_stamps(old, new)
        checks.append(
            dict(
                tag=tag,
                old_frame_file_sha256=digest(f),
                e2_frame_file_sha256=digest(g),
                **check,
            )
        )
        start = read(out / "inputs" / (tag + ".json"))["start"]
        oo = o[i]
        old_s = signs(oo)
        for v, variant in enumerate(VARIANTS):
            nn = n[j, v]
            new_s = signs(nn)
            for criterion, old_pos in old_s.items():
                new_pos = new_s[criterion]
                added = new_pos & ~old_pos
                lost = old_pos & ~new_pos
                if criterion == "center_or_surface":
                    ex = np.flatnonzero(
                        added
                        & (oo[:, 2] > EPS_M)
                        & (nn[:, 0] == 0)
                        & (nn[:, 1] > 0.001)
                        & (stamps > start)
                    )
                    if len(ex):
                        z = ex[0]
                        examples.append(
                            dict(
                                tag=tag,
                                variant=variant,
                                ros_ns=stamps[z],
                                d0_proven_depth_mm=float(oo[z, 1]) * 1000,
                                d0_possible_depth_upper_mm=float(oo[z, 2]) * 1000,
                                e2_proven_depth_mm=float(nn[z, 1]) * 1000,
                                d0_occupied_centers=int(oo[z, 0]),
                                e2_occupied_centers=int(nn[z, 0]),
                            )
                        )
                by.append(
                    dict(
                        tag=tag,
                        variant=variant,
                        criterion=criterion,
                        matched_frames=len(stamps),
                        d0_positive=int(old_pos.sum()),
                        d0_events=events_mask(old_pos, i, j),
                        e2_positive=int(new_pos.sum()),
                        e2_events=events_mask(new_pos, i, j),
                        both_positive=int((old_pos & new_pos).sum()),
                        d0_only=int((old_pos & ~new_pos).sum()),
                        e2_only=int((new_pos & ~old_pos).sum()),
                        neither=int((~old_pos & ~new_pos).sum()),
                        e2_only_at_task_start=int((added & (stamps == start)).sum()),
                        e2_only_without_volume_center=int(
                            (added & (nn[:, 0] == 0)).sum()
                        ),
                        e2_only_with_nonzero_D0_upper=int(
                            (added & (oo[:, 2] > EPS_M)).sum()
                        ),
                        d0_only_with_nonzero_E2_upper=int(
                            (lost & (nn[:, 2] > EPS_M)).sum()
                        ),
                        d0_max_verified_depth_mm=float(oo[:, 1].max()) * 1000,
                        e2_max_verified_depth_mm=float(nn[:, 1].max()) * 1000,
                    )
                )
    total = []
    for v in VARIANTS:
        for crit in (
            "volume_center_only",
            "surface_positive",
            "center_or_surface",
            "archived_zero_center_or_surface",
        ):
            subset = [r for r in by if r["variant"] == v and r["criterion"] == crit]
            if not subset:
                continue
            row = dict(variant=v, criterion=crit, windows=len(subset))
            for k in (
                "matched_frames",
                "d0_positive",
                "d0_events",
                "e2_positive",
                "e2_events",
                "both_positive",
                "d0_only",
                "e2_only",
                "neither",
                "e2_only_at_task_start",
                "e2_only_without_volume_center",
                "e2_only_with_nonzero_D0_upper",
                "d0_only_with_nonzero_E2_upper",
            ):
                row[k] = sum(r[k] for r in subset)
            for k in ("d0_max_verified_depth_mm", "e2_max_verified_depth_mm"):
                row[k] = max(r[k] for r in subset)
            total.append(row)
    write(
        out / "k2_d0_matched.json",
        dict(
            timestamp_match=checks,
            per_window=by,
            summary=total,
            changed_surface_examples=examples,
        ),
    )
    save_csv(out / "k2_d0_matched_by_window.csv", by)
    save_csv(out / "k2_d0_timestamp_match.csv", checks)
    save_csv(out / "k2_d0_matched_summary.csv", total)
    lines = [
        "# 原 52 窗的 D0 与 E2 同帧对照",
        "",
        f"已按 {len(checks)} 个同名窗口逐一比对原始测量纳秒戳。D0 分母 {sum(r['old_recorded'] for r in checks):,} 帧，E2 分母 {sum(r['new_recorded'] for r in checks):,} 帧，其中 {sum(r['exact_matches'] for r in checks):,} 帧 ROS 时间戳完全相同。D0/E2 分别有 {sum(r['unmatched_old'] for r in checks)}/{sum(r['unmatched_new'] for r in checks)} 帧没有配对，所有配对误差为 0 ns。各窗文件、戳序列哈希与未匹配计数可直接复查。[匹配结果](k2_d0_timestamp_match.csv)",
        "",
        "| 同帧判据 | D0 未观察帧（段） | E2 整格先验（段） | E2 连续先验（段） |",
        "|---|---:|---:|---:|",
    ]
    ref = {(r["variant"], r["criterion"]): r for r in total}
    for key, label in [
        ("volume_center_only", "仅有体积中心"),
        ("surface_positive", "真实表面正穿入"),
        ("center_or_surface", "体积中心或正表面，统一阈值"),
        ("archived_zero_center_or_surface", "原 D0 严格大于 0 的并集口径"),
    ]:
        ds = [ref[k, key] for k in VARIANTS]
        d, e = ds
        lines.append(
            f"| {label} | {d['d0_positive']:,}（{d['d0_events']:,}） | {d['e2_positive']:,}（{d['e2_events']:,}） | {e['e2_positive']:,}（{e['e2_events']:,}） |"
        )
    d, e = ref[VARIANTS[0], "center_or_surface"], ref[VARIANTS[1], "center_or_surface"]
    lines += [
        "",
        f"同一批帧上，真实表面最大见证深度为 D0 {d['d0_max_verified_depth_mm']:.3f} mm、E2 整格 {d['e2_max_verified_depth_mm']:.3f} mm、E2 连续 {e['e2_max_verified_depth_mm']:.3f} mm。原报告的 24,061 帧来自 5 mm 体积中心列，946 段则来自旧口径的并集。统一阈值取验证深度大于 10⁻¹² m，另保留原始严格正数结果。",
        "",
        "D0 采用 5 mm 子格。E2 采用 10 mm 子格，并区分整格或连续的起始先验，严格早于当前帧的本体扫掠与真实射线穿越。每个版本只在自己的离散模型上计分。同帧配对控制了实测姿态与时间，仍保留两代判据和几何离散的差异。并集之外的各类及逐帧分类交叉计数可查原表。[逐窗两代判决](k2_d0_matched_by_window.csv) · [合计](k2_d0_matched_summary.csv)",
    ]
    lines += [
        "",
        f"在整格先验的统一并集中，两代同报 {d['both_positive']:,} 帧，仅 E2 报 {d['e2_only']:,} 帧，仅 D0 报 {d['d0_only']:,} 帧，净差 {d['e2_positive'] - d['d0_positive']:+,} 帧。E2 单独发现的帧中，{d['e2_only_at_task_start']} 帧位于各窗的真实起始时刻，{d['e2_only_without_volume_center']:,} 帧只有表面见证。{d['e2_only_with_nonzero_D0_upper']:,} 帧的旧核已给出正几何上界，但没有验证出正见证。",
        "",
        "D0 已用原始初始化掩码把相应粗格排除在 UNKNOWN 之外。E2 将同一整格支持显式分类，另行测量连续初始几何。D0 使用 5 mm 子格并可把同戳的 q0 当作以前的占据。E2 使用 10 mm 子格，射线与表面候选按新子格计算，本体历史必须严格早于测量时刻。本次同帧比较同时包含这些变化。没有固定同一个几何和时序算法、只开关有无先验的单因素实验，净差不能解释为增加起始先验的因果效应。",
    ]
    example = next(
        (
            e
            for e in examples
            if e["tag"] == "c612dempty1" and e["variant"] == VARIANTS[0]
        ),
        next((e for e in examples if e["variant"] == VARIANTS[0]), None),
    )
    if example:
        lines += [
            "",
            f"例如 {example['tag']} 在 {example['ros_ns'] * 1e-9:.3f} ROS 秒时，两代都没有落入的体积中心。D0 的正深度见证为 0，上界为 {example['d0_possible_depth_upper_mm']:.3f} mm。E2 在同帧取得 {example['e2_proven_depth_mm']:.3f} mm 的真实表面见证。",
        ]
    (out / "k2_d0_matched.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    root = a.workspace.resolve()
    out = root / STUDY / "612_round5/e2"
    tags = [f.stem for f in (root / STUDY / "612_round4/d0/frames").glob("*.npz")]
    generate(root, out, tags)
