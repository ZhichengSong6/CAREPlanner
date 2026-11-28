"""K2 counts any measured moving-link NEVER_OBSERVED witness and keeps q0 denominators explicit."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_mount_envelope import replay
from audit_volumetric_unknown import URDF
from compute_fixed_mount_mask import RobotGeometry
from directional_guards import STUDY, read
from e2_evidence_replay import VARIANTS
from e2_window_inputs import write


def positives(vals):
    return (vals[..., 0] > 0) | (vals[..., 1] > 1e-12)


def counts(raw, variant):
    # raw is time, moving links + whole-body union, source, measurement.
    whole = raw[:, -1]
    classes = positives(whole[:, variant])
    never = classes[:, 4]
    via_any = np.any(positives(raw[:, :-1, variant, 4]), axis=1)
    if not np.array_equal(never, via_any):
        raise ValueError("The moving-link any and whole-robot source masks disagree.")
    policy2 = classes[:, [2, 3, 4]].any(axis=1)
    policy3 = classes[:, [3, 4]].any(axis=1)
    if np.any(policy3 & ~policy2):
        raise ValueError("A sweep reduced previously accepted support.")
    if np.any(whole[:, variant, 3, 0]) or np.any(classes[:, 3]):
        raise ValueError(
            "This case014 contract has no coarse cube wholly explained by ground."
        )
    return never, policy2, policy3


def per_window(root, out, tag, geometries):
    from report_e2_policies import cohort, covered_runs, real_scene

    meta = read(out / "inputs" / (tag + ".json"))
    with np.load(out / "measured" / (tag + ".npz")) as source:
        links = list(source["links"])
        n = len(links)
        frames = source["measured_ros_ns"]
        block = source["stats"][:, : n + 1]
    if (
        meta["urdf_sha256"] != geometries.sha
        or np.any(np.diff(frames) <= 0)
        or frames[0] < meta["start"]
    ):
        raise ValueError("Measured frames or URDF are not the retained task input")
    initial = read(out / "initial" / (tag + ".json"))["cells"]
    rows = []
    cuts = [
        ("real_window_including_stamp_zero", frames >= meta["start"]),
        ("real_strictly_after_stamp_zero", frames > meta["start"]),
    ]
    for j, v in enumerate(VARIANTS):
        never, p2, p3 = counts(block, j)
        init = [
            q
            for q in initial
            if q[v]["missing_volume_cm3"] > 0
            or q[v]["verified_missing_depth_mm"] > 1e-9
        ]
        valid_init_depth = max(q[v]["verified_missing_depth_mm"] for q in initial)
        if frames[0] == meta["start"] and bool(init) != bool(never[0]):
            raise ValueError(
                "The actual initial measured frame and independent q0 geometry disagree: "
                + tag
            )
        for basis, sel in cuts:
            indices = np.flatnonzero(sel)
            present = never[sel]
            frame = block[sel, -1, j, 4]
            spans = covered_runs(present, frames[sel], meta["end"])
            imax = int(np.argmax(frame[:, 1]))
            where = int(indices[imax])
            peak = frame[imax]
            witness = None
            if peak[1] > 1e-12:
                cid = int(peak[3])
                owner = geometries.primitives[int(peak[4])]["link"]
                witness = dict(
                    tag=tag,
                    t_ros_ns=int(frames[where]),
                    link=owner,
                    index=list(np.unravel_index(cid, tuple(replay.SHAPE))),
                )
            rows.append(
                dict(
                    tag=tag,
                    cohort=cohort(tag),
                    scene=real_scene(meta),
                    variant=v,
                    frame_basis=basis,
                    real_frames=len(indices),
                    never_frames=int(present.sum()),
                    continuous_never_events=len(spans),
                    maximum_verified_surface_depth_mm=1000 * float(peak[1]),
                    maximum_depth_upper_mm=1000 * float(frame[:, 2].max()),
                    maximum_never_volume_cm3=float(frame[:, 0].max()),
                    peak_witness=witness,
                    measured_at_window_start=int((frames == meta["start"]).sum()),
                    synthetic_q0_in_denominator=0,
                    only_q0_never=bool(init),
                    only_q0_positive_link_cells=len(init),
                    only_q0_positive_unique_cells=len(
                        {tuple(q["index"]) for q in init}
                    ),
                    only_q0_verified_depth_mm=valid_init_depth,
                    scheme2_proven_unsupported_frames=int(p2[sel].sum()),
                    scheme3_proven_unsupported_frames=int(p3[sel].sum()),
                    scheme2_clear_marked_unsupported_by_scheme3=int(
                        (~p2[sel] & p3[sel]).sum()
                    ),
                    scheme2_unsupported_fully_covered_by_sweep_frames=int(
                        (p2[sel] & ~p3[sel]).sum()
                    ),
                    peak_scheme2_unsupported_volume_cm3=float(
                        block[sel, -1, j][:, [2, 3, 4], 0].sum(axis=1).max()
                    ),
                    peak_scheme3_unsupported_volume_cm3=float(
                        block[sel, -1, j][:, [3, 4], 0].sum(axis=1).max()
                    ),
                )
            )
    return rows


def generate(root, out, tags):
    from report_e2_policies import save_csv

    geo = RobotGeometry(root / STUDY / "612_round3/replay_runtime" / URDF)
    rows = [k for tag in tags for k in per_window(root, out, tag, geo)]
    groups = defaultdict(list)
    for r in rows:
        for g in ("all_valid", r["cohort"]):
            groups[g, r["variant"], r["frame_basis"]].append(r)
    main = []
    for (group, var, basis), rs in sorted(groups.items()):

        def total(k):
            return sum(r[k] for r in rs)

        winner = max(rs, key=lambda r: r["maximum_verified_surface_depth_mm"])
        main.append(
            dict(
                cohort=group,
                variant=var,
                frame_basis=basis,
                windows=len(rs),
                real_frames=total("real_frames"),
                never_frames=total("never_frames"),
                continuous_never_events=total("continuous_never_events"),
                maximum_verified_surface_depth_mm=winner[
                    "maximum_verified_surface_depth_mm"
                ],
                maximum_depth_upper_mm=max(r["maximum_depth_upper_mm"] for r in rs),
                maximum_never_volume_cm3=max(r["maximum_never_volume_cm3"] for r in rs),
                peak_witness=winner["peak_witness"],
                real_frames_at_stamp_zero=total("measured_at_window_start"),
                independent_q0_never_windows=total("only_q0_never"),
                independent_q0_max_depth_mm=max(
                    r["only_q0_verified_depth_mm"] for r in rs
                ),
                scheme2_proven_unsupported_frames=total(
                    "scheme2_proven_unsupported_frames"
                ),
                scheme3_proven_unsupported_frames=total(
                    "scheme3_proven_unsupported_frames"
                ),
                scheme2_clear_marked_unsupported_by_scheme3=total(
                    "scheme2_clear_marked_unsupported_by_scheme3"
                ),
                scheme2_unsupported_fully_covered_by_sweep_frames=total(
                    "scheme2_unsupported_fully_covered_by_sweep_frames"
                ),
            )
        )
    write(
        out / "k2.json",
        {
            "windows": rows,
            "summary": main,
            "excluded_launches": read(out / "excluded_launches.json")
            if (out / "excluded_launches.json").exists()
            else {"excluded": []},
        },
    )
    save_csv(out / "k2_by_window.csv", rows)
    save_csv(out / "k2_summary.csv", main)
    lines = [
        "# K2　实测运动连杆进入未观察部分",
        "",
        "分子为至少一条运动连杆在该帧有 never_observed 的正体积中心或经验证的正深度表面点。每个物理时间戳只计一帧。连续次数在每个窗口内独立计数，缺失采样处切断。[全部逐窗结果](k2_by_window.csv)",
        "",
        "| 有效窗 | 初态先验 | 含窗首的实测帧 | 其中 never 帧 | 连续次数 | 最大实测表面深度 mm | 单帧最大未观察体积 cm³ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in main:
        if (
            r["cohort"] not in ("all_valid", "historical52")
            or r["frame_basis"] != "real_window_including_stamp_zero"
        ):
            continue
        label = "全部" if r["cohort"] == "all_valid" else "原52"
        name = "整格" if r["variant"] == VARIANTS[0] else "连续几何"
        lines.append(
            f"| {label}（{r['windows']}） | {name} | {r['real_frames']:,} | {r['never_frames']:,} | {r['continuous_never_events']:,} | {r['maximum_verified_surface_depth_mm']:.3f} | {r['maximum_never_volume_cm3']:.0f} |"
        )
    totals = [
        r
        for r in main
        if r["cohort"] == "all_valid"
        and r["frame_basis"] == "real_window_including_stamp_zero"
    ]
    if totals:
        a, b = totals
        lines += [
            "",
            f"{a['real_frames_at_stamp_zero']}/{a['windows']} 个窗口在起始时刻录到真实关节帧，主表把该帧计一次。初始化历史的额外 q0 不占分母。独立的 q0 审核只用当时的初始先验和 ToF，整格/连续几何分别有 {a['independent_q0_never_windows']}/{b['independent_q0_never_windows']} 个窗口发现未支持部分。每组另给去掉实际窗首帧后重新计算连续次数的结果。[双分母及见证](k2_summary.csv)",
            "",
            f"逐帧检查两种先验下，方案2已支持、方案3却判未支持的帧数均为 0。连续几何版方案2/3的未支持帧数分别为 {b['scheme2_proven_unsupported_frames']:,}/{b['scheme3_proven_unsupported_frames']:,}。在同一帧仍有别处缺证时，加入历史扫掠可以缩小未支持体积而不减少帧数。",
            "",
            "主表在完整 50 mm 方格内查询实测 URDF 连杆本体，以 10 mm 中心估算体积。已认证的 ToF 整格和已知占据单列。剩余子体积按起始先验、真实射线穿过、既往无接触本体扫过、已知地面及无上述证据依次唯一分类。方案1的逐连杆 E1 裕量只用于格心比较，独立列在三方案表中。E1 首版与修订版、E4 的定向窗在组表中分别给出。未进入任务窗的启动保留原始错误与哈希。[三方案表](policy_table.csv) · [启动排除清单](excluded_launches.json)",
        ]
    from report_e2_d0_matched import generate as compare_d0

    d0_files = root / STUDY / "612_round4/d0/frames"
    overlap = [t for t in tags if (d0_files / (t + ".npz")).is_file()]
    if overlap:
        compare_d0(root, out, overlap)
        lines += [
            "",
            "原 D0 与 E2 的实测时间戳逐条精确关联，另列纯体积、纯表面和并集的旧新帧数与连续次数。[D0 同帧对照](k2_d0_matched.md)",
        ]
    (out / "k2.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--tags", nargs="+")
    args = p.parse_args()
    root = args.workspace.resolve()
    out = root / STUDY / "612_round5/e2"
    tags = args.tags or [
        r["tag"] for r in read(out / "source_manifest.json")["windows"]
    ]
    generate(root, out, tags)
