"""Report optical and solid-center implications across every numerically matched E1 reconstruction."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from evaluate_viewpoint_search import save, sha

def load(path): return json.loads(path.read_bytes())

def limits(values): return [min(values),max(values)]

def write_report(folder,summary,rows):
    totals=summary["totals"]
    name=summary["method"]
    precision="GPU" if name=="cuda" else "CPU"
    lines=[
        "# 第五轮六次原始视角搜索的静止裕量重筛","",
        f"{precision} 重建得到 {totals['visible_pose_rows_min']:,} 个至少有一个传感头看全目标格的姿态行。"
        f"逐行独立复核发现，其中 {totals['exact_proven_unknown_penetration_min']:,} 个姿态都有一个可证为 UNKNOWN 的格心严格落入运动连杆的碰撞实体。"
        "将 UNKNOWN 裕量降至零并保留占据约束后，六次搜索中仍没有同时通过整格视场和机体净空的姿态。","",
        "| 场景与请求末戳 | 原始姿态数 | 整格 FOV 的头与姿态对 | 原代理净空通过的姿态 | 至少一个头通过的姿态 | 静止 F2 最接近值，mm／连杆／格索引 | 零 UNKNOWN 最接近值，mm／连杆／格索引 |",
        "|---|---:|---:|---:|---:|---|---|"]
    for row in rows:
        def best(prefix):
            return (f"{row[prefix+'_closest_reserve_mm']:.3f} / {row[prefix+'_closest_link']} / "
                    f"{row[prefix+'_closest_center']}")
        lines.append(f"| {row['tag']} / {row['token'].rsplit('_',1)[-1]} | {row['original_pose_rows']:,} | "
                     f"{row['original_whole_fov_pairs']:,} | {row['original_proxy_clear_poses']:,} | "
                     f"{row['visible_pose_rows_min']:,} | {best('f2')} | {best('zero')} |")
    f2=summary["closest_f2_witness"];zero=summary["closest_zero_witness"];physical=summary["least_proven_penetration"]
    lines+=["",
        f"原始回复合计 {totals['original_pose_rows']:,} 个姿态行、{totals['original_whole_fov_pairs']:,} 对整格视场、"
        f"{totals['original_proxy_clear_poses']:,} 个代理净空通过姿态，整格视场与原代理净空交集 {totals['original_joint_passed']}。"
        "每个姿态可能有多个头通过。表内两种新口径在每个请求中的交集也都是零。",
        "",
        f"表中每个可见姿态先取采样禁区格心净距的最小余量，再在这些姿态中找最大值。全组合静止 F2 最接近 "
        f"{1000*f2['reserve_m']:.3f} mm，位于 {f2['link']} 格 {f2['center_index']}。"
        f"该中心在实体内 {abs(1000*f2['signed_surface_distance_m']):.3f} mm，逐连杆静止门槛为 "
        f"{1000*f2['required_m']:.3f} mm。零 UNKNOWN 下最接近 {1000*zero['reserve_m']:.3f} mm，"
        f"位于 {zero['link']} 格 {zero['center_index']}。表内每个最接近姿态的七轴关节角、传感头和格心坐标都写入逐请求回执。",
        "",
        f"独立几何复核为每个可见姿态挑一个有源证据的内部格心，用双精度 FK 和真实 URDF 盒、球、圆柱的有符号距离重算。"
        f"这些逐姿态见证中最浅的穿入为 {abs(1000*physical['signed_distance_m']):.3f} mm，"
        f"格 {physical['center_index']}、{physical['link']}、形状 {physical['collision_shape']}、姿态行 {physical['pose_id']}。"
        "这个数只描述选定的单一内部格心。表中的最近余量同时考虑该姿态的多个连杆和格心。",
        "",
        f"输入重建从实测关节帧、真实 ToF 包、原地图计数和各中心的原生查询得到 {totals['source_combinations_tested']} 组输入。"
        f"{precision} 有 {totals['matching_original_counters']} 组同时符合原回复的 7 个整数和 2 个极值（绝对容差 2 µm），"
        f"其中 {totals['exactly_equal_all_dumped_statistics']} 组连两个已保存极值也逐值相同。"
        "每组均先用冻结的 E1 搜索代码决定 Sobol 扰动、批次及下一批 elite，再在已确定的姿态上重筛。"
        "当时工作进程在原生 0.75 mm 参数注册前已经取值并完成初始化，实际原始 UNKNOWN 下限为 25 mm。"
        "F2 使用真实配置的 0.75 mm 与静止分箱逐连杆标定值的较大者。占据约束在两种新口径中保留。",
        "",
        "原 IPC 没有留存输入 q、地图的原始字节或全姿态数组。已公布的原统计、真实源观测和多项独立几何距离都可复核。"
        "这些结论覆盖所重建的 E1 样本，对样本之外的机器人姿态没有可行性判定。"
        f" [逐请求 CSV]({name}_per_request.csv) · [每个最接近姿态及源文件 SHA]({name}_summary.json) · "
        f"[逐姿态关节、各头视场与实体内格心]({name}/)",""]
    (folder/("original_viewpoints.md" if name=="cuda" else "cpu_original_viewpoints.md")).write_text(
        "\n".join(lines),encoding="utf-8")

def verify_witness_rows(folder,backend,meta,run):
    proof_file=folder/"center_proofs"/(meta["token"]+".npz")
    if sha(proof_file)!=meta["center_proofs_sha256"]:
        raise ValueError("Source UNKNOWN evidence changed")
    with np.load(proof_file) as data:
        certain_unknown=data["unknown_proven"]
    for i,row in enumerate(run["rescored"]):
        path=folder/backend/(meta["token"]+f"_{i}.npz")
        if sha(path)!=row["arrays_sha256"]:
            raise ValueError("The recorded E1 pose population or per-pose witness changed")
        with np.load(path) as data:
            witnesses=data["independently_verified_unknown_center_witness"]
            visible=np.flatnonzero(data["whole_cell_fov_margin_m"].max(axis=1)>=2e-6)
        ids=witnesses["pose_id"]
        if (len(ids)!=row["full_precision_center_audit"]["proven_unknown_inside_exact_solid"] or
                len(ids)!=len(np.unique(ids)) or not np.isin(ids,visible).all() or
                not certain_unknown[tuple(witnesses["center_index"].T)].all() or
                not (witnesses["signed_surface_distance_m"] < -1e-6).all()):
            raise ValueError("A physical witness lacks a matching visible row, source center, or definite interior")

def summarize(out,backend):
    rows=[];receipts=[]
    for path in sorted((out/"inputs").glob("*.json")):
        meta=load(path);sample=load(out/"cpu"/path.name);r=load(out/backend/path.name)
        if r["input_receipt_sha256"]!=sha(path):
            raise ValueError("Source/input metadata has since changed")
        verify_witness_rows(out,backend,meta,r)
        data=r["rescored"]
        if not data or not all(it["solver_numbers_match"] for it in data):
            raise ValueError("An uncorroborated replay cannot count as a matched original search")
        accepted={(it["grid"],it["q_index"]) for it in data}
        comparisons=[h["comparison"] for h in r["hypotheses"]
                     if (h["grid"],h["q_index"]) in accepted]
        if len(comparisons)!=len(data):
            raise ValueError("Every retained input needs its own original-statistics comparison")
        n=meta["original"]["poses"];vid=limits([e["full_precision_center_audit"]["visible"] for e in data])
        confirmed=limits([e["full_precision_center_audit"]["proven_unknown_inside_exact_solid"] for e in data])
        modes={}
        for name in ["f2_static","zero_unknown"]:
            mode=[e["counts"][name] for e in data];good=limits([x["whole_fov_pairs_passing_proxy"] for x in mode])
            closest=max((v["closest"] for v in mode if v["closest"]),key=lambda k:k["reserve_m"])
            exact=limits([x["exact_clearance_pairs"] for x in mode]);optics=limits([x["finite_source_backed_pairs"] for x in mode])
            modes[name]=dict(visible_and_proxy_signed_clear_pairs=good,visible_and_full_clear_pairs=exact,visible_full_clear_and_real_optical_backing_pairs=optics,
                number_proxy_clear_rows=limits([x["proxy_clear_poses"] for x in mode]),closest_primary_safety_witness=closest,
                best_minimum_proxy_reserve_m=limits([x["closest"]["reserve_m"] for x in mode]))
        least_penetration=max((e["full_precision_center_audit"]["closest_escape"] for e in data),key=lambda r:r["signed_distance_m"])
        rows.append(dict(tag=r["tag"],token=r["token"],map_ros_ns=meta["map_stamp_ns"],original_pose_rows=n,
                 original_whole_fov_pairs=meta["original"]["whole_fov_pairs"],original_proxy_clear_poses=meta["original"]["proxy_clear_poses"],
                 original_joint_passed=meta["original"]["proxy_clear_pairs"],source_combinations_tested=len(sample["hypotheses"]),
                 matching_original_counters=len(data),reconstructed_different_q_arrays=len({x["float32_q_sha256"] for x in data}),
                 exactly_equal_all_dumped_statistics=sum(c["exactly_equal_dumped_statistics"] for c in comparisons),
                 max_matched_extremum_difference_m=max(max(c["extremum_difference_m"].values()) for c in comparisons),
                 visible_pose_rows_min=vid[0],visible_pose_rows_max=vid[1],exact_proven_unknown_penetration_min=confirmed[0],
                 exact_proven_unknown_penetration_max=confirmed[1],
                 f2_proxy_intersection_max=modes["f2_static"]["visible_and_proxy_signed_clear_pairs"][1],
                 zero_unknown_intersection_max=modes["zero_unknown"]["visible_and_proxy_signed_clear_pairs"][1],
                 f2_closest_reserve_mm=1000*modes["f2_static"]["closest_primary_safety_witness"]["reserve_m"],
                 f2_closest_link=modes["f2_static"]["closest_primary_safety_witness"]["link"],
                 f2_closest_center=json.dumps(modes["f2_static"]["closest_primary_safety_witness"]["center_index"]),
                 zero_closest_reserve_mm=1000*modes["zero_unknown"]["closest_primary_safety_witness"]["reserve_m"],
                 zero_closest_link=modes["zero_unknown"]["closest_primary_safety_witness"]["link"],
                 zero_closest_center=json.dumps(modes["zero_unknown"]["closest_primary_safety_witness"]["center_index"]),
                 least_confirmed_unknown_penetration_mm=-1000*least_penetration["signed_distance_m"],
                 native_witness_link=least_penetration["link"],native_witness_center=json.dumps(least_penetration["center_index"])))
        receipts.append(dict(token=r["token"],tag=r["tag"],map_ros_ns=meta["map_stamp_ns"],archive_sha256=meta["source_archive_sha256"],
             pose_id_scheme="zero based, per request, Sobol batch index plus row",q_and_grid_never_saved_in_original_IPC=True,
             start_order=meta["worker_start_order"],old_as_run_unknown_floor_m=meta["e1_worker_unknown_floor_m"],
             native_unknown_floor_m=meta["f2_configured_unknown_floor_m"],input_sha256=sha(path),
             rerun_receipt_sha256=sha(out/backend/path.name),original_reply=meta["original"],center_evidence=meta["grid_source_bounds"],
             worst_certified_unknown_center_in_least_penetrating_visible_pose=least_penetration,modes=modes))
    if len(rows)!=6 or [sum(row[k] for row in rows) for k in ("original_pose_rows","original_whole_fov_pairs","original_proxy_clear_poses","original_joint_passed")]!=[36864,14600,1898,0]:
        raise ValueError("Lost or duplicated an original directed E4 request")
    with (out/(backend+"_per_request.csv")).open("w") as stream:
        wr=csv.DictWriter(stream,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    totals={k:sum(r[k] for r in rows) for k in ["original_pose_rows","original_whole_fov_pairs","original_proxy_clear_poses",
            "original_joint_passed","source_combinations_tested","matching_original_counters","exactly_equal_all_dumped_statistics",
            "visible_pose_rows_min","visible_pose_rows_max",
            "exact_proven_unknown_penetration_min","exact_proven_unknown_penetration_max","f2_proxy_intersection_max","zero_unknown_intersection_max"]}
    summary=dict(method=backend,totals=totals,per_request=receipts,
        closest_f2_witness=max([r["modes"]["f2_static"]["closest_primary_safety_witness"] for r in receipts],key=lambda x:x["reserve_m"]),
        closest_zero_witness=max([r["modes"]["zero_unknown"]["closest_primary_safety_witness"] for r in receipts],key=lambda x:x["reserve_m"]),
        least_proven_penetration=max([r["worst_certified_unknown_center_in_least_penetrating_visible_pose"] for r in receipts],key=lambda x:x["signed_distance_m"]),
        scope="Original GPU integer counts and extrema corroborate E1-conditioned reconstructions. The original IPC carried measured q and grid bytes that were not retained. Multiple admissible reconstructions are kept, with source/archive hashes and exact retained statistics. Data exclude no untested posture outside the original samples. UNKNOWN-center penetration is evaluated with independent float64 URDF FK and analytic solid SDF at centers known to be forbidden from original source bounds. FOV uses original whole-closed-cell threshold. The zero-UNKNOWN comparison retains each link's occupied floor.")
    save(out/(backend+"_summary.json"),summary)
    write_report(out,summary,rows)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--backend",choices=("cpu_verified","cuda"),required=True)
    a=p.parse_args();print(summarize(a.folder,a.backend)["totals"])
