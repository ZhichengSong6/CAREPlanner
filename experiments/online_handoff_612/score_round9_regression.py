"""I3-a paired motion, physical recovery and safety results for each full-contact case014 window."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys

from attribute_paired_hold import cohort
from report_round7_online import flatten,table
from run_round8_regression import STUDY,load,save
from run_round9_regression import approved_table,verify_deployed
from score_execution_recovery import score as score_z5
from score_round8_regression import accepted,group_table,report as report_components,score_window


def difference(before,after,increasing):
    if not before or not after:return dict(verdict="no_denominator")
    value=median(after);old=median(before)
    improved=value>old if increasing else value<old
    outside=value>max(before) if increasing else value<min(before)
    return dict(baseline_median=old,baseline_range=[min(before),max(before)],candidate_median=value,
        candidate_range=[min(after),max(after)],difference=value-old,
        threshold_satisfied=value>=old if increasing else value<=old,
        verdict="effective_improvement" if improved and outside else
            "within_baseline_noise" if min(before)<=value<=max(before) else "worse_than_baseline_range")


def report(root,d,tags=(),approved=None):
    signed=accepted(d)
    if signed:
        model=approved_table(root,approved or d.parent/"i1/gate.json");config=load(d/"deployment.json")
        for r in signed:
            if tags and r["tag"] not in tags:continue
            verify_deployed(root,d,r,config)
            score_window(root,d,r,unified_file=model,evidence_dir=d/"h1_receipts")
            tag=r["tag"];z=d/"z5/windows"/(tag+".json")
            if not z.exists():score_z5(root,d/r["group"],tag,d/"z5")
    cases={r["tag"]:r for r in signed}
    report_components(d,controls=root/STUDY/"612_round7")
    flat=[];z5=[];window_dirs=d/"online/windows"
    for p in sorted(window_dirs.glob("*.json")):
        z=d/"z5/windows"/p.name
        if p.stem not in cases or not z.exists():continue
        active=load(p);state=load(z);r=dict(flatten(active),**active["H6_gates"])
        if state["archive_sha256"]!=active["archive_sha256"]:raise ValueError("Mismatch between physical and task windows")
        r.update(Z5_latency_p50_s=state["latency_distributions"].get("p50",{}).get("upper_s"),
            Z5_latency_p90_s=state["latency_distributions"].get("p90",{}).get("upper_s"),
            Z5_in_1s=state["within_one_s"],Z5_total=state["denominator"],
            Z5_motion_in_1s=state["within_one_s_owned_nonzero"],Z5_name_only=state["within_one_s_only_named"],
            Z5=("no_opportunity" if not state["denominator"] else "pass" if state["within_one_s"]==state["denominator"] else "fail"),
            S2_penetration_bound_mm=(25.-1000*r["S2_minimum_clearance_m"]/(3**.5)
                if r.get("S2_minimum_clearance_m") is not None else None))
        flat.append(r);z5.append({k:v for k,v in state.items() if k not in ("rows","counts","excluded_retired_or_unowned_final")})
    if z5:table(d/"z5/by_window.csv",z5)
    if flat:
        table(d/"windows.csv",flat);table(d/"median_range.csv",group_table(flat))
        cohort(root,d,[dict(cases[r["tag"]],stage=r["stage"]) for r in flat],d)
    gate={}
    text=["# I3-a 在线回归","",f"案例 014，固定种子 2026112620。已武装且全世界接触记录完整的窗口 {len(cases)}/12，已完成逐窗计分 {len(flat)}/12。"]
    if (d/"deployment.json").is_file():
        meta=load(d/"deployment.json")
        text+=["",f"I1 合格后冻结的统一裕量表 SHA256 为 `{meta['approved_unified_sha256']}`。F2 使用原始速度表。每窗记录共享表的实际文件哈希和各审核通道发出的哈希。[部署与校准收据](deployment.json)"]
    if not flat:
        text+=["","第七轮 12 个对照窗口已离线核对，可追溯的实际控制器反馈使用原有 1×10⁻⁶ rad/s 阈值。[历史 Z5 回执](historical/z5/by_window.csv) · [历史保持差归因](historical/paired_hold_delta_s.csv)"]
    else:
        text+=["","|配置|场景|有效窗|任务合格|刹车前已接上 M1|近静止 M2 s|保持 s|L2|Z5|其中仅具名≤1 s|R1 实发|",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for sc in ("clutter","empty"):
            for group in ("baseline","g2"):
                part=sorted([r for r in flat if r["scene"]==sc and r["stage"]==group],key=lambda r:r["repeat"])
                if not part:continue
                vals=lambda k:[r[k] for r in part if r.get(k) is not None]
                m1=vals("M1_on_time_fraction");m1s=f"{100*median(m1):.2f}%" if m1 else "无分母"
                total=lambda k:sum(vals(k));r1=" / ".join(str(v) for v in vals("G3_r1_published"))
                text.append(f"|{group}|{sc}|{len(part)}|{total('M0_60s_qualified')}/{len(part)}|{m1s}|{median(vals('M2_near_static_s')):.2f}|{median(vals('M2_hold_s')):.2f}|{total('G3_L2_failures_within_two_seconds')}/{total('G3_L2_final_failures')}|{total('Z5_in_1s')}/{total('Z5_total')}|{total('Z5_name_only')}|{r1}|")
            b=[r for r in flat if r["scene"]==sc and r["stage"]=="baseline"];g=[r for r in flat if r["scene"]==sc and r["stage"]=="g2"]
            if len(b)==len(g)==3:
                gate[sc]={k:difference([r[k] for r in b if r[k] is not None],[r[k] for r in g if r[k] is not None],inc)
                    for k,inc in (("M1_on_time_fraction",True),("M2_near_static_s",False),("M2_hold_s",False))}
        text+=["","正式值使用本轮相同种子的 F1+F2 作对照，保持时间按重复号配对。Z5 同时报告实际非零指令和仅有具名反馈，时延分布只使用归属已核实的物理指令。M1 的零机会单列。每窗原始 SHA 在指标表中。[完整 M0–M11、L/Z/S](windows.csv) · [逐窗保持归因](hold_by_window.csv) · [配对变化](paired_hold_delta_s.csv) · [每次拒绝与反馈](z5/windows/) · [接触数据](../contacts/)"]
    save(d/"metric_decisions.json",dict(formal_valid=len(signed),scored=len(flat),target=12,matched=gate,
         criterion="directional median outside the paired control range qualifies as an effective improvement"))
    (d/"results.md").write_text("\n".join(text)+"\n")
    return flat


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("tags",nargs="*");a=parser.parse_args();root=a.workspace.resolve()
    sys.path.insert(0,str(root/"experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"))
    report(root,root/STUDY/"612_round9/i3a",a.tags)
