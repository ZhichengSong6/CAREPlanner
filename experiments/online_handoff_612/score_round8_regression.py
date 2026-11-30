"""Score H6 with the frozen seventh-round operational definitions and the full physics journal."""

import argparse
from collections import Counter
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from audit_round7_r1 import pair, release_timing, samples
from collect_replan_receipts import collect
from report_round7_online import compile_window, flatten, table
from retain_round2 import retain
from run_round8_regression import STUDY, TOOLS, load, save
from score_round8_gates import scored as score_h1_gates


def run_step(name, args, env, artifact, stage, tag, workspace):
    if artifact.is_file():return
    with (stage/(tag+"."+name+".log")).open("w") as log:
        subprocess.run([sys.executable,"-B",str(TOOLS/(name+".py")),*map(str,args)],cwd=workspace,env=env,
                       stderr=subprocess.STDOUT,stdout=log,check=True)
    if not artifact.is_file():
        raise ValueError("Scorer completed without "+str(artifact))


def accepted(folder):
    windows=[]
    for p in sorted((folder/"attempts").glob("*.json")):
        rows=[r for r in load(p) if r["valid"]]
        if len(rows)>1:raise ValueError("multiple accepted runs for "+p.stem)
        windows.extend(rows)
    return windows


def group_table(rows):
    result=[]
    for group in ("baseline","g2"):
        for scene in ("clutter","empty"):
            part=[r for r in rows if r["stage"]==group and r["scene"]==scene]
            if not part:continue
            keys=sorted({key for r in part for key,val in r.items() if type(val) in (int,float,bool)
                         and key not in ("repeat",)})
            for key in keys:
                vals=[r[key] for r in part if type(r.get(key)) in (int,float,bool)]
                result.append({"configuration":group,"scene":scene,"windows":len(part),"metric":key,
                    "observed":len(vals),"median":median(vals),"minimum":min(vals),"maximum":max(vals)})
    return result


def write_report(folder,flat,signed):
    def num(v,places=2):
        return "—" if v is None else f"{v:.{places}f}"
    def spread(rows,k,factor=1.):
        v=[r[k]*factor for r in rows if r.get(k) is not None]
        return f"{num(median(v))} [{num(min(v))}, {num(max(v))}]" if v else "无机会"
    if not signed:
        lines=["# H6 同种子在线回归","",
            "正式窗口 0/12。案例 014 使用种子 2026112620。当前没有本轮的接触物理帧、M0–M11 或 L/Z/S 验收结果。",
            "", "已冻结同场景的两种部署以及 60 秒窗口的全世界接触记录方式。[部署 SHA](deployment.json) · [运行入口](runner.json)",
            "", "历史 c614d2empty3 的统一安全监控在起点即拒绝原轨迹。[S1 回放](S1_incident.json)"]
        if (folder/"prelaunch_approval.json").is_file():
            lines.extend(["","两次共享仿真资源请求均在创建进程前被自动审批拒绝。收到用户对共享宿主机的授权并取得可用时段后才能开始采集。[启动前记录](prelaunch_approval.json)"])
        if (folder/"historical_round7/same_seed_clean_windows.csv").is_file():
            lines.extend(["","第七轮相同种子的 12 个原始窗口已按本轮适用口径重新计分，保留身份与缺录量。比较基准为障碍与空场的 M1 中位数 49.49% / 49.62%，M2 中位数 36.48 / 35.68 秒。[历史窗口](historical_round7/same_seed_clean_windows.csv)"])
        (folder/"results.md").write_text("\n".join(lines)+"\n")
        return
    naming={"baseline":"F1+F2","g2":"F1+G2+H1+限速"}
    historic={"clutter":(.4949,36.48),"empty":(.4962,35.68)}
    text=["# H6 同种子在线回归","",f"当前有 {len(signed)} 个完整接触来源的有效窗口，{len(flat)} 个已完成计分。案例 014，种子 2026112620。M2 和 L1 使用墙钟，几何距离使用实测位置与原生证据。每个窗口的起跑由实际控制器确认。","",
          "|配置|场景|有效且已计分|60 秒任务合格|M1 % 中位 [范围]|M2 s 中位 [范围]|M11 终点误差 m 中位 [范围]|",
          "|---|---|---:|---:|---|---|---|"]
    for gr in naming:
        for sc in historic:
            a=[r for r in flat if r["stage"]==gr and r["scene"]==sc]
            if a:text.append(f"|{naming[gr]}|{sc}|{len(a)}|{sum(bool(r['M0_60s_qualified']) for r in a)}/{len(a)}|{spread(a,'M1_on_time_fraction',100)}|{spread(a,'M2_near_static_s')}|{spread(a,'M11_final_position_m')}|")
    text+=["","|场景|新组 M1 ≥ 本轮 F2|新组 M2 ≤ 本轮 F2|新组 M1 ≥ 上轮 F2|新组 M2 ≤ 上轮 F2|","|---|---|---|---|---|"]
    for sc,(old_m1,old_m2) in historic.items():
        before=[r for r in flat if r["stage"]=="baseline" and r["scene"]==sc]
        after=[r for r in flat if r["stage"]=="g2" and r["scene"]==sc]
        def verdict(g,k,base,up):
            vals=[r[k] for r in g if r.get(k) is not None]
            if len(g)!=3 or base is None:return "待整组"
            if not vals:return "无有效交接分母" if k.startswith("M1_") else "缺测"
            return ("通过" if (median(vals)>=base if up else median(vals)<=base) else "未通过")+f"（{len(vals)}/3 可测）"
        m1=[r["M1_on_time_fraction"] for r in before if r["M1_on_time_fraction"] is not None]
        b1=median(m1) if m1 and len(before)==3 else None
        b2=median([r["M2_near_static_s"] for r in before]) if len(before)==3 else None
        text.append(f"|{sc}|{verdict(after,'M1_on_time_fraction',b1,True)}|{verdict(after,'M2_near_static_s',b2,False)}|{verdict(after,'M1_on_time_fraction',old_m1,True)}|{verdict(after,'M2_near_static_s',old_m2,False)}|")
    text+=["","|窗口|接触流实收/应有物理步|运动机体接触帧|保持 / 执行慢 / 滞后（s）|R1 指令|L1 下–上（s）|L2 两秒内/失败|Z1 拒起/签发|Z2 零命令（ROS s）|Z3 确认段数|Z4 一秒内/被拦|S7 有具体原因/拒绝|K1 实测超覆盖/执行帧|",
           "|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(flat,key=lambda row:(row["repeat"],row["scene"],row["stage"])):
        text.append(f"|{r['tag']}|{r['S3_world_contact_physics_ticks']}/{r['S3_world_contact_expected_ticks']}|{r['S3_world_moving_arm_contact_frames']}|{num(r['M2_hold_s'])} / {num(r['M2_executing_slow_s'])} / {num(r['M2_executing_tracking_lag_s'])}|{r['G3_r1_published']}|{num(r['G3_L1_confirmed_s'])}–{num(r['G3_L1_possible_s'])}|{r['G3_L2_failures_within_two_seconds']}/{r['G3_L2_final_failures']}|{r['start_distinct_refused_owners']}/{r['start_signed']}|{num(r['start_signed_moving_zero_ros_s'])}|{r['Z3_confirmed']}|{r['Z4_within_1s']}/{r['Z4_denominator']}|{r['S7_known']}/{r['S7_all']}|{r['K1_over_cap']}/{r['K1_measured_executing']}|")
    text+=["","未经签发或没有终审失败时，相关分母保留为 0/0。Z4 只认可数值输入改变后真实启动的 CDF、明确的安全等待或终止。S7 同时覆盖候选和执行审核的拒绝。K1 把超过实测校准上限但未到 1.05 倍制动线的帧计入超限。独立物理留出集的 K1 由 H2 单独报告。","",
           "S1 复算历史 c614d2empty3 在轨迹起点即拒绝。S2–S6、Z1/Z2、三类 M2、缺录量和所有 M0–M11 指标均有逐窗数值。[S1 历史事件](S1_incident.json) · [全部指标与护栏](windows.csv) · [各场景中位数及范围](median_range.csv) · [数值输入、拒绝与源身份](../h1/live/) · [Z3、Z4、S7、K1 逐事件](gates/)"]
    if (folder/"M2_paired_change_s.csv").exists():text+=["","每个重复号按同场景基线计算新组的近静止时间差，正值表示增加。[三类 M2 的配对变化](M2_paired_change_s.csv) · [第七轮障碍场对应变化](round7_clutter_component_changes.csv)"]
    if (folder/"low_r1_windows.csv").exists():text+=["","低于 13 条的空场保留生成事件、真实来源前沿和配对基线的真实观测时刻。[低计数窗口](low_r1_windows.csv) · [历史实际指令机会](low_r1_historic_opportunities.csv)"]
    (folder/"results.md").write_text("\n".join(text)+"\n")


def compare_motion(before, after):
    keys=("M2_near_static_s","M2_hold_s","M2_executing_slow_s","M2_executing_tracking_lag_s",
          "M2_missing_evidence_s")
    result={k:after[k]-before[k] for k in keys}
    result["partition_residual_s"]=result[keys[0]]-sum(result[k] for k in keys[1:])
    result.update(baseline_tag=before["tag"],h1_cap_tag=after["tag"],scene=before["scene"],repeat=before["repeat"],
                  baseline_M1_eligible=before["M1_eligible"],h1_cap_M1_eligible=after["M1_eligible"],
                  baseline_r1=before["G3_r1_published"],h1_cap_r1=after["G3_r1_published"])
    if abs(result["partition_residual_s"])>1e-4:
        raise ValueError("M2 change does not partition using the same physical denominator")
    return result


def score_window(workspace,folder,row,*,unified_file=None,evidence_dir=None):
    tag=row["tag"];phase=row["group"];stage=folder/phase;trial=workspace/".runtime_tmp"/tag
    dest=folder/"online";stage.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True)
    out=dest/"windows"/(tag+".json")
    if out.is_file() and "H6_gates" in load(out):
        result=load(out)
        if result["archive_sha256"]!=row["archive_sha256"]:raise ValueError("window archive changed")
        return result
    collection=collect(trial,tag,evidence_dir or folder.parent/"h1/live")
    for name in ("repeated_body","a2","window_scores","c0","round4_guards"):
        (stage/name).mkdir(exist_ok=True)
    study=workspace/STUDY;g1=unified_file or study/"612_round7/g1/brake_start_envelope.json";f2=study/"612_round6/f2/tracking_speed_envelope.json"
    config=load(folder/"deployment.json")
    contact=folder.parent/"contacts"/tag/"window.json";full=load(contact)
    if full["whole_window_source_verified"] is not True or full["missing_ticks"] or row["physics_ticks"]!=full["expected_ticks"]:
        raise ValueError("Incomplete real-world contact evidence "+tag)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",CARE_ROLLING_STUDY=str(trial),
             CARE_REPLAY_SOURCE="baseline",CARE_RUN_SCRATCH=str(trial/"scratch"),
             CARE_FIXED_MOUNT_AUDIT="true",CARE_TASK_REGION_OBSERVATION_AUDIT="true")
    common=["--workspace",workspace,"--output",stage]
    tasks=[
        ("score_hard_floor",[*common,*(["--envelope",g1] if phase=="g2" else []),tag],stage/(tag+"_summary.json")),
        ("score_start_motion",[*common,tag],stage/(tag+"_start_motion.json")),
        ("replay_floor_stops",[*common,tag],stage/(tag+"_floor_stops.json")),
        ("audit_body",["--tag",tag,"--output-dir",stage/"repeated_body","--mount-output-dir",stage],stage/"a2"/(tag+".json"))]
    for name,args,artifact in tasks:
        run_step(name,args,env,artifact,stage,tag,workspace)
    retain(workspace,study/"612_round2",stage,tag)
    tasks=[
        ("score_window",["--workspace",workspace,"--output",stage/"window_scores",tag],stage/"window_scores"/(tag+".json")),
        ("slow_motion_attribution",[*common,tag],stage/(tag+"_categories.json")),
        ("score_round4_window",["--workspace",workspace,"--stage",stage,tag],stage/"round4_guards"/(tag+".json"))]
    for name,args,artifact in tasks:
        run_step(name,args,env,artifact,stage,tag,workspace)
    g3=folder/"g3";g3.mkdir(exist_ok=True)
    r1=samples(stage,tag)
    timing=release_timing(workspace,stage,r1,g3)
    projection=dict(tag=tag,configuration=phase,scene=row["scene"],repeat=row["repeat"],r1_calculated=r1["computations"],
        r1_published=r1["scheduled"],archive_sha256=r1["archive_sha256"],observation_sha256=r1["observation_sha256"])
    if projection["archive_sha256"]!=row["archive_sha256"]:raise ValueError("wrong R1 archive")
    save(g3/"r1"/(tag+".json"),dict(**projection,issued=r1["actions"],generation=r1["generations"],
                                    native_frontiers=r1["source_frontiers"],liveness=timing))
    projections=[{k:load(p)[k] for k in projection} for p in sorted((g3/"r1").glob("*.json"))]
    table(g3/"r1_by_window.csv",projections)
    receipt=load(trial/"baseline/runs"/(tag+".json"))
    chosen=dict(tag=tag,stage=phase,scene=row["scene"],repeat=row["repeat"],archive_sha256=row["archive_sha256"])
    result,missing=compile_window(workspace,folder,dest,(chosen,trial,receipt),g1,load(f2),contact)
    if result is None:raise ValueError("missing H6 metrics "+str(missing))
    if not result["G3"]["available"] or result["S3"]["world_contact_physics_ticks"]!=row["physics_ticks"]:
        raise ValueError("H6 liveness or contact join missing")
    result.update(configuration=("F1+F2" if phase=="baseline" else "F1+G2+H1+speed_cap"),
                  native_build_sha256=config["groups"][phase]["identifiers"])
    extra=score_h1_gates(workspace,folder,phase,tag,collection,stage/(tag+"_physical.npz"),g1)
    result["H6_gates"]={
        "Z3_confirmed":extra["Z3"]["confirmed_episodes"],"Z3_possible_intervals":extra["Z3"]["possible_intervals"],"Z3":extra["Z3"]["verdict"],
        "Z4_within_1s":extra["Z4"]["verified"],"Z4_denominator":extra["Z4"]["denominator"],
        "Z4_fraction":extra["Z4"]["fraction"],"Z4":extra["Z4"]["verdict"],
        "S7_known":extra["S7"]["global_coverage"]["known"],"S7_all":extra["S7"]["global_coverage"]["total"],
        "S7_fraction":extra["S7"]["global_coverage"]["fraction"],"S7":extra["S7"]["global_coverage"]["verdict"],
        "K1_online":extra["K1_online"]["verdict"],"K1_measured_executing":extra["K1_online"]["executing_samples"],
        "K1_over_cap":extra["K1_online"]["over_coverage"],"K1_over_cap_through_105":extra["K1_online"]["over_coverage_through_105"],
        "K1_above_105":extra["K1_online"]["above_105"],"K1_max_ratio":extra["K1_online"]["max_ratio"]}
    save(out,result)
    return result


def report(folder,controls=None):
    accepted_rows=accepted(folder)
    cases={q["tag"]:q for q in accepted_rows}
    data=[load(p) for p in sorted((folder/"online/windows").glob("*.json")) if p.stem in cases]
    flat=[dict(flatten(r),**r["H6_gates"]) for r in data if "H6_gates" in r]
    if flat:
        table(folder/"windows.csv",flat)
        table(folder/"median_range.csv",group_table(flat))
    by_tag={r["tag"]:r for r in flat}
    bins={}
    for r in data:
        case=cases[r["tag"]]
        bins.setdefault((r["scene"],r["repeat"]),{})[r["stage"]]=case
    differences=[];motion=[]
    for pair_key,two in sorted(bins.items()):
        if not {"baseline","g2"}<=set(two):continue
        before,after=(samples(folder/phase,two[phase]["tag"]) for phase in ("baseline","g2"))
        motion.append(compare_motion(by_tag[before["tag"]],by_tag[after["tag"]]))
        for entry in pair(before,after):
            differences.append(dict(scene=pair_key[0],repeat=pair_key[1],old=before["tag"],new=after["tag"],**entry))
    if differences:table(folder/"r1_opportunity_pairs.csv",differences)
    if motion:table(folder/"M2_paired_change_s.csv",motion)
    controls=controls or folder.parent.parent/"612_round7"
    old=load(controls/"online/clean_host/online_results.json")["windows"]
    lookup={(r["stage"],r["scene"],r["repeat"]):r for r in old}
    historical=[];short=[]
    for r in flat:
        if r["scene"]!="empty" or r["G3_r1_published"]>=13:continue
        cur=samples(folder/r["stage"],r["tag"])
        historical_case=lookup[(r["stage"],r["scene"],r["repeat"])]
        old_case=samples(controls/r["stage"],historical_case["tag"])
        for event in pair(old_case,cur):
            historical.append(dict(configuration=r["stage"],**event))
        short.append(dict(configuration=r["stage"],tag=r["tag"],actual_published=cur["scheduled"],
            below_13=13-cur["scheduled"],calculated=cur["computations"],
            generation_outcomes=dict(Counter(j["outcome"] for j in cur["generations"])),
            observed_source_frontiers=len(cur["source_frontiers"]),historic_same_stage_tag=old_case["tag"],
            historic_published=old_case["scheduled"],historic_available_for_pairing=len(old_case["actions"]),
            recorded_goal="13 is the target. An absent historical ordinal has no matching event on which to infer a cause."))
    if short:table(folder/"low_r1_windows.csv",short)
    if historical:table(folder/"low_r1_historic_opportunities.csv",historical)
    guard=[]
    for t in flat:
        if t["stage"]!="g2":continue
        guard.append(dict(tag=t["tag"],L1=t["G3_L1"],L2=t["G3_L2"],
            Z1=t["Z1"],Z2_report_ros_s=t["start_signed_moving_zero_ros_s"],Z3=t["Z3"],Z4=t["Z4"],
            S2=t["S2_status"],S3=t["S3_all_moving_arm_status"],
            full_contact=bool(t["S3_world_contact_expected_ticks"] and t["S3_world_contact_expected_ticks"]==t["S3_world_contact_physics_ticks"]),
            S4_reported_reserve_frames=t["S4_measured_frames"],S5=t["S5_status"],
            S5_ceiling_1_satisfied=t["S5_maximum_false_stops"]<=1,S6=t["S6_status"],S7=t["S7"],
            K1_online=t["K1_online"],R1_actual=t["G3_r1_published"],
            R1_empty_criterion=("not_applicable" if t["scene"]!="empty" else
                "reached_13" if t["G3_r1_published"]>=13 else "window_attribution_recorded")))
    if guard:table(folder/"release_gates.csv",guard)
    save(folder/"status.json",dict(valid=len(accepted_rows),scored=len(data),target=12,
        pending=[tag for tag in cases if not any(r["tag"]==tag for r in data)],
        complete=len(accepted_rows)==len(data)==12))
    write_report(folder,flat,accepted_rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("tags",nargs="*")
    a=p.parse_args();root=a.workspace.resolve();folder=root/STUDY/"612_round8/h6"
    for row in accepted(folder):
        if not a.tags or row["tag"] in a.tags:
            score_window(root,folder,row)
    report(folder)
