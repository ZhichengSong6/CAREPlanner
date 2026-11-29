"""Publish K1/K2/K3 with actual physical cohorts, preemptions and deployment limits."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

from brake_start_trials import STUDY,read
from brake_start_envelope import PHYSICS
from calibrate_tracking_envelope import save_json,sha
W=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(W/"src/egocentric_arm_planner/scripts"))
from phase_envelope import PHASES
from unified_margin import EDGES, LINKS


def write_csv(path,rows,columns=None):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns or rows[0]);writer.writeheader();writer.writerows(rows)


def report(root,out):
    freeze=read(out/"freeze.json");g=read(out/"capabilities.json");v=read(out/"independent_validation.json")
    k2=read(out/"native_phase_parity.json");split=read(out/"physical_training_split.json")
    combined=read(out/"independent_combined_radius.json")
    native=read(out/'native/tracker_terminal_hold.json')
    if combined['frozen_phase_model_sha256']!=freeze['model_sha256']:raise ValueError('Combined-radius table identity mismatch')
    actual=read(out/"independent_held_endpoints.json");train=read(out/"held_endpoint_observations.json")
    if any(x["model_sha256"]!=freeze["model_sha256"] for x in (v,k2)):
        raise ValueError("Different frozen tables in outcome aggregation")
    contracts=[];raw=[]
    for phase in PHASES:
        case_details=[]
        for r in v["cases"]:
            many=[i for i in r["violations"] if i["cell"].split("/")[1]==phase]
            for i in many:
                if i["issue"]=="empirical_bound_exceeded":
                    raw.append(dict(cohort=r["cohort"],index=r["index"],kind=r["kind"],phase=phase,
                             link=i["cell"].split("/")[0],bin=i["cell"].split("/")[2],metric=i["cell"].split("/")[3],
                             native_stamp_ns=i["stamp_ns"],role=i["role"],v_mps=i["v_mps"],observed=i["value"],
                             bound=i["bound"],excess=i["value"]-i["bound"]))
            case_details.append(many)
        metric={}
        for key in ("e","s","tau"):
            temp=[i for c in case_details for i in c if i["cell"].endswith("/"+key)
                       and i["issue"]=="empirical_bound_exceeded"]
            metric[key+"_exceed_trials"]=sum(any(i["cell"].endswith("/"+key) and
                         i["issue"]=="empirical_bound_exceeded" for i in c) for c in case_details)
            metric[key+"_worst_excess"]=max([i["value"]-i["bound"] for i in temp] or [0.])
        contracts.append(dict(phase=phase,**metric,unsupported_trials=sum(any(i["issue"]=="unsupported_role_bin"
              for i in c) for c in case_details),missing_calibration_rows=sum(x["phase"]==phase for x in
              v["unsupported_calibration_cells"]),untested_calibrated_rows=sum(x["phase"]==phase for x in
              v["untested_phase_rows"])))
    write_csv(out/"independent_phase_results.csv",contracts)
    write_csv(out/"independent_physical_exceedances.csv",raw,
              ("cohort","index","kind","phase","link","bin","metric","native_stamp_ns","role",
               "v_mps","observed","bound","excess"))
    rows=[]
    model=read(out/"phase_envelope.json")
    for l in LINKS:
        cap=model["links"][l]["max_calibrated_speed_mps"]
        rows.append(dict(link=l,hard_cap_mps=cap,physical_fault_above_mps=1.05*cap,
                         max_measured_independent_mps=max(t["max_physical_mps"][l] for t in v["cases"]),
                         max_r_any_empirically_supported_phase_m=g["links"][l]["max_supported_r_m"],
                         training_e_hold_m=train["link_max_e_m"][l],
                         independent_e_hold_m=actual["link_max_e_m"][l],
                         r_hold_m=g["links"][l]["hold"]["r_m"] if g["links"][l]["hold"] else None))
    write_csv(out/"links_caps_holds.csv",rows)
    coverage=[];measured_strata={};physics={}
    for cohort in ('independent','independent_long'):
        enrolled={row['index']:row for row in read(out/cohort/'design.json')['rows']}
        for result in v['cases']:
            if result['cohort']!=cohort:continue
            trial=enrolled[result['index']];link=trial['target_link'];b=trial['target_link_bin']
            lo,hi=EDGES[b-1],min(EDGES[b],model['links'][link]['max_calibrated_speed_mps'])
            saved=read(out/cohort/'trials'/('%04d.json'%result['index']))
            session=out/cohort/'sessions'/saved['session']/'physics.bin'
            if session not in physics:
                physics[session]=np.memmap(session,dtype=PHYSICS,mode='r',shape=(session.stat().st_size//PHYSICS.itemsize,))
            stream=physics[session];t=stream['ns'];segment=stream[np.searchsorted(t,saved['begin_ros_ns']):
                       np.searchsorted(t,result['stop_receipt']['settled_ns'],'right')]
            if (not len(segment) or segment['ns'][0]!=saved['begin_ros_ns'] or
                    segment['ns'][-1]!=result['stop_receipt']['settled_ns'] or np.any(np.diff(segment['ns'])!=1_000_000)):
                raise ValueError('Incomplete in-window ODE frames in '+str(session))
            lever=np.array(model['links'][link]['lever_m'])
            first=np.abs(segment['v'])@lever;last=np.abs(segment['post_v'])@lever
            observed=bool(np.any(((first>lo)&(first<=hi))|((last>lo)&(last<=hi))))
            peak=max(np.max(first),np.max(last))
            group=measured_strata.setdefault((cohort,link,b),dict(trials_with_observed_in_bin_frame=0,
                        peak_below_or_at_lower=0,peak_within_bin=0,peak_above_bin=0))
            group['trials_with_observed_in_bin_frame']+=int(observed)
            group['peak_below_or_at_lower' if peak<=lo else 'peak_above_bin' if peak>hi else 'peak_within_bin']+=1
    cohort_coverage={}
    # Keep exact sampled-bin coverage separate from a peak that happened to
    # exceed the target bin. One event may traverse several strata in a ramp.
    for cohort, assigned in v['enrolled_bin_coverage'].items():
        cohort_coverage[cohort]=dict(registered_strata=len(assigned),registered_trials=0,
                                     trials_with_real_in_bin_frame=0,strata_with_no_real_in_bin_frame=0)
        for key, item in assigned.items():
            link, idx=key.split("/");i=int(idx)
            counts=measured_strata[cohort,link,i]
            cohort_coverage[cohort]['registered_trials']+=item['registered']
            cohort_coverage[cohort]['trials_with_real_in_bin_frame']+=counts['trials_with_observed_in_bin_frame']
            cohort_coverage[cohort]['strata_with_no_real_in_bin_frame']+=int(not counts['trials_with_observed_in_bin_frame'])
            coverage.append(dict(cohort=cohort,link=link,bin=i,lower_exclusive_mps=EDGES[i-1],
                  upper_inclusive_mps=min(EDGES[i],item["target_cap_mps"]),
                  registered=item["registered"],trials_reaching_lower_boundary=item["physical_target_bin_reached"],
                  largest_measured_physical_mps=item["max_observed_mps"],**counts))
    write_csv(out/"independent_speed_coverage.csv",coverage)
    lists=[dict(stage=stage,cohort=row["cohort"],index=row["index"],kind=row["kind"],
               execution_stamp_ns=row["execution_stamp_ns"],actual_brake_ns=row["trigger_ns"],
               stop_source=row["first_brake_source"],scheduled_intervention_ns=row["scheduled_injection_ns"],
               actual_settled_ns=row["settled_ns"],last_signed_ns=row["last_executing"][0] if row["last_executing"] else None,
               last_signed_source=row["last_executing"][4] if row["last_executing"] else None) for
           stage,d in (("training",read(out/"training_score.json")),("independent",v)) for row in d["preempted_before_injection"]]
    write_csv(out/"native_early_stops.csv",lists,("stage","cohort","index","kind","execution_stamp_ns",
              "actual_brake_ns","stop_source","scheduled_intervention_ns","actual_settled_ns",
              "last_signed_ns","last_signed_source"))
    result=dict(physical_training_trials=split["training_total"],new_training_trials=sum(
                 len(c["records"]) for c in split["training"] if c["cohort"].startswith("training")),
               independent_actual_trials=v["trials"],training_source_partition_sha256=sha(out/"physical_training_split.json"),
               frozen_phase_model_sha256=freeze["model_sha256"],K1=v["K1"],K2=k2["K2"],K3=v["K3"],
               actual_over_cap_trials=v["actual_over_cap_trials"],actual_over_cap_frames=v["actual_over_cap_frames"],
               actual_over_1p05_cap_trials=v["over_1p05_cap_trials"],
               original_g1_outside_trials=v["original_g1_contract"]["trials_outside_domain"],
               original_g1_bounds_exceeding_trials=v["original_g1_contract"]["trials_with_old_bound_exceedance"],
               max_planned_caps_exceeding_trials=v["signed_paths_over_cap"],
               preregistered_speed_strata_unreached=v["unreached_registered_strata"],
               speed_bin_coverage=cohort_coverage,combined_radius=combined['cohorts'],
               native_command_path=v["command_path_from_retained_actuator"],
               training_phase_bins_missing=len(v["unsupported_calibration_cells"]),
               trained_phase_bins_without_independent_challenge=len(v["untested_phase_rows"]),
               original_g1=v["original_g1_contract"],
               empirical_phase_exceeding_trials=v["bound_exceeding_trials"],unsupported_phase_trials=v["unsupported_trials"],
               measured_planned_holds=dict(training=train["observed_fixed_goal_windows"],independent=actual["observed_fixed_goal_windows"]),
               issued_phase_snapshots=native['closed_issued_reference_snapshots'],
               terminal_owned_brake=native['terminal_owned_brake'],
               g5_global_max_witnesses=sum(any(z["violates"] for z in s["link_witnesses"]) for s in g["g5_q0"]),
               wrist_hold_goal_static_slack_m=g["wrist_terminal_scalar_margin_m"],phase_results=contracts,link_results=rows)
    save_json(out/"results.json",result)
    lines=["# H2 分相位实测结果","",
           f"冻结表 `{freeze['model_sha256']}`。训练含历史和新采集共 {split['training_total']} 个物理试次，独立验证 {v['trials']} 个物理试次。前瞻试次分别计入主挑战和计划终点延长保持。",
           "",f"速度与原 G1 包络 K1 为 **{v['K1']}**，原生与 Python 一致性 K2 为 **{k2['K2']}**，新相位包络 K3 为 **{v['K3']}**。实测物理速率超出 v_cap 有 {v['actual_over_cap_frames']} 帧、{v['actual_over_cap_trials']} 次试验；超过其 1.05 倍的试验有 {v['over_1p05_cap_trials']} 次。原 G1 表的域内数值超限涉及 {v['original_g1_contract']['trials_with_old_bound_exceedance']} 次。",
           "",f"新相位表有 {v['bound_exceeding_trials']} 个试次数值超限、{v['unsupported_trials']} 个试次出现无依据的相位速度格。逐相位按真实试次计数与最大超额见 [independent_phase_results.csv](independent_phase_results.csv)。",
           "",f"训练中测得起步响应取 T_start={model['T_start_s']:.3f}s，T_settle={train['T_settle_s']:.2f}s。实际保持原计划终点超过该时长的训练和独立试次为 {train['observed_fixed_goal_windows']}、{actual['observed_fixed_goal_windows']}。训练最大腕材料误差 {train['link_max_e_m']['wrist_link3']*1000:.4f}mm，独立最大 {actual['link_max_e_m']['wrist_link3']*1000:.4f}mm。腕部 r_hold={g['links']['wrist_link3']['hold']['r_m']*1000:.3f}mm，原目标容差内最大已知侧板净距 15.400mm，余量 {g['wrist_terminal_scalar_margin_m']*1000:.3f}mm。接近全路径由 H4 单独验证，终点再起步在本轮样本覆盖之外。所有运动连杆的仿真 URDF 均关闭重力。[capabilities.json](capabilities.json)",
           "",f"独立主批49个连杆速度档各3次。逐毫秒实测在目标档内出现过的主批重复有 {cohort_coverage['independent']['trials_with_real_in_bin_frame']}/147 个，长保持重复有 {cohort_coverage['independent_long']['trials_with_real_in_bin_frame']}/36 个，两组缺全部真实物理样本的速度分层分别为 {cohort_coverage['independent']['strata_with_no_real_in_bin_frame']}、{cohort_coverage['independent_long']['strata_with_no_real_in_bin_frame']} 个。原始指令、限速器输出和执行器实际应用三处对照见 [independent_validation.json](independent_validation.json)，逐速度档见 [independent_speed_coverage.csv](independent_speed_coverage.csv)。",
           "",f"在同一签发时刻固定材料点，将其与此后到物理停稳的实际刚体姿态比较，主批 {combined['cohorts']['independent']['confirmed_exceeding_trials']}/147 和长保持 {combined['cohorts']['independent_long']['confirmed_exceeding_trials']}/36 个试次可证 h 加实际材料位移超过冻结 r。最大已证超出 {combined['cohorts']['independent']['max_positive_lower_excess_m']*1000:.3f}mm。每条记录有命令归属、原生时间、被命中的物理时刻及同源三角分解。[逐时刻证据](independent_combined_radius.json)",
           "",f"训练有 {len(v['unsupported_calibration_cells'])} 个相位速度格缺完整位移或制动依据，完整训练格另有 {len(v['untested_phase_rows'])} 个未获独立双项检验。七个连杆的巡航零速格均缺证，零速档包含 0 到 1e−6 m/s 两端。原生签发和跟踪器面对只有单帧静止、来路相位不详的状态时会拒绝。",
           "",f"原生和 Python 按同表核对 {k2['native_lookup_queries']} 次，其中 {k2['bitwise_equal_supported']} 次有效查询逐位相同，{k2['identical_unsupported']} 次一致拒绝。五类相位共 1250 个随机关节姿态和每相位一个开阔地图正控，已签发、同状态启动被拒 {sum(x['signed_then_denied'] for x in k2['same_grid_phase_geometry'].values())} 次。另有 5 条连续插值轨迹边界核对。[原生对照](native_phase_parity.json)",
           "",f"编译后的跟踪器实际发令回调验证了 {len(native['closed_issued_reference_snapshots'])} 份前序参考快照。启动时相位证据不足时维持全相位约束，固定参考持续 T_settle 后确认保持，新段已受理但首条指令尚未下发时仍识别上一段保持。此后跟踪器依次记录起步、计划减速、故障刹车和未知。改变固定目标会因材料位移被拒；终点失去地图时原生制动接管签发编号 {native['terminal_owned_brake']}。另有 6 个实测关节状态输入核对 v_cap 与 1.05 倍故障行为。[原生回调与时间](native/tracker_terminal_hold.json)",
           "",f"实际控制器的指令重放、执行超域和每条原生中断记录可在 [independent_validation.json](independent_validation.json) 和 [native_early_stops.csv](native_early_stops.csv) 逐条核对。采集使用真实 Gazebo 控制器与原有跟踪器，H6 另行验证硬限实装。"]
    lines.extend(['', '独立主批第一次在首个 ODE 物理帧前因 GLX drawable 失败，0 个已登记试次暴露。相同无传感器世界在无显示模式下完成全批。控制器和动力学参数沿用原标定，183 个实测试次均计入。[独立开窗回执](independent_pre_exposure.json)'])
    (out/"results.md").write_text("\n".join(lines)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True)
    a=p.parse_args();root=a.workspace.resolve();report(root,root/STUDY/"612_round8/h2")
