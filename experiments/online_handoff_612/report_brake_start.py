"""Publish trial denominators, empirical stop/track envelopes and independent validation."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

from brake_start_trials import STUDY, read
from brake_start_envelope import save_csv
from calibrate_tracking_envelope import save_json, sha


def archive_final(out):
    source = out / "v3_age50_brake_start.json"
    if not (out / "source_pretrigger_domain_validation.json").exists():
        return None
    model = read(source)
    seal = read(out / "v3_age50_freeze.json")
    model_hash = sha(source)
    reg = read(out / "final_blind_protocol.json")
    if model_hash != seal["sha256"] or model_hash != reg["input_sha256"][source.name]:
        raise ValueError("Prospective artifact changed")
    w = Path(__file__).resolve().parents[2]
    for f, signature in reg["qualification_source_sha256"].items():
        if sha(w / f) != signature:
            raise ValueError("Original qualification implementation changed: " + f)
    aux = read(out / "final_blind_prefix_protocol.json")
    if (
        sha(Path(__file__).with_name("brake_start_source_prefix.py"))
        != aux["code_sha256"]
        or aux["model_sha256"] != model_hash
    ):
        raise ValueError("Source-age prefix protocol changed")
    controls = read(out / "frozen_age50_44_roles.json")
    aged = read(out / "domain_validation_age50_verification.json")
    prefix = read(out / "source_pretrigger_domain_validation.json")
    plan = read(out / "domain_protocol.json")
    files = list((out / "domain_validation/measured").glob("*.json"))
    if not (
        len(files) == controls["trials"] == plan["independent_trials"]
        and aged["brake_trials"]
        == prefix["covered_physical_brakes"]
        == sum(read(f)["kind"] != "start" for f in files)
    ):
        raise ValueError("Incomplete planned trial population")
    cases = {
        (r["index"], r["link"]): r
        for r in sorted(controls["outside_speed_support"], key=lambda r: r["speed"])
    }
    if len({i for i, l in cases}) != controls["trials_with_any_index_outside_domain"]:
        raise ValueError("Mismatch in native full-cycle domain counts")
    status = not any(
        (
            controls["in_domain_exceeding_trials"],
            controls["trials_with_any_index_outside_domain"],
            aged["trial_outside_domain"],
            aged["upper_bound_exceeding_trials"],
            len(prefix["outside_trials"]),
            len(prefix["prefix_upper_exceeding_trials"]),
        )
    )
    approval = dict(
        contract="G1 common support across all timing/velocity roles",
        schema="care_brake_start_qualification_v1",
        version=model["version"],
        model_sha256=model_hash,
        K1_pass=status,
        release_eligible=status,
        controls=dict(
            planned=plan["independent_trials"],
            recorded=len(files),
            in_domain_exceeding_trials=controls["in_domain_exceeding_trials"],
            outside_trials=controls["trials_with_any_index_outside_domain"],
            any_bin_numeric_exceeding_trials=controls["exceeding_trials"],
            all_roles_in_domain_trial_count=len(files)
            - controls["trials_with_any_index_outside_domain"],
            maximum_outside_speed_cases=list(cases.values()),
        ),
        stop_source_age_50ms=aged,
        pretrigger=prefix,
        provenance={
            f: sha(out / f)
            for f in (
                "domain_protocol.json",
                "v3_targeted_freeze.json",
                "v3_age50_freeze.json",
                "final_blind_protocol.json",
                "final_blind_prefix_protocol.json",
                "frozen_age50_44_roles.json",
                "domain_validation_age50_verification.json",
                "source_pretrigger_domain_validation.json",
            )
        },
        reuse="Final 44 trials were not used to fit or revise this frozen artifact; any later change of support semantics is retrospective.",
    )
    save_json(out / "final_qualification.json", approval)
    formal = out / "brake_start_envelope.json"
    prior = read(out / "freeze.json")
    original = out / "v2_deployment_freeze.json"
    if prior["selected"] == "v2" and not original.exists():
        if (
            sha(formal) != prior["sha256"]
            or sha(out / "v2_brake_start.json") != prior["sha256"]
        ):
            raise ValueError("Cannot retain the previous model identity")
        save_json(original, prior)
    if not original.exists():
        raise ValueError("Missing earlier v2 model receipt")
    if not formal.exists() or sha(formal) != model_hash:
        with NamedTemporaryFile(dir=out, delete=False) as tmp:
            tmp.write(source.read_bytes())
        os.replace(tmp.name, formal)
    save_json(
        out / "freeze.json",
        dict(
            selected=model["version"],
            file=formal.name,
            sha256=sha(formal),
            design_sha256=plan["independent_design_sha256"],
            K1_pass=status,
            release_eligible=status,
            qualification_file="final_qualification.json",
            qualification_sha256=sha(out / "final_qualification.json"),
            previous_freeze="v2_deployment_freeze.json",
            scope="Frozen measured research table. Production runner must separately enforce compatibility, speed support and state age.",
        ),
    )
    return approval


def report(out):
    qualification = archive_final(out)
    model = read(out / "brake_start_envelope.json")
    frozen = read(out / "freeze.json")
    assert frozen["sha256"] == sha(out / "brake_start_envelope.json")
    hist = read(out / "main/measurement_summary.json")
    validation = read(out / "v1_detailed_validation.json")
    independent = {}
    for f in sorted(out.glob("*_independent_validation.json")):
        independent[f.name.replace("_independent_validation.json", "")] = read(f)
    zero = []
    for link, t in model["links"].items():
        zero.append(
            dict(
                link=link,
                h_mm=1000 * model["hard_floor_m"],
                e_mm=1000 * t["e_m"][0],
                s_mm=1000 * t["s_m"][0],
                r_mm=1000 * t["r_m"][0],
                tau_ms=1000 * t["tau_s"][0],
                max_calibrated_speed_mps=t["max_calibrated_speed_mps"],
                e_factor=t["multipliers"]["e"],
                s_factor=t["multipliers"]["s"],
                tau_factor=t["multipliers"]["tau"],
            )
        )
    save_csv(out / "stationary_margins.csv", zero)
    bins = []
    for link, t in model["links"].items():
        for i, u in enumerate(model["speed_upper_mps"]):
            low = 0 if i == 0 else model["speed_upper_mps"][i - 1]
            bins.append(
                dict(
                    link=link,
                    bin=i,
                    lower_mps=low,
                    upper_mps=u,
                    max_common_calibrated_speed_mps=t["max_calibrated_speed_mps"],
                    last_bin_truncated=low < t["max_calibrated_speed_mps"] < u,
                    has_common_speeds=t["r_m"][i] is not None
                    and (i == 0 or t["max_calibrated_speed_mps"] > low),
                    e_m=t["e_m"][i],
                    s_trigger_m=t.get("s_trigger_m", t["s_m"])[i],
                    s_age_50ms_m=t.get("s_source_age_50ms_m", t["s_m"])[i],
                    s_m=t["s_m"][i],
                    tau_s=t["tau_s"][i],
                    hard_floor_m=model["hard_floor_m"],
                    r_m=t["r_m"][i],
                    primary_train_e_factor=t["multipliers"]["e"],
                    primary_train_s_factor=t["multipliers"]["s"],
                    primary_train_tau_factor=t["multipliers"]["tau"],
                    extra_observed_max_multiplier=1.2
                    if "additional_calibration_witnesses" in t
                    else None,
                )
            )
    save_csv(out / "final_bins.csv", bins)
    by_cohort = []
    for cohort in ("main", "external", "domain_train", "domain_validation"):
        cases = [read(f) for f in sorted((out / cohort / "measured").glob("*.json"))]
        for kind in ("start", "early_stop", "cruise_stop"):
            for tier in range(5):
                portion = [
                    r
                    for r in cases
                    if r["kind"] == kind and r["requested_tier"] == tier
                ]
                if not portion:
                    continue
                by_cohort.append(
                    dict(
                        cohort=cohort,
                        kind=kind,
                        tier=tier,
                        formal_trials=len(portion),
                        historical_start_poses=len({r["pose"] for r in portion}),
                        requested_peak_rad_s=portion[0]["requested_peak_rad_s"],
                        feasible_peak_min_rad_s=min(
                            r["feasible_peak_rad_s"] for r in portion
                        ),
                        feasible_peak_max_rad_s=max(
                            r["feasible_peak_rad_s"] for r in portion
                        ),
                        realized_peak_min_rad_s=min(
                            r["measured_peak_rad_s"] for r in portion
                        ),
                        realized_peak_max_rad_s=max(
                            r["measured_peak_rad_s"] for r in portion
                        ),
                        contacts=sum(r["raw_contact_pairs"] for r in portion),
                        reference_cycles=sum(r["reference_samples"] for r in portion),
                        physics_frames=sum(r["physical_states"] for r in portion),
                    )
                )
    save_csv(out / "cohort_tiers.csv", by_cohort)
    sessions = []
    for cohort in ("main", "external", "domain_train", "domain_validation"):
        cohort_root = out / cohort
        for session in sorted((cohort_root / "sessions").glob("*")):
            physical = session / "physics.bin"
            if (
                not physical.is_file()
                or not (session / "live_components.json").is_file()
            ):
                continue
            trials = [
                f
                for f in (cohort_root / "trials").glob("*.json")
                if read(f)["session"] == session.name
            ]
            if not trials:
                continue
            info = read(session / "provenance.json")
            sessions.append(
                dict(
                    cohort=cohort,
                    name=session.name,
                    formal_trials=len(trials),
                    physics_bytes=physical.stat().st_size,
                    complete_1ms_ode_trace_sha256=sha(physical),
                    hardware_path_sha256=sha(session / "live_components.json"),
                    physics_reader_so_sha256=info["physics_reader_so_sha256"],
                    controller_so_sha256=info["controller_so_sha256"],
                    params_xml_sha256=sha(session / "params.launch"),
                    wire_description_sha256=sha(session / "actuator_wire.json"),
                )
            )
    save_json(out / "session_evidence.json", dict(sessions=sessions))
    verdicts = []
    rechecks = [
        (title, read(out / file))
        for title, file in [
            ("v2_recheck_original", "v2_calibration_recheck.json"),
            ("v3_recheck_original", "v3_original_holdout_recheck.json"),
            ("v3_recheck_previous_external", "v3_prior_external_recheck.json"),
            ("final_44_frozen_age50", "frozen_age50_44_roles.json"),
        ]
        if (out / file).exists()
    ]
    for n, v in [("v1_original_holdout", validation), *independent.items(), *rechecks]:
        by_metric = Counter()
        for row in v["exact_cycle_and_trial_counts_by_velocity_role"]:
            by_metric[row["metric"]] += row["exceeding_in_domain"]
        verdicts.append(
            dict(
                name=n,
                trials=v["trials"],
                result=v["frozen_version"],
                trials_exceeding_at_least_one_covered_bound=v[
                    "in_domain_exceeding_trials"
                ],
                distinct_trials_with_any_role_outside_domain=v[
                    "trials_with_any_index_outside_domain"
                ],
                in_domain_excesses_by_role_and_link=dict(by_metric),
            )
        )
    lines = [
        "# 真实空场起步与制动标定",
        "",
        f"主试验使用 {hist['pose_count']} 个可追溯的历史实测姿态。共 {hist['total']} 次独立执行，按试次分为 420 次训练和 180 次原始留出。控制器和跟踪器间的带戳限幅器工作在 100 Hz。逐帧保存了 {hist['actual_control_references']:,} 个实际控制参考和 {hist['independent_physics_1ms']:,} 个 Gazebo ODE 物理时刻。",
        "",
        "|类型|正式试次|不同起始姿态|触发时的运动相位范围（s）|触发到执行器首个确认制动命令（ms）|",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "start": "静止起步并验证匀速段",
        "early_stop": "起步后随机制动",
        "cruise_stop": "匀速中制动",
    }
    for k, s in hist["classes"].items():
        x, y = s["actual_trigger_phase_range_s"]
        a, b = s["tau_s_range"]
        lines.append(
            f"|{labels[k]}|{s['trials']}|{s['distinct_poses']}|{x:.3f}–{y:.3f}|{a * 1000:.1f}–{b * 1000:.1f}|"
        )
    lines += [
        "",
        f"冻结表取 {model['version']}。速度使用各祖先驱动轴到该连杆碰撞材料点的配置无关力臂上界，与对应关节角速度绝对值相乘后求和。所有控制回执同时按实测物理速度、最近实测关节消息、已发参考和已签轨迹参考验证。原始制动位移从触发计至实测停稳，取同一 token 的原生 STOPPING 和 Gazebo 实际执行器回执。正式 s 同时覆盖来源姿态至停稳的位移。",
        "",
        "|连杆|静止档 e（mm）|静止档 s（mm）|h+e+s（mm）|τ（ms）|获支持最高分档速度（m/s）|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for z in zero:
        lines.append(
            "|{link}|{e_mm:.3f}|{s_mm:.3f}|{r_mm:.3f}|{tau_ms:.1f}|{max_calibrated_speed_mps:.4f}|".format(
                **z
            )
        )
    lines += [
        "",
        f"零档上界 1×10⁻⁶ m/s。正式起始时已有非零期望、限幅或执行器命令的试次共 {hist['trials_with_any_preexisting_nonzero_command_at_q0']}。早停中在物理上已静止的有 {hist['fully_physically_stationary_early_stops']} 次，其中 {hist['fully_stationary_early_stops_with_nonzero_signed_reference']} 次在触发时已有非零签入参考。",
        "",
        "|验证集|表|试次|支持域内出现超限的试次|至少一个速度角色越出标定域的试次|",
        "|---|---|---:|---:|---:|",
    ]
    for v in verdicts:
        lines.append(
            "|{name}|{result}|{trials}|{trials_exceeding_at_least_one_covered_bound}|{distinct_trials_with_any_role_outside_domain}|".format(
                **v
            )
        )
    if qualification:
        c = qualification["controls"]
        s = qualification["stop_source_age_50ms"]
        pc = qualification["pretrigger"]
        lines += [
            "",
            f"**独立验收 K1 {'通过' if qualification['K1_pass'] else '未通过'}。** 前瞻留出的 {c['recorded']} 次均取到完整物理数据，{c['all_roles_in_domain_trial_count']} 次所有速度角色均在冻结的共同支持域内。域内 e、s、τ 越界共 {c['in_domain_exceeding_trials']} 次。把域外也按所在速度档的数值进行附加检查，超界仍为 {c['any_bin_numeric_exceeding_trials']} 次。",
            "",
            "|试次|连杆|实测最高速度（m/s）|共同支持上限（m/s）|",
            "|---:|---|---:|---:|",
        ]
        for r in c["maximum_outside_speed_cases"]:
            lines.append(
                f"|{r['index']}|{r['link']}|{r['speed']:.6f}|{r['calibrated']:.6f}|"
            )
        lines += [
            "",
            f"冻结参数和时延验收代码在第一条留出试次前已保存，完整哈希清单在自动评分完成后、人工读取结果前归档。其中的 {s['brake_trials']} 次实际制动的来源时延允许 0–50 ms，每次检验 51 个原生 1 ms ODE 姿态、7 条运动连杆和实测/已签两种速度，合计 {s['source_pose_link_role_observations']:,} 项。在共同支持域内，全部时刻至停稳的位移上界超限 {s['upper_bound_exceeding_trials']} 次。触发前同样检查了每个源姿态至触发的物理轨迹。实际收到的最近关节状态最多晚 {pc['max_realized_latest_source_age_ms']:g} ms，以它为起点得到的位移上界比以触发姿态为起点最多大 {1000 * pc['largest_origin_choice_increase_m']:.3f} mm。其余 1 ms 源时刻对应同批真实运动中的额外时延检验。",
            "",
            "600 次初始主试验后另采 180 次独立试验。该独立集暴露 25 次界内超限，进入下一版标定。另有 12 次按冻结方向设计的扩域试验。最后的 44 次从未参与调系数。原始触发位移、实际状态来源位移、50 ms 可选起点分开保留。 [冻结验收](final_qualification.json) · [事先固定的 44 次设计](domain_protocol.json) · [实测源位置至触发](source_pretrigger_domain_validation.csv) · [速度角色逐项分母](frozen_age50_44_roles_cycles.csv)",
        ]
    diagnostic = out / "role_support_diagnostic.json"
    if diagnostic.exists():
        diag = read(diagnostic)
        tested = diag["cohorts"]["domain_validation"]
        train = diag["cohorts"]["domain_train"]

        def count(d, k):
            return d.get(k, {}).get("count", 0)

        lines += [
            "",
            f"**揭盲后的速度角色分析。** 使用相同的 r 数值，将实测与参考的数字支持上限分别取自身实测时钟或参考时钟的较低值，再取本类 e、s 上限的较低值。原 44 次中此口径域外 {count(tested, 'role_r_outside')} 次，数值超界 {count(tested, 'role_r_numeric_excess')} 次。12 次刻意扩域的训练中有 {count(train, 'role_r_outside')} 次仍有本角色的 r 支持不足。角色分析新增的独立检验数为 {diag['new_independent_trial_count']}。正式 K1 保留共同支持域。 [逐连杆支持上限](role_support_caps.csv) · [所有物理窗和速度角色](role_support_all_cohorts.csv)",
        ]
    lines += [
        "",
        "在当前每轴 0.5 rad/s² 限幅下，从静止加速到 2 rad/s 再停下，达到峰值的轴需要至少 8 rad 的单向行程。最长轴全跨度 6.28 rad。第五档保留指定 2 rad/s 与各姿态、方向的实际可达峰值，超出实证支持的速度单列。",
        "",
        "每个控制时刻均有对应 ODE 同毫秒的真实关节状态。再由同份 URDF 计算箱体和有限圆柱表面的同材料点位移。箱体八顶点覆盖位移最大值，圆柱来自两端圆周多边形并加旋转弧矢差上界。采样间隔为 Gazebo 的 1 ms 物理步长。表中上界来自本次仿真训练与留出处理。",
        "",
        "逐次运行及物理来源在 [trial_evidence.csv](main/trial_evidence.csv)，静止与运动速度组合在 [stationary_and_moving_roles.csv](main/stationary_and_moving_roles.csv)。按速度角色的留出样本及超限计数在 [v1_detailed_validation_cycles.csv](v1_detailed_validation_cycles.csv)，逐连杆、速度档与训练见证在 [v1_bins.csv](v1_bins.csv)。",
        "",
        "按控制周期导出全部碰撞材料点和连续表面参数的命令为",
        "",
        "```sh",
        "/usr/bin/python3 -B scripts/calibrate_brake_and_start.py surface --workspace /home/zhicheng/Project/CAREPlanner --cohort main --trial-index 494 --link link4",
        "```",
        "",
    ]
    (out / "g1_report.md").write_text("\n".join(lines))
    save_json(
        out / "g1_report.json",
        dict(
            artifact_sha256=frozen["sha256"],
            model_version=model["version"],
            static_margins=zero,
            validation=verdicts,
            physical_trial_denominators=hist,
            final_qualification=qualification,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    args = p.parse_args()
    report(args.workspace.resolve() / STUDY / "612_round7/g1")
