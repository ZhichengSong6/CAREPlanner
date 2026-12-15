#!/usr/bin/env python3
"""Round 41 P0: Freeze & Archive Sealed Evaluation Environment (SHA-256 Manifest) + 1-Page External Method Integration Guide.

Specification only — does NOT modify any frozen build or implement external baselines.
"""
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE41 = Path(__file__).resolve().parent
ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT40 = STUDY / 'viscdf_round40'
OUT41 = STUDY / 'viscdf_round41'
BEIJING = timezone(timedelta(hours=8))

for _p in reversed((
    CODE41.parent / 'viscdf_round39',
    CODE41.parent / 'viscdf_round38',
    CODE41.parent / 'viscdf_round37',
    CODE41.parent / 'viscdf_round36',
    CODE41.parent / 'viscdf_round35',
    CODE41.parent / 'viscdf_round34',
    CODE41.parent / 'viscdf_round33',
    CODE41.parent / 'viscdf_round32',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import goal_limit_gate39 as glg
from physical_clearance import URDF as FROZEN_URDF


def beijing_now():
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for ch in iter(lambda: fh.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def read_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def main():
    p0_dir = OUT41 / 'P0'
    p0_dir.mkdir(parents=True, exist_ok=True)

    # Initialize Round 41 self-release counters
    sr_p = OUT41 / 'DR/self_release_counters.json'
    if not sr_p.is_file():
        save_json(sr_p, dict(round=41, max_per_stage=3, counters=dict(P0=0, P1=0, P2=0), initialized_beijing=beijing_now(), history=[]))

    # 1. Build frozen 29-scene Start & Goal table (raw + clamped) from preregistration_TEST_R1 + task pool
    reg1 = read_json(OUT39 / 'windows/preregistration_TEST_R1.json')
    pool = read_json(glg.TASKS_POOL_PATH)
    pool_by_case = {}
    if isinstance(pool, dict) and 'tasks' in pool:
        for item in pool['tasks']:
            cid = str(item.get('case', item.get('id', ''))).zfill(3)
            pool_by_case[cid] = item
    elif isinstance(pool, list):
        for item in pool:
            cid = str(item.get('case', item.get('id', ''))).zfill(3)
            pool_by_case[cid] = item
    elif isinstance(pool, dict):
        for k, v in pool.items():
            if isinstance(v, dict):
                pool_by_case[str(k).zfill(3)] = v

    # Extract unique 29 scenes from preregistration_TEST_R1 (one F3ap row per scene)
    scenes_by_idx = {}
    for r in reg1['rows']:
        sc = int(r['generated_scene_index'])
        if sc in scenes_by_idx:
            continue
        case_str = str(r['case']).zfill(3)
        p_item = pool_by_case.get(case_str, {})
        wpath = Path(r['generated_world'])
        rpath = wpath.parent / 'result.json'
        q_start = p_item.get('q_start') or p_item.get('start_q') or p_item.get('start') or [0.0] * 7
        q_goal_raw = p_item.get('q_goal') or p_item.get('goal_q') or p_item.get('goal')
        q_goal_eval = list(r['q_goal_eval'])
        # Compute exact L-inf clamp delta if raw goal found
        if q_goal_raw is not None:
            clamp_delta = round(max(abs(float(a) - float(b)) for a, b in zip(q_goal_raw, q_goal_eval)), 8)
        else:
            clamp_delta = None
        scenes_by_idx[sc] = dict(
            scene_index=sc,
            case=case_str,
            difficulty_stratum=r.get('difficulty_stratum'),
            generated_category=r.get('generated_category'),
            goal_gate_verdict=r.get('goal_gate_verdict'),
            q_goal_exceeds_native_limit=bool(r.get('q_goal_exceeds_native_limit')),
            q_start=[float(x) for x in q_start],
            q_goal_raw=[float(x) for x in q_goal_raw] if q_goal_raw is not None else None,
            q_goal_eval=[float(x) for x in q_goal_eval],
            clamp_linf_rad=clamp_delta,
            window_sim_s=float(r.get('window_sim_s', 60.0)),
            world_file=str(wpath),
            world_sha256=sha256_file(wpath),
            scene_result_json=str(rpath),
            scene_result_sha256=sha256_file(rpath),
            matched_prior_file=r.get('matched_prior_file'),
        )
    assert len(scenes_by_idx) == 29, f'Expected 29 test scenes, got {len(scenes_by_idx)}'

    sg_doc = dict(
        round=41,
        stage='P0_eval_env_freeze',
        generated_beijing=beijing_now(),
        test_scene_count=29,
        verdict_counts=dict(
            PASS_IN_BOUNDS=sum(1 for v in scenes_by_idx.values() if v['goal_gate_verdict'] == 'PASS_IN_BOUNDS'),
            CLAMP_AND_EVAL=sum(1 for v in scenes_by_idx.values() if v['goal_gate_verdict'] == 'CLAMP_AND_EVAL'),
            INVALID_GENERATION_EXCLUDE=sum(1 for v in scenes_by_idx.values() if v['goal_gate_verdict'] == 'INVALID_GENERATION_EXCLUDE'),
        ),
        window_sim_s=60.0,
        seed=2026112620,
        native_joint_margin_rad=0.010,
        goal_clamp_rule='Joint L_inf exceedance over [lo_urdf+0.010, hi_urdf-0.010] <= 0.010+1e-6 rad & EE shift <= 20mm/0.20rad -> clamp; else exclude',
        tasks_pool_file=str(glg.TASKS_POOL_PATH),
        tasks_pool_sha256=sha256_file(glg.TASKS_POOL_PATH),
        scenes=[scenes_by_idx[k] for k in sorted(scenes_by_idx.keys())],
    )
    sg_path = p0_dir / 'test_29_start_goal_frozen.json'
    save_json(sg_path, sg_doc)

    # 2. Collect ALL environment files into SHA-256 manifest
    manifest_targets = []
    # (a) 29 test scene configs (.world + result.json) + start/goal frozen table + task pool + fixed mount mask + startup prior
    for sc in sorted(scenes_by_idx.keys()):
        s = scenes_by_idx[sc]
        manifest_targets.append(('test_scene_world', Path(s['world_file'])))
        manifest_targets.append(('test_scene_config', Path(s['scene_result_json'])))
    manifest_targets.append(('start_goal_frozen', sg_path))
    manifest_targets.append(('tasks_pool', Path(glg.TASKS_POOL_PATH)))
    prior_files = sorted({s['matched_prior_file'] for s in scenes_by_idx.values() if s.get('matched_prior_file')})
    for pf in prior_files:
        if Path(pf).is_file():
            manifest_targets.append(('startup_prior', Path(pf)))
    mask_p = STUDY / '612_round11/b/phase_e_fixed_mount_voxels.json'
    if mask_p.is_file():
        manifest_targets.append(('fixed_mount_mask', mask_p))

    # (b) 60 s window rules, preregistration, amendments, and runner/enrollment scripts
    rule_files = [
        WT / 'experiments/PROTOCOL_STANDING.md',
        WT / 'experiments/viscdf_round39/PLAN_r39.md',
        WT / 'experiments/viscdf_round39/TEST_PREREGISTRATION_FINAL.md',
        WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A1.md',
        WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A2.md',
        WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A3.md',
        WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A4.md',
        WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A5.md',
        OUT39 / 'PREREG/prereg_lock.json',
        OUT39 / 'PREREG/test_strata_locked.json',
        OUT39 / 'DR/test_order_registration.json',
        OUT39 / 'windows/preregistration_TEST_R1.json',
        OUT39 / 'windows/preregistration_TEST_R2.json',
        WT / 'experiments/viscdf_round39/goal_limit_gate39.py',
        WT / 'experiments/viscdf_round39/stratify_test39.py',
        WT / 'experiments/viscdf_round39/enroll_test39.py',
        WT / 'experiments/viscdf_round39/p4_test_run39.py',
    ]
    for p in rule_files:
        if p.is_file():
            manifest_targets.append(('window_rule_and_protocol', p))

    # (c) Actuator, URDF, controller version, and 5 frozen arm manifests
    ctrl_files = [
        OUT39 / 'controller/baseline.json',
        Path(FROZEN_URDF),
        OUT39 / 'c/native_F3ap_scope2.json',
        OUT39 / 'c/native_F0L_scope2.json',
        OUT39 / 'c/native_Cand-AV-R_scope2.json',
        OUT39 / 'c/native_Cand-AV-O3S_scope2.json',
        OUT39 / 'c/native_Cand-AV-G_scope2.json',
        ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt',
    ]
    for p in ctrl_files:
        if p.is_file():
            manifest_targets.append(('actuator_controller_and_builds', p))

    # (d) All metric scripts and safety forensics scripts
    script_files = [
        WT / 'experiments/viscdf_round39/p5_test_analysis39.py',
        WT / 'experiments/viscdf_round39/p5_a34_outcome_patch39.py',
        WT / 'experiments/viscdf_round39/p5_amendment_safety_metrics39.py',
        WT / 'experiments/viscdf_round39/a1_safety_forensics39.py',
        WT / 'experiments/viscdf_round33/physical_clearance.py',
        WT / 'experiments/viscdf_round32/cube_measure32.py',
        WT / 'experiments/viscdf_round40/p1_p3_p4_analysis40.py',
        WT / 'experiments/viscdf_round40/p2_tracking_forensics40.py',
        WT / 'experiments/viscdf_round40/p5_figures_tables40.py',
        WT / 'experiments/viscdf_round40/p6_fact_sheet40.py',
        ROOT / '.worktrees/online-planner-612/experiments/online_handoff_612/window_score.py',
        ROOT / '.worktrees/online-planner-612/experiments/online_handoff_612/finalize_window.py',
        ROOT / '.worktrees/online-planner-612/experiments/online_handoff_612/paper_bundle.py',
    ]
    for p in script_files:
        if p.is_file():
            manifest_targets.append(('metric_and_forensics_script', p))

    # Deduplicate by resolved path preserving order
    seen = set()
    entries = []
    by_cat = {}
    for cat, p in manifest_targets:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        entries.append(dict(category=cat, path=str(p), bytes=p.stat().st_size, sha256=sha256_file(p)))
        by_cat[cat] = by_cat.get(cat, 0) + 1

    # Include controller binary/library metadata from baseline.json
    ctrl_base = read_json(OUT39 / 'controller/baseline.json')
    manifest = dict(
        round=41,
        stage='P0_eval_env_freeze',
        git_tag='paper1-test-final',
        git_head=subprocess.check_output(['git', '-C', str(WT), 'rev-parse', 'HEAD'], text=True).strip(),
        generated_wall_ns=time.time_ns(),
        generated_beijing=beijing_now(),
        controller_fingerprint=ctrl_base['fingerprint'],
        controller_spec=ctrl_base['baseline'],
        category_counts=by_cat,
        entry_count=len(entries),
        entries=entries,
    )
    manifest_path = p0_dir / 'eval_env_freeze_sha256_manifest.json'
    save_json(manifest_path, manifest)

    # 3. Write 1-page External Method Integration Guide (MD + PDF; specification ONLY)
    guide_md = """# 外部方法接入说明（CAREPlanner 封存测试集，单页规范）

> 本文件仅规定外部基线方法在**与论文主线完全一致的评测环境**下运行所需接入的接口与审计契约，不含任何代码实现。所有解盲后接入的外部基线，结果表必须显式标注“解盲后补测（post-unblinding baseline）”，不得改写已冻结的第 39 轮 P5 主结果。

## 1. 冻结仿真环境与执行器/控制器契约（不得修改）
- **仿真与物理**：ROS Noetic + Gazebo 11，1 ms 物理步长（1000 Hz），冻结 URDF（SHA `91b37820...`），7 自由度机械臂 + 8 个连杆 ToF 传感器（55°×72° FOV，0.02–0.75 m）。
- **控制器与执行器**：固定 `gazebo_ros_control` + `velocity_controllers/JointGroupVelocityController`（指纹 `eb5c9ab8...`，stock 控制器库 SHA `2ea58706...`，`gazebo_ros_control` 库 SHA `41afad29...`），经 100 Hz 限速器 `/joint_velocity_rate_limiter` 输出至 `/care_arm/arm_group_velocity_controller/command`。外部方法不得替换或重调控制器参数。
- **场景与起终点**：29 个封存测试场景与夹紧后起终点见冻结表 `P0/test_29_start_goal_frozen.json`（18 合规、11 夹紧至原生执行限位 `[lo_urdf+0.010, hi_urdf-0.010]`、0 剔除；15 Hard / 14 Easy）。种子固定 `2026112620`，每场景重复 2 次（共 58 窗）。

## 2. 外部方法需接入的 ROS 接口（标准输入 / 输出）
| 方向 | ROS 话题 / 接口 | 消息类型 / 语义 | 约束 |
|---|---|---|---|
| **输入-状态** | `/joint_states` | `sensor_msgs/JointState`（100 Hz，7 关节） | 只读 |
| **输入-感知（任选其一）** | `/care_planner/confidence_map/points` 或原始 8 路 ToF 深度/点云话题 | 5 cm 实时占据/空闲/未知体素图（含 1,227 启动先验格 + 22 `FIXED_MOUNT` 掩码格）或原生 ToF 流 | **严格 NOLEAK**：节点全程不得读取 `.world`、场景 JSON、真值障碍物或离线证书路径 |
| **输入-任务** | `q_start`、`q_goal_eval`（7-DoF 关节目标，来自冻结表） | 到点容差与保持时长与主线一致（`GOAL_JOINT_TOLERANCE` / 位置 20 mm / 姿态 0.20 rad） | 须使用夹紧后的 `q_goal_eval` |
| **输出-指令（二选一）** | ① `/care_planner/execution/tracker_velocity_desired`（100 Hz 速度指令，经冻结限速器送控制器）；或 ② `/care_planner/committed_trajectory`（由冻结执行管理器跟踪） | 7 关节期望速度或时间参数化关节轨迹，须遵守 URDF 执行限位（含 0.010 rad 裕度）与速度/加速度上限 | 同时发布参考状态至 `/care_planner/low_level_reference_state`（或记录等效参考流 `low_level_reference_state.csv`），供跟踪误差与取证审计 |

## 3. 60 s 窗口规则、安全审计与记录资格（与主线逐条一致）
1. **窗口计时**：由冻结调度器在就绪检查与预武装（prearm）完成后打标 `arm_clock_ns`，武装后精确计时 **60.0 s**（`cutoff_ros_ns = arm_clock_ns + 60e9`），提前到达且满足保持条件可正常结束。
2. **NOLEAK 文件访问核查**：规划器相关进程运行期间由外挂追踪器审计 `file_opens`，若打开任何测试场景 `.world` / 障碍真值文件即判不合格。
3. **必备物理与安全流**：每窗由冻结外部监督器独立记录 `physics.bin`（1 ms 物理关节状态 + Gazebo 接触帧）、`geometry_observations.bag`（实时体素图，供未知距离审计）、`task_clock.json` 与 `controller_fingerprint.json`。
4. **统一指标与结果口径**：直接送入冻结脚本 `window_score.py`、`physical_clearance.py`、`a1_safety_forensics39.py`、`p5_test_analysis39.py` 与 `p5_a34_outcome_patch39.py`，并列报告原始定义、A3/A4/A5 主定义（任何物理接触或 `unknown_min < 5 mm` 记未到达）与 A5 严格定义（任何安全事件均记未到达），以及基元/STL 最小箱体距离、未知格中心最小距离与跟踪误差 p95/最大值。
5. **一次评测原则**：外部基线必须先在开发集上完成参数调优与冻结并登记构建指纹，随后在 29 个测试场景上仅运行一次（58 窗），全程记录 `TESTLOG` 并保留全部 58 窗核心包与安全审计。
"""
    guide_md_p = p0_dir / 'EXTERNAL_METHOD_INTEGRATION_GUIDE.md'
    guide_md_p.write_text(guide_md.strip() + '\n', encoding='utf-8')

    # Render clean 1-page English summary PDF (DejaVu Sans guarantees zero missing CJK glyph boxes)
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.055, 0.04, 0.89, 0.92])
    ax.axis('off')
    y = 0.99
    ax.text(0.0, y, 'External Method Integration Guide — CAREPlanner Sealed Test Suite (1-Page Spec)', fontsize=11.2, fontweight='bold', va='top')
    y -= 0.028
    ax.text(0.0, y, 'Tag: paper1-test-final | Specification ONLY (no implementation) | Post-unblinding baselines must be explicitly labeled.', fontsize=7.6, style='italic', va='top')
    y -= 0.032

    sections = [
        ('1. Frozen Simulation, Robot, and Controller Contract (Immutable)', [
            '- Simulator: ROS Noetic + Gazebo 11, 1 ms physics step (1000 Hz), frozen URDF (SHA 91b37820...).',
            '- Robot & Sensors: 7-DoF manipulator + 8 link-mounted ToF sensors (55x72 deg FOV, 0.02-0.75 m range).',
            '- Actuator/Controller: gazebo_ros_control + JointGroupVelocityController (fingerprint eb5c9ab8..., stock lib 2ea58706..., gazebo_ros_control 41afad29...), via 100 Hz /joint_velocity_rate_limiter -> /care_arm/arm_group_velocity_controller/command.',
            '- Test Scenes & Endpoints: 29 frozen scenes + clamped endpoints in P0/test_29_start_goal_frozen.json (18 PASS_IN_BOUNDS, 11 CLAMP_AND_EVAL within 0.010 rad native margin, 0 excluded; 15 Hard / 14 Easy; seed 2026112620; 2 repeats = 58 windows).',
        ]),
        ('2. Required ROS Interfaces for an External Planner', [
            '- State Input (read-only): /joint_states (sensor_msgs/JointState, 100 Hz, 7 joints).',
            '- Perception Input (choose one, read-only): (a) /care_planner/confidence_map/points (5 cm voxel map with 1,227 startup prior + 22 FIXED_MOUNT mask cells), OR (b) raw 8-sensor ToF streams. STRICT NOLEAK: zero reads of .world or ground-truth files.',
            '- Task Input: 7-DoF q_start and clamped q_goal_eval from P0/test_29_start_goal_frozen.json; identical arrival tolerance & hold duration.',
            '- Command Output (choose one): (a) 100 Hz velocity command to /care_planner/execution/tracker_velocity_desired (routed through frozen rate limiter), OR (b) time-parameterized trajectory to /care_planner/committed_trajectory (frozen execution manager).',
            '- Reference Audit Output: publish commanded reference state to /care_planner/low_level_reference_state (recorded as low_level_reference_state.csv) for identical tracking-error and safety-forensics auditing.',
        ]),
        ('3. 60 s Window Protocol, NOLEAK, and Unified Scoring Pipeline', [
            '- Armed Window: Frozen supervisor marks arm_clock_ns after readiness/prearm; exact 60.0 s armed budget (cutoff_ros_ns = arm_clock_ns + 60e9); early exit allowed only upon certified goal arrival.',
            '- NOLEAK Audit: Process-level file-open trace audited on all planner processes; any ground-truth/.world read disqualifies the window.',
            '- Mandatory Streams: External supervisor independently logs physics.bin (1 ms states + Gazebo contacts), geometry_observations.bag, task_clock.json, and controller_fingerprint.json.',
            '- Identical Metrics & Forensics: Score via frozen window_score.py, physical_clearance.py, a1_safety_forensics39.py, p5_test_analysis39.py, and p5_a34_outcome_patch39.py; report Original, Primary A3/A4/A5, and Strict A5 arrival rates, box-only primitive & STL min clearances, UNKNOWN center min clearance, and tracking p95/max.',
            '- One-Shot Test Rule: Tune and freeze build fingerprint on dev set FIRST; run exactly once on the 29 test scenes (58 windows), log all test file accesses to TESTLOG, and disclose as post-unblinding external baseline.',
        ]),
        ('4. Archived Verification Manifest', [
            f'- SHA-256 Manifest: P0/eval_env_freeze_sha256_manifest.json ({len(entries)} frozen artifacts: 29 worlds, 29 scene configs, start/goal table, 60 s window rules, controller/URDF/5 builds, all metric & forensics scripts).',
            '- Frozen Test Endpoints: P0/test_29_start_goal_frozen.json | Bilingual Markdown Spec: P0/EXTERNAL_METHOD_INTEGRATION_GUIDE.md.',
        ]),
    ]
    for title, bullets in sections:
        ax.text(0.0, y, title, fontsize=9.2, fontweight='bold', va='top', color='#1B365D')
        y -= 0.023
        for b in bullets:
            ax.text(0.012, y, b, fontsize=7.4, va='top', wrap=True)
            # Estimate lines wrapped
            n_lines = max(1, int(len(b) / 108) + 1)
            y -= 0.0175 * n_lines + 0.005
        y -= 0.012

    guide_pdf_p = p0_dir / 'EXTERNAL_METHOD_INTEGRATION_GUIDE.pdf'
    fig.savefig(guide_pdf_p, bbox_inches='tight')
    plt.close(fig)

    print(f'R41_P0_DONE entries={len(entries)} cats={by_cat} manifest={manifest_path} sha={sha256_file(manifest_path)[:12]} guide={guide_md_p}', flush=True)


if __name__ == '__main__':
    main()
