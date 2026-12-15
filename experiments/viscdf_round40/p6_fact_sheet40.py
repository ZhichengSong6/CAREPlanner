#!/usr/bin/env python3
"""Round 40 P6: Method Fact Sheet (<= 1 page), Per-Cycle Compute Timings, Hardware, and Protocol Timeline.

POST-UNBLINDING EXPLORATORY / ARCHIVAL DOCUMENTATION (解盲后探索性/方法事实清单).
"""
import collections
import concurrent.futures
import csv
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT40 = STUDY / 'viscdf_round40'
BEIJING = timezone(timedelta(hours=8))
TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')

KV_FLOAT_RE = re.compile(r'\b(solve_ms|total_plan_ms|cdf_roundtrip_ms|final_gcdf_roundtrip_ms|exact_vbc_roundtrip_ms|candidate_total_safety_pipeline_ms)=([-+0-9.eE]+)')


def beijing_now():
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')


def read_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _extract_one_timings(args):
    tag, arm = args
    zpath = OUT39 / 'paper_windows/round39' / f'{tag}.zip'
    viscdf_q_ms = []
    viscdf_sel_ms = []
    solve_ms = []
    total_plan_ms = []
    cdf_rt_ms = []
    fgcdf_ms = []
    vbc_ms = []
    guard_ms = []

    def parse_lp(raw_bytes, arm_ns, cutoff_ns):
        for r in csv.DictReader(io.StringIO(raw_bytes.decode('utf-8', errors='replace'))):
            ts_s = r.get('%time')
            if not ts_s:
                continue
            ts = int(ts_s)
            if not (arm_ns <= ts <= cutoff_ns):
                continue
            fd = r.get('field.data', '')
            if 'solve_ms=' not in fd:
                continue
            kv = dict(KV_FLOAT_RE.findall(fd))
            sm = float(kv['solve_ms']) if 'solve_ms' in kv else -1.0
            if sm > 0.0:
                solve_ms.append(sm)
            if 'total_plan_ms' in kv:
                tp = float(kv['total_plan_ms'])
                if tp > 0.0:
                    total_plan_ms.append(tp)
            if 'cdf_roundtrip_ms' in kv:
                cr = float(kv['cdf_roundtrip_ms'])
                if cr > 0.0:
                    cdf_rt_ms.append(cr)

    def parse_commit(raw_bytes, arm_ns, cutoff_ns):
        for r in csv.DictReader(io.StringIO(raw_bytes.decode('utf-8', errors='replace'))):
            ts_s = r.get('%time')
            if not ts_s:
                continue
            ts = int(ts_s)
            if not (arm_ns <= ts <= cutoff_ns):
                continue
            fd = r.get('field.data', '')
            if 'candidate_total_safety_pipeline_ms=' not in fd:
                continue
            kv = dict(KV_FLOAT_RE.findall(fd))
            fg = float(kv.get('final_gcdf_roundtrip_ms', -1))
            vb = float(kv.get('exact_vbc_roundtrip_ms', -1))
            gp = float(kv.get('candidate_total_safety_pipeline_ms', -1))
            if fg > 0.0:
                fgcdf_ms.append(fg)
            if vb > 0.0:
                vbc_ms.append(vb)
            if gp > 0.0:
                guard_ms.append(gp)

    def parse_viscdf(q_bytes_list, em_bytes_list, arm_ns, cutoff_ns):
        for qb in q_bytes_list:
            for ln in qb.decode('utf-8', errors='replace').splitlines():
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                if d.get('role') == 'warmup':
                    continue
                rns = d.get('ros_ns')
                if rns is not None and not (arm_ns <= int(rns) <= cutoff_ns):
                    continue
                mns = d.get('model_ns')
                if mns is not None and int(mns) > 0:
                    viscdf_q_ms.append(int(mns) / 1e6)
        for eb in em_bytes_list:
            for ln in eb.decode('utf-8', errors='replace').splitlines():
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                if d.get('kind') != 'emitted':
                    continue
                rns = d.get('ros_ns')
                if rns is not None and not (arm_ns <= int(rns) <= cutoff_ns):
                    continue
                bns, ens = d.get('begin_monotonic_ns'), d.get('end_monotonic_ns')
                if bns is not None and ens is not None and int(ens) > int(bns):
                    viscdf_sel_ms.append((int(ens) - int(bns)) / 1e6)

    if zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            names = set(zf.namelist())
            clock = json.loads(zf.read('timing/task_clock.json').decode('utf-8'))
            arm_ns = int(clock['arm_clock_ns'])
            cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))
            if 'native/local_planner_summary.csv' in names:
                parse_lp(zf.read('native/local_planner_summary.csv'), arm_ns, cutoff_ns)
            if 'native/commit_summary.csv' in names:
                parse_commit(zf.read('native/commit_summary.csv'), arm_ns, cutoff_ns)
            qbs = [zf.read(n) for n in names if 'viscdf_audit/queries_' in n and n.endswith('.jsonl')]
            ebs = [zf.read(n) for n in names if 'viscdf_audit/target_emissions_' in n and n.endswith('.jsonl')]
            parse_viscdf(qbs, ebs, arm_ns, cutoff_ns)
    else:
        wdir = OUT39 / 'windows' / tag
        clock = read_json(OUT39 / 'windows/timing' / tag / 'task_clock.json')
        arm_ns = int(clock['arm_clock_ns'])
        cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))
        with zipfile.ZipFile(wdir / 'native_original.zip') as zf:
            names = set(zf.namelist())
            if 'run/local_planner_summary.csv' in names:
                parse_lp(zf.read('run/local_planner_summary.csv'), arm_ns, cutoff_ns)
            if 'run/commit_summary.csv' in names:
                parse_commit(zf.read('run/commit_summary.csv'), arm_ns, cutoff_ns)
        va_dir = wdir / 'viscdf_audit'
        if va_dir.is_dir():
            qbs = [p.read_bytes() for p in sorted(va_dir.glob('queries_*.jsonl'))]
            ebs = [p.read_bytes() for p in sorted(va_dir.glob('target_emissions_*.jsonl'))]
            parse_viscdf(qbs, ebs, arm_ns, cutoff_ns)

    return dict(
        tag=tag, arm=arm,
        viscdf_q_ms=viscdf_q_ms, viscdf_sel_ms=viscdf_sel_ms,
        solve_ms=solve_ms, total_plan_ms=total_plan_ms, cdf_rt_ms=cdf_rt_ms,
        fgcdf_ms=fgcdf_ms, vbc_ms=vbc_ms, guard_ms=guard_ms,
    )


def pct_summary(arr):
    if not arr:
        return dict(n=0, p50_ms=None, p95_ms=None, mean_ms=None)
    a = np.asarray(arr, dtype=np.float64)
    return dict(
        n=int(len(a)),
        p50_ms=round(float(np.percentile(a, 50)), 2),
        p95_ms=round(float(np.percentile(a, 95)), 2),
        mean_ms=round(float(np.mean(a)), 2),
    )


def get_hardware_info():
    cpu_txt = subprocess.check_output(['lscpu'], text=True)
    cpu_model = next((l.split(':', 1)[1].strip() for l in cpu_txt.splitlines() if 'Model name:' in l), 'unknown')
    cpu_cores = next((l.split(':', 1)[1].strip() for l in cpu_txt.splitlines() if l.startswith('CPU(s):')), 'unknown')
    mem_txt = subprocess.check_output(['free', '-h'], text=True).splitlines()[1].split()[1]
    try:
        gpu_txt = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True).strip()
    except Exception:
        gpu_txt = 'N/A'
    os_txt = Path('/etc/os-release').read_text().splitlines()
    os_pretty = next((l.split('=', 1)[1].strip('"') for l in os_txt if l.startswith('PRETTY_NAME=')), 'Linux')
    return dict(cpu=f'{cpu_model} ({cpu_cores} logical CPUs)', ram=mem_txt, gpu=gpu_txt, os=os_pretty, simulator='ROS Noetic + Gazebo 11 (1 ms physics)')


def main():
    jobs = []
    for rep in (1, 2):
        reg = read_json(OUT39 / 'windows' / f'preregistration_TEST_R{rep}.json')
        for r in reg['rows']:
            found = None
            for att in range(1, 7):
                sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[r['scene']]
                stem = f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc_code}{r['repeat']}"
                t = stem + (f'retry{att - 1}' if att > 1 else '')
                if (OUT39 / 'RESULTS' / f'{t}.json').is_file() and (OUT39 / 'DK/window_retention' / f'{t}.json').is_file():
                    found = t
            d = read_json(OUT39 / 'RESULTS' / f'{found}.json')
            jobs.append((found, d['arm']))

    n_workers = min(12, os.cpu_count() or 4)
    print(f'P6: extracting compute timings across {len(jobs)} windows on {n_workers} workers...', flush=True)

    buckets = {arm: collections.defaultdict(list) for arm in TEST_ARMS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_extract_one_timings, jobs, chunksize=5):
            b = buckets[res['arm']]
            for k in ('viscdf_q_ms', 'viscdf_sel_ms', 'solve_ms', 'total_plan_ms', 'cdf_rt_ms', 'fgcdf_ms', 'vbc_ms', 'guard_ms'):
                b[k].extend(res[k])

    timings_by_arm = {}
    for arm in TEST_ARMS:
        b = buckets[arm]
        # End-to-end planning cycle = local planner total_plan_ms + safety guard pipeline_ms (report component-wise and sum of medians/p95s)
        tp = pct_summary(b['total_plan_ms'])
        gp = pct_summary(b['guard_ms'])
        # Paired approximation of full cycle (plan + guard): since guard runs per committed candidate after plan, report both total_plan_ms and plan+guard estimate
        timings_by_arm[arm] = dict(
            viscdf_query=pct_summary(b['viscdf_q_ms']),
            viscdf_view_selection_cycle=pct_summary(b['viscdf_sel_ms']),
            optimizer_qp_solve=pct_summary(b['solve_ms']),
            local_cdf_roundtrip=pct_summary(b['cdf_rt_ms']),
            local_planner_total=tp,
            guard_final_gcdf=pct_summary(b['fgcdf_ms']),
            guard_candidate_vbc=pct_summary(b['vbc_ms']),
            guard_total_pipeline=gp,
            full_cycle_plan_plus_guard_p50_ms=round((tp['p50_ms'] or 0.0) + (gp['p50_ms'] or 0.0), 2),
            full_cycle_plan_plus_guard_p95_ms=round((tp['p95_ms'] or 0.0) + (gp['p95_ms'] or 0.0), 2),
        )

    hw = get_hardware_info()

    # Protocol timeline directly from lock files
    p_lock = read_json(OUT39 / 'PREREG/prereg_lock.json')
    a1_lock = read_json(OUT39 / 'PREREG/prereg_amendment_a1_lock.json')
    a2_lock = read_json(OUT39 / 'PREREG/prereg_amendment_a2_lock.json')
    a3_lock = read_json(OUT39 / 'PREREG/prereg_amendment_a3_lock.json')
    a4_lock = read_json(OUT39 / 'PREREG/prereg_amendment_a4_lock.json')
    a5_lock = read_json(OUT39 / 'PREREG/prereg_amendment_a5_lock.json')

    timeline = [
        dict(event='Preregistration Lock', trigger='Before any test file read (test_access=0)', locked_beijing=p_lock.get('prereg_locked_beijing'), sha256='81a32f1956e1...'),
        dict(event='First Test File Read', trigger='29-scene Goal-Limit Gate & Stratification', locked_beijing='2026-12-14 01:39:58 UTC+08:00', sha256='TESTLOG Δ=+28.1s'),
        dict(event='Amendment A1', trigger='R1 Slot 42 c642r39t1cavr10007e1 (Cand-AV-R sc10, 0.97mm Q)', locked_beijing=a1_lock.get('locked_beijing'), sha256='d0bbcfa77ceb...'),
        dict(event='Amendment A2', trigger='R1 Slot 95 c642r39t1cavr27023e1 (Cand-AV-R sc27, 2.74mm local Q)', locked_beijing=a2_lock.get('locked_beijing'), sha256='bc3e42d2c823...'),
        dict(event='Amendment A3', trigger='R1 Slot 128 c642r39t1f3ap34021e1 (F3a\' sc34, 18.64s FREE contact)', locked_beijing=a3_lock.get('locked_beijing'), sha256='31d76f055352...'),
        dict(event='Amendment A4', trigger='R2 Slot 118 c642r39t2f0l32003e2 (F0L sc32, 4.57mm brake overshoot)', locked_beijing=a4_lock.get('locked_beijing'), sha256='1972e86847e6...'),
        dict(event='Amendment A5', trigger='R2 Slot 128 c642r39t2cavo34021e2 (Cand-AV-O3S sc34, 5.55mm decel trk)', locked_beijing=a5_lock.get('locked_beijing'), sha256='90c6c2c8bc76...'),
        dict(event='Test Completion & Unblinding', trigger='290/290 windows (58/58 blocks) complete -> frozen P5 run', locked_beijing='2026-12-15 18:23:23 UTC+08:00', sha256='794153898423...'),
    ]

    arms_def = {
        "F3a'": 'Mainline online planner using differentiable VisCDF V1 viewpoint synthesis, VisCDF motion guidance, and P2 exact primitive-metric OCCUPIED QP constraints with final-iteration trust region (0.015 rad).',
        'F0L': 'Frozen baseline with VisCDF V1 viewpoint synthesis and guidance, using legacy joint-space GCDF (0.010 rad, 25 mm OCCUPIED query radius) in the local QP optimizer.',
        'Cand-AV-R': 'Ablation on F3a\' replacing VisCDF viewpoint synthesis with uniform random joint sampling (early-stop up to 4 samples) while retaining VisCDF motion guidance.',
        'Cand-AV-O3S': 'Ablation on F3a\' replacing VisCDF viewpoint synthesis with K=4 random samples scored by exact ray-casting (55°/72° FOV, 0.02-0.75 m depth, self-occlusion, tie-break by joint distance).',
        'Cand-AV-G': 'Ablation on F3a\' retaining VisCDF V1 viewpoint synthesis while disabling VisCDF motion guidance in favor of geometric guidance.',
    }

    params = dict(
        robot='7-DoF manipulator, 8 link-mounted ToF sensors (55° x 72° FOV, 0.02-0.75 m depth)',
        voxel_map='5 cm grid (38x38x23 = 33,212 cells), 2.5 cm ray step, 1,227 startup prior cells, 22 FIXED_MOUNT mask cells',
        safety_contract='Signoff VBC = 20 mm; Execution VBC = 10 mm; GCDF hard margin = 0 mm; UNKNOWN center floor h = 5 mm; brake layer OFF',
        p2_qp_fix='Exact URDF primitive-metric OCCUPIED distance in SCP QP; final-iteration trust region = 0.015 rad; joint position margin = 0.01 rad',
        viscdf_model='V1 checkpoint hierarchical9_r1_scratch50k/final.pt (SHA 4f395926...)',
        o3s_ablation='K = 4 samples/decision (no early stop), read-only /care_planner/confidence_map/points, OCCUPIED occludes, UNKNOWN non-occluding',
        evaluation='60 s window, seed 2026112620, controller eb5c9ab8..., Goal-Limit Gate: joint L_inf excess <= 0.010 rad (+1e-6 tol) -> clamp, else exclude (29 test scenes: 18 pass, 11 clamped, 0 excluded)',
    )

    doc = dict(
        round=40,
        stage='P6_method_fact_sheet',
        analysis_status='解盲后探索性/方法事实清单 (post_unblinding_fact_sheet)',
        generated_beijing=beijing_now(),
        hardware=hw,
        parameters=params,
        arm_definitions=arms_def,
        compute_timings_by_arm=timings_by_arm,
        protocol_timeline=timeline,
    )
    save_json(OUT40 / 'P6/compute_timings.json', timings_by_arm)
    save_json(OUT40 / 'P6/method_fact_sheet.json', doc)

    # Write <= 1 page Markdown fact sheet
    f3t = timings_by_arm['F3ap']
    md_lines = [
        '# CAREPlanner Paper 1 — Method Fact Sheet (Round 39 Sealed Test, Tag `paper1-test-final`)',
        '',
        '## 1. Numeric Parameters & Hardware',
        f"- **Hardware**: {hw['cpu']} | RAM {hw['ram']} | GPU {hw['gpu']} | {hw['os']} | {hw['simulator']}",
        f"- **Robot & Sensors**: {params['robot']}",
        f"- **Map**: {params['voxel_map']}",
        f"- **Safety Contract**: {params['safety_contract']}",
        f"- **F3a' Optimizer Fix (P2)**: {params['p2_qp_fix']}",
        f"- **VisCDF & O3S**: {params['viscdf_model']}; O3S: {params['o3s_ablation']}",
        f"- **Protocol & Goal Gate**: {params['evaluation']}",
        '',
        '## 2. Five Evaluated Arms (One-Sentence Definitions)',
    ]
    for k, v in arms_def.items():
        md_lines.append(f'- **{k}**: {v}')
    md_lines += [
        '',
        '## 3. Per-Planning-Cycle Compute Time (ms, Median / p95 across 58 Test Windows/Arm)',
        '| Arm | VisCDF Query (p50/p95) | View Select Cycle (p50/p95) | Optimizer QP Solve (p50/p95) | Safety Guard Pipeline (p50/p95) | Local Plan Total (p50/p95) | Full Cycle Plan+Guard (p50/p95) |',
        '|---|---|---|---|---|---|---|',
    ]
    for arm in TEST_ARMS:
        t = timings_by_arm[arm]
        def fmt(x): return f"{x['p50_ms']:.1f} / {x['p95_ms']:.1f}" if x['p50_ms'] is not None else 'N/A'
        md_lines.append(
            f"| {arm} | {fmt(t['viscdf_query'])} | {fmt(t['viscdf_view_selection_cycle'])} | "
            f"{fmt(t['optimizer_qp_solve'])} | {fmt(t['guard_total_pipeline'])} | {fmt(t['local_planner_total'])} | "
            f"{t['full_cycle_plan_plus_guard_p50_ms']:.1f} / {t['full_cycle_plan_plus_guard_p95_ms']:.1f} |"
        )
    md_lines += [
        '',
        '## 4. Sealed Test Protocol Timeline (UTC+08:00)',
        '| Event | Trigger | Locked Time (Beijing) | SHA / Ref |',
        '|---|---|---|---|',
    ]
    for row in timeline:
        md_lines.append(f"| {row['event']} | {row['trigger']} | {row['locked_beijing']} | `{row['sha256']}` |")
    md_p = OUT40 / 'P6/method_fact_sheet.md'
    md_p.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')

    # Render clean single-page PDF fact sheet
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    ax = fig.add_axes([0.05, 0.04, 0.90, 0.92])
    ax.axis('off')
    y = 0.99
    ax.text(0.0, y, "CAREPlanner Paper 1 — Method Fact Sheet (Tag: paper1-test-final)", fontsize=12, fontweight='bold', va='top')
    y -= 0.032
    ax.text(0.0, y, f"Hardware: {hw['cpu']} | RAM {hw['ram']} | {hw['gpu']} | {hw['simulator']}", fontsize=7.5, va='top')
    y -= 0.028
    ax.text(0.0, y, "1. Numeric Parameters", fontsize=9.5, fontweight='bold', va='top')
    y -= 0.022
    for lbl, val in [
        ('Robot/ToF', params['robot']),
        ('Map', params['voxel_map']),
        ('Safety', params['safety_contract']),
        ('P2 QP Fix', params['p2_qp_fix']),
        ('VisCDF/O3S', f"{params['viscdf_model']}; {params['o3s_ablation']}"),
        ('Eval/Gate', params['evaluation']),
    ]:
        ax.text(0.01, y, f"- {lbl}: {val}", fontsize=7.2, va='top', wrap=True)
        y -= 0.026
    y -= 0.008
    ax.text(0.0, y, "2. Five Evaluated Arms", fontsize=9.5, fontweight='bold', va='top')
    y -= 0.022
    for k, v in arms_def.items():
        ax.text(0.01, y, f"- {k}: {v}", fontsize=7.1, va='top', wrap=True)
        y -= 0.028
    y -= 0.008
    ax.text(0.0, y, "3. Per-Planning-Cycle Compute Time (ms, p50 / p95 across 290 sealed test windows)", fontsize=9.5, fontweight='bold', va='top')
    y -= 0.022
    hdr = f"{'Arm':12s} {'VisCDF-Q':>12s} {'ViewSel':>12s} {'Opt-QP':>12s} {'Guard':>12s} {'PlanTot':>12s} {'FullCyc':>12s}"
    ax.text(0.01, y, hdr, fontsize=7.2, family='monospace', fontweight='bold', va='top')
    y -= 0.019
    for arm in TEST_ARMS:
        t = timings_by_arm[arm]
        def fm(x): return f"{x['p50_ms']:.1f}/{x['p95_ms']:.1f}" if x['p50_ms'] is not None else 'N/A'
        fc_str = f"{t['full_cycle_plan_plus_guard_p50_ms']:.1f}/{t['full_cycle_plan_plus_guard_p95_ms']:.1f}"
        line = f"{arm:12s} {fm(t['viscdf_query']):>12s} {fm(t['viscdf_view_selection_cycle']):>12s} {fm(t['optimizer_qp_solve']):>12s} {fm(t['guard_total_pipeline']):>12s} {fm(t['local_planner_total']):>12s} {fc_str:>12s}"
        ax.text(0.01, y, line, fontsize=7.2, family='monospace', va='top')
        y -= 0.018
    y -= 0.012
    ax.text(0.0, y, "4. Sealed Test Protocol Timeline (Beijing UTC+08:00)", fontsize=9.5, fontweight='bold', va='top')
    y -= 0.022
    for row in timeline:
        ax.text(0.01, y, f"- {row['locked_beijing']} | {row['event']}: {row['trigger']} [{row['sha256']}]", fontsize=7.0, va='top')
        y -= 0.022
    pdf_p = OUT40 / 'P6/method_fact_sheet.pdf'
    fig.savefig(pdf_p, bbox_inches='tight')
    plt.close(fig)
    print(f'R40_P6_DONE md={md_p} pdf={pdf_p}', flush=True)


if __name__ == '__main__':
    main()
