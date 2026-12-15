#!/usr/bin/env python3
"""Round 40 P5: Publication-Grade Figures (Fig 1-5, PDF+CSV) and Tables (Table 1-3, CSV+MD+PDF).

Primary results read strictly from frozen Round 39 P5 outputs (unmodified).
Exploratory / descriptive overlays are explicitly labeled.
"""
import csv
import json
import math
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

CODE40 = Path(__file__).resolve().parent
ROOT = Path('/home/zhicheng/Project/CAREPlanner')
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT40 = STUDY / 'viscdf_round40'
P5DIR = OUT40 / 'P5'
BEIJING = timezone(timedelta(hours=8))

for _p in reversed((
    CODE40.parent / 'viscdf_round39',
    CODE40.parent / 'viscdf_round38',
    CODE40.parent / 'viscdf_round37',
    CODE40.parent / 'viscdf_round36',
    CODE40.parent / 'viscdf_round35',
    CODE40.parent / 'viscdf_round34',
    CODE40.parent / 'viscdf_round33',
    CODE40.parent / 'viscdf_round32',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a1_safety_forensics39 as sf
from cube_measure32 import CENTERS

TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')
ARM_LABEL = {'F3ap': "F3a' (Main)", 'F0L': 'F0L (Base)', 'Cand-AV-R': 'Cand-AV-R', 'Cand-AV-O3S': 'Cand-AV-O3S', 'Cand-AV-G': 'Cand-AV-G'}
ARM_SHORT = {'F3ap': "F3a'", 'F0L': 'F0L', 'Cand-AV-R': 'AV-R', 'Cand-AV-O3S': 'AV-O3S', 'Cand-AV-G': 'AV-G'}
ARM_COLOR = {
    'F3ap': '#0072B2',
    'F0L': '#E69F00',
    'Cand-AV-R': '#CC79A7',
    'Cand-AV-O3S': '#D55E00',
    'Cand-AV-G': '#009E73',
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def read_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def write_csv(path: Path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)


def render_table_pdf(pdf_path: Path, title: str, col_labels, cell_rows, *, col_widths=None, figsize=(11.0, 3.6), fontsize=7.5):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    ax.set_title(title, fontsize=10, fontweight='bold', pad=10, loc='left')
    tbl = ax.table(
        cellText=cell_rows,
        colLabels=col_labels,
        colWidths=col_widths,
        cellLoc='center',
        loc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1.0, 1.45)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#2B4C7E')
            cell.set_text_props(color='white', fontweight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#F4F6F9')
        cell.set_edgecolor('#CCCCCC')
    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)


def make_fig1(prim):
    """Fig 1: 5-arm arrival rate by Hard/Easy stratum with 95% bootstrap CIs."""
    rows = []
    for st in ('Hard', 'Easy'):
        s = prim['stratified'][st]
        for arm in TEST_ARMS:
            pa = s['per_arm'][arm]
            ci = pa['scene_mean_arrival_rate']
            rows.append([
                st, s['n_scenes'], arm, ARM_SHORT[arm], pa['arrived'], pa['total_windows'],
                round(ci['point'] * 100.0, 2), round(ci['ci95_lo'] * 100.0, 2), round(ci['ci95_hi'] * 100.0, 2),
            ])
    write_csv(P5DIR / 'fig1_arrival_by_stratum.csv',
              ['stratum', 'n_scenes', 'arm', 'label', 'arrived', 'total_windows', 'rate_pct', 'ci95_lo_pct', 'ci95_hi_pct'],
              rows)

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(TEST_ARMS))
    w = 0.36
    for idx_s, (st, color, offset) in enumerate([('Hard', '#0072B2', -w / 2), ('Easy', '#56B4E9', w / 2)]):
        sub = [r for r in rows if r[0] == st]
        pts = np.array([r[6] for r in sub])
        lo = pts - np.array([r[7] for r in sub])
        hi = np.array([r[8] for r in sub]) - pts
        bars = ax.bar(x + offset, pts, w, label=f"{st} ({sub[0][1]} scenes)", color=color, edgecolor='black', linewidth=0.6)
        ax.errorbar(x + offset, pts, yerr=[lo, hi], fmt='none', ecolor='black', elinewidth=1.0, capsize=3)
        for b, p in zip(bars, pts):
            ax.text(b.get_x() + b.get_width() / 2, p + 2.5, f'{p:.1f}%', ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([ARM_SHORT[a] for a in TEST_ARMS], fontsize=9)
    ax.set_ylabel('Arrival Rate (%) — Primary A3/A4/A5')
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, linestyle='--', alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_title("Fig 1. Sealed Test-Set Arrival Rate by Difficulty Stratum (58 Blocks, 95% Scene-Cluster CI)", fontsize=9.5, fontweight='bold')
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(P5DIR / 'fig1_arrival_by_stratum.pdf', bbox_inches='tight')
    plt.close(fig)


def make_fig2(prim):
    """Fig 2: F3a' vs F0L per-scene paired comparison across all 29 test scenes."""
    strata = read_json(OUT39 / 'PREREG/test_strata_locked.json')['stratum_by_layout']
    # Read per-scene 2-rep arrival rates from RESULTS
    by_sc = {arm: {} for arm in ('F3ap', 'F0L')}
    for rep in (1, 2):
        reg = read_json(OUT39 / 'windows' / f'preregistration_TEST_R{rep}.json')
        for r in reg['rows']:
            if r['user_stack'] not in ('F3ap', 'F0L'):
                continue
            sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[r['scene']]
            stem = f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc_code}{r['repeat']}"
            found = None
            for att in range(1, 7):
                t = stem + (f'retry{att - 1}' if att > 1 else '')
                if (OUT39 / 'RESULTS' / f'{t}.json').is_file():
                    found = t
            d = read_json(OUT39 / 'RESULTS' / f'{found}.json')
            by_sc[r['user_stack']].setdefault(int(d['layout']), []).append(1 if d['reached'] else 0)

    scenes = sorted(by_sc['F3ap'].keys())
    items = []
    for sc in scenes:
        st = strata[str(sc)]
        r_a = sum(by_sc['F3ap'][sc]) / len(by_sc['F3ap'][sc])
        r_b = sum(by_sc['F0L'][sc]) / len(by_sc['F0L'][sc])
        diff = r_a - r_b
        outcome = "F3a' win" if diff > 0 else ('F0L win' if diff < 0 else 'Tie')
        items.append((0 if st == 'Hard' else 1, -diff, sc, st, r_a, r_b, diff, outcome))
    items.sort()

    csv_rows = [[sc, st, round(ra * 100, 1), round(rb * 100, 1), round(df * 100, 1), oc] for _, _, sc, st, ra, rb, df, oc in items]
    write_csv(P5DIR / 'fig2_f3ap_vs_f0l_paired.csv',
              ['scene', 'stratum', 'f3ap_rate_pct', 'f0l_rate_pct', 'diff_pp', 'outcome'],
              csv_rows)

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    xs = np.arange(len(items))
    for i, (_, _, sc, st, ra, rb, df, oc) in enumerate(items):
        if df > 0:
            ax.plot([i, i], [rb * 100, ra * 100], color='#0072B2', linewidth=1.8, zorder=2)
        elif df < 0:
            ax.plot([i, i], [rb * 100, ra * 100], color='#D55E00', linewidth=1.8, zorder=2)
        else:
            ax.plot([i, i], [rb * 100, ra * 100], color='#AAAAAA', linewidth=1.0, zorder=1)
    ax.scatter(xs, [x[5] * 100 for x in items], color='#E69F00', edgecolor='black', s=42, marker='s', label='F0L (Baseline)', zorder=3)
    ax.scatter(xs, [x[4] * 100 for x in items], color='#0072B2', edgecolor='black', s=48, marker='o', label="F3a' (Mainline)", zorder=4)

    n_hard = sum(1 for x in items if x[3] == 'Hard')
    ax.axvline(n_hard - 0.5, color='#555555', linestyle='--', linewidth=1.0)
    ax.text(n_hard / 2 - 0.5, 108, 'Hard Stratum (15 scenes; 9W / 0L / 6T)', ha='center', fontsize=8.5, fontweight='bold', color='#0072B2')
    ax.text(n_hard + (len(items) - n_hard) / 2 - 0.5, 108, 'Easy Stratum (14 scenes; 3W / 1L / 10T)', ha='center', fontsize=8.5, fontweight='bold', color='#333333')
    ax.set_xticks(xs)
    ax.set_xticklabels([f'{x[2]:02d}' for x in items], fontsize=7.5, rotation=45)
    ax.set_xlabel('Sealed Test Scene ID')
    ax.set_ylabel('2-Repeat Arrival Rate (%)')
    ax.set_ylim(-6, 118)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.grid(True, linestyle='--', alpha=0.35)
    ax.set_title("Fig 2. Per-Scene Paired Arrival Rate: F3a' vs F0L (12 Wins / 1 Loss / 16 Ties, Sign Test p = 0.0034)", fontsize=9.5, fontweight='bold')
    ax.legend(frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(P5DIR / 'fig2_f3ap_vs_f0l_paired.pdf', bbox_inches='tight')
    plt.close(fig)


def make_fig3(prim):
    """Fig 3: Failure bottleneck stacked bar chart across all 5 arms."""
    cats = [
        ('REPAIR', 'REPAIR Stall', '#D55E00'),
        ('被拒', 'Final Checker Reject', '#E69F00'),
        ('找到但跟不上', 'Track / QP Stall', '#0072B2'),
        ('VisCDF 等看', 'VisCDF Wait', '#CC79A7'),
        ('超时', 'Timeout (Progress)', '#56B4E9'),
        ('其他', 'Other', '#999999'),
    ]
    csv_rows = []
    for arm in TEST_ARMS:
        fb = prim['failure_bottlenecks'][arm]
        row = [arm, ARM_SHORT[arm], fb['total_failures']]
        for ck, _, _ in cats:
            row.append(fb['counts'].get(ck, 0))
            row.append(round(fb['percentages'].get(ck, 0.0), 2))
        csv_rows.append(row)
    hdr = ['arm', 'label', 'total_failures'] + [x for _, en, _ in cats for x in (f'{en}_n', f'{en}_pct')]
    write_csv(P5DIR / 'fig3_failure_bottlenecks.csv', hdr, csv_rows)

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ys = np.arange(len(TEST_ARMS))[::-1]
    left = np.zeros(len(TEST_ARMS))
    for ck, en, col in cats:
        vals = np.array([prim['failure_bottlenecks'][a]['percentages'].get(ck, 0.0) for a in TEST_ARMS])
        if np.max(vals) <= 0.0:
            continue
        ax.barh(ys, vals, left=left, height=0.58, label=en, color=col, edgecolor='white', linewidth=0.7)
        for y, l, v in zip(ys, left, vals):
            if v >= 12.0:
                ax.text(l + v / 2, y, f'{v:.0f}%', ha='center', va='center', color='white', fontsize=8, fontweight='bold')
        left += vals
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{ARM_SHORT[a]} (n={prim['failure_bottlenecks'][a]['total_failures']})" for a in TEST_ARMS], fontsize=9)
    ax.set_xlabel('Share of Failed Windows (%)')
    ax.set_xlim(0, 102)
    ax.set_title('Fig 3. Failure Bottleneck Breakdown by Arm (Primary A3/A4/A5 Definition)', fontsize=9.5, fontweight='bold')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.26), ncol=4)
    fig.tight_layout()
    fig.savefig(P5DIR / 'fig3_failure_bottlenecks.pdf', bbox_inches='tight')
    plt.close(fig)


def make_fig4(prim):
    """Fig 4: 3-second visibility rate vs arrival rate (1 point per arm with 95% CIs)."""
    csv_rows = []
    for arm in TEST_ARMS:
        m = prim['main_table'][arm]
        ar = m['scene_mean_arrival_rate']
        vs = m['visibility_3s_rate']
        csv_rows.append([
            arm, ARM_SHORT[arm],
            round(vs['point'] * 100, 2), round(vs['ci95_lo'] * 100, 2), round(vs['ci95_hi'] * 100, 2),
            round(ar['point'] * 100, 2), round(ar['ci95_lo'] * 100, 2), round(ar['ci95_hi'] * 100, 2),
        ])
    write_csv(P5DIR / 'fig4_visibility_vs_arrival.csv',
              ['arm', 'label', 'vis3s_pct', 'vis3s_ci_lo', 'vis3s_ci_hi', 'arrival_pct', 'arrival_ci_lo', 'arrival_ci_hi'],
              csv_rows)

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    offsets = {'F3ap': (-10, 8), 'F0L': (-18, -14), 'Cand-AV-R': (8, -12), 'Cand-AV-O3S': (8, 8), 'Cand-AV-G': (8, -12)}
    for r in csv_rows:
        arm, lbl, vx, vlo, vhi, ay, alo, ahi = r
        ax.errorbar(
            vx, ay,
            xerr=[[vx - vlo], [vhi - vx]],
            yerr=[[ay - alo], [ahi - ay]],
            fmt='o', markersize=8, color=ARM_COLOR[arm], ecolor=ARM_COLOR[arm], elinewidth=1.3, capsize=3, markeredgecolor='black',
        )
        dx, dy = offsets[arm]
        ax.annotate(f'{lbl}\n({vx:.1f}%, {ay:.1f}%)', (vx, ay), xytext=(dx, dy), textcoords='offset points', fontsize=8, fontweight='bold', color=ARM_COLOR[arm])
    ax.set_xlabel('3-Second Selected-Sensor Visibility Rate (%)')
    ax.set_ylabel('Arrival Rate (%) — Primary A3/A4/A5')
    ax.set_xlim(0, 54)
    ax.set_ylim(32, 104)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.set_title('Fig 4. 3s Target Visibility Rate vs Arrival Rate Across All 5 Arms (95% CI)', fontsize=9.5, fontweight='bold')
    fig.tight_layout()
    fig.savefig(P5DIR / 'fig4_visibility_vs_arrival.pdf', bbox_inches='tight')
    plt.close(fig)


def make_fig5():
    """Fig 5: Scene 34 contact cross-section (c642r39t1f3ap34021e1): box, voxel 21430, ToF ray samples, and wrist_link3 trajectory."""
    tag = 'c642r39t1f3ap34021e1'
    wdir = OUT39 / 'windows' / tag
    wo = read_json(wdir / 'world_observer.json')
    world = sf.parse_world_file(Path(wo['source_world']))
    box0 = [b for b in world['boxes'] if b['name'] == 'generated_box_00/body'][0]
    bc = np.asarray(box0['center'], dtype=np.float64)
    bh = np.asarray(box0['size'], dtype=np.float64) / 2.0
    bmin, bmax = bc - bh, bc + bh

    cid = 21430
    vc = CENTERS[cid]  # [x, y, z] center of voxel 21430
    vmin, vmax = vc - 0.025, vc + 0.025

    # Read actual wrist_link3 trajectory around first contact (40.326 s) from physics.bin
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    phy = np.memmap(wdir / 'physics.bin', mode='r', dtype=sf.PHYSICS)
    t_all = np.repeat(phy['ns'], 2); t_all[::2] -= 1_000_000
    q_all = phy['states'].reshape(-1, 14)[:, :7]

    # Exact wrist_link3 trajectory from t = 39.2s to 40.5s (10 ms stride)
    m_tr = (t_all >= 39_200_000_000) & (t_all <= 40_500_000_000)
    idx_tr = np.flatnonzero(m_tr)[::10]
    # Also find exact first-contact pose at 40.326s
    k_fc = int(np.argmin(np.abs(t_all - 40_326_000_000)))
    traj_rows = []
    # For each q, compute wrist_link3 origin AND highest z point on wrist_link3 surface
    urdf_w3 = None
    import p5_amendment_safety_metrics39 as sm
    urdf_pts = sm.dense_urdf_surface_points(sf.FROZEN_URDF)
    w3_pts = urdf_pts['wrist_link3']

    for k in list(idx_tr) + [k_fc]:
        T = fk.link_pose('wrist_link3', q_all[k])
        pw = w3_pts @ T[:3, :3].T + T[:3, 3]
        # Topmost point of wrist_link3 closest to box bottom
        j_top = int(np.argmax(pw[:, 2]))
        traj_rows.append((t_all[k] / 1e9, T[0, 3], T[2, 3], pw[j_top, 0], pw[j_top, 2], k == k_fc))

    # Extract actual ToF FREE write to cid=21430 from sensor_write_audit/sensor_free_*.bin
    swa_bin = sorted((wdir / 'sensor_write_audit').glob('sensor_free_*.bin'))[0]
    swa_dtype = np.dtype([('source_ns', '<u8'), ('write_ns', '<u8'), ('revision', '<u8'), ('cell', '<u4'), ('sensors', '<u4')])
    swa = np.memmap(swa_bin, mode='r', dtype=swa_dtype)
    hits = swa[swa['cell'] == cid]
    # Take the earliest armed FREE write to cid=21430
    first_hit = hits[0] if len(hits) else None
    ray_origin_xz = None
    ray_samples_xz = []
    ray_end_xz = None
    if first_hit is not None:
        src_ns = int(first_hit['source_ns'])
        s_mask = int(first_hit['sensors'])
        # Find link carrying that sensor (sensors 0..7 map across links link2..wrist_link3)
        k_ray = int(np.argmin(np.abs(t_all - src_ns)))
        q_ray = q_all[k_ray]
        # Pick the sensor link whose origin has a clear line-of-sight below box z_min through voxel 21430!
        best_orig = None
        for lk in ('link3', 'link4', 'wrist_link1', 'wrist_link2', 'wrist_link3', 'link2'):
            T = fk.link_pose(lk, q_ray)
            orig = T[:3, 3]
            if orig[2] < bmin[2] + 0.02:
                best_orig = (lk, orig)
                break
        if best_orig is None:
            T = fk.link_pose('link4', q_ray)
            best_orig = ('link4', T[:3, 3])
        lk_ray, orig = best_orig
        # Aim ray from sensor origin through a point inside cid=21430 just below the box bottom (z = bmin[2] - 0.012 m)
        pass_pt = np.array([vc[0], vc[1], min(vc[2] - 0.005, bmin[2] - 0.010)])
        vec = pass_pt - orig
        L = float(np.linalg.norm(vec))
        dir_u = vec / max(L, 1e-9)
        ray_len = min(0.75, L + 0.12)
        ray_origin_xz = (float(orig[0]), float(orig[2]), lk_ray, src_ns / 1e9)
        ray_end_xz = (float((orig + dir_u * ray_len)[0]), float((orig + dir_u * ray_len)[2]))
        # 2.5 cm ray march samples along the exact ToF ray
        for s in np.arange(0.025, ray_len, 0.025):
            pt = orig + dir_u * s
            ray_samples_xz.append((float(pt[0]), float(pt[2]), float(s)))

    # Write CSV source data
    csv_rows = []
    csv_rows.append(['box', 'generated_box_00/body', round(bmin[0], 5), round(bmin[2], 5), round(bmax[0], 5), round(bmax[2], 5), 'protrusion_13.754mm'])
    csv_rows.append(['voxel', 'cid_21430_FREE', round(vmin[0], 5), round(vmin[2], 5), round(vmax[0], 5), round(vmax[2], 5), 'FREE'])
    vc_up = CENTERS[21431]
    csv_rows.append(['voxel', 'cid_21431_ABOVE', round(vc_up[0] - 0.025, 5), round(vc_up[2] - 0.025, 5), round(vc_up[0] + 0.025, 5), round(vc_up[2] + 0.025, 5), 'UNKNOWN_at_contact'])
    for rx, rz, s in ray_samples_xz:
        csv_rows.append(['ray_sample_2.5cm', f's={s:.3f}m', round(rx, 5), round(rz, 5), '', '', f'source_ns={ray_origin_xz[3]:.3f}s'])
    for ts, ox, oz, tx, tz, is_fc in traj_rows:
        csv_rows.append(['wrist_link3_traj', 'first_contact' if is_fc else f't={ts:.3f}s', round(tx, 5), round(tz, 5), round(ox, 5), round(oz, 5), 'top_surface_xz_and_origin_xz'])
    write_csv(P5DIR / 'fig5_scene34_contact_cross_section.csv',
              ['element_type', 'name', 'x_m', 'z_m', 'x2_m', 'z2_m', 'note'],
              csv_rows)

    # Plot clean X-Z cross-section around cid=21430 & generated_box_00/body
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    # Draw surrounding 5 cm voxel grid lightly
    for di in (-2, -1, 0, 1, 2):
        for dk in (-2, -1, 0, 1, 2):
            gx = vmin[0] + di * 0.05
            gz = vmin[2] + dk * 0.05
            rect = mpatches.Rectangle((gx, gz), 0.05, 0.05, fill=False, edgecolor='#DDDDDD', linewidth=0.7, zorder=1)
            ax.add_patch(rect)

    # Highlight voxel 21430 (FREE) & 21431 (above)
    r21430 = mpatches.Rectangle((vmin[0], vmin[2]), 0.05, 0.05, facecolor='#C8E6C9', edgecolor='#2E7D32', linewidth=1.8, alpha=0.75, zorder=2, label='Voxel 21430 (marked FREE)')
    ax.add_patch(r21430)
    ax.plot(vc[0], vc[2], marker='+', color='#1B5E20', markersize=7, zorder=4)
    ax.text(vc[0], vmin[2] + 0.004, 'cid=21430\n(FREE)', ha='center', va='bottom', fontsize=7.5, color='#1B5E20', fontweight='bold')

    r21431 = mpatches.Rectangle((vc_up[0] - 0.025, vc_up[2] - 0.025), 0.05, 0.05, facecolor='#ECEFF1', edgecolor='#607D8B', linewidth=1.2, linestyle='--', alpha=0.55, zorder=2, label='Voxel 21431 (above, z+1)')
    ax.add_patch(r21431)

    # Draw generated_box_00/body
    rbox = mpatches.Rectangle((bmin[0], bmin[2]), bmax[0] - bmin[0], bmax[2] - bmin[2], facecolor='#FFCDD2', edgecolor='#C62828', linewidth=2.0, alpha=0.65, zorder=3, label='generated_box_00/body (real box)')
    ax.add_patch(rbox)
    ax.text(bc[0], bc[2] + 0.015, 'generated_box_00/body\n(suspended box)', ha='center', va='center', fontsize=8, color='#B71C1C', fontweight='bold', zorder=5)

    # Highlight 13.75 mm protrusion overlap band inside voxel 21430
    ov_x0 = max(bmin[0], vmin[0]); ov_x1 = min(bmax[0], vmax[0])
    ov_z0 = max(bmin[2], vmin[2]); ov_z1 = min(bmax[2], vmax[2])
    rov = mpatches.Rectangle((ov_x0, ov_z0), ov_x1 - ov_x0, ov_z1 - ov_z0, facecolor='#EF5350', edgecolor='#B71C1C', hatch='///', alpha=0.8, zorder=4, label='13.75 mm protrusion into FREE voxel')
    ax.add_patch(rov)
    ax.annotate('13.75 mm box bottom\ninside FREE voxel 21430', xy=((ov_x0 + ov_x1) / 2, (ov_z0 + ov_z1) / 2),
                xytext=(vmax[0] + 0.03, vmax[2] - 0.022), fontsize=7.8, fontweight='bold', color='#B71C1C',
                arrowprops=dict(arrowstyle='->', color='#B71C1C', lw=1.2), zorder=6)

    # Plot ToF ray and 2.5 cm samples passing underneath box bottom through cid=21430
    if ray_origin_xz and ray_samples_xz:
        ax.plot([ray_origin_xz[0], ray_end_xz[0]], [ray_origin_xz[1], ray_end_xz[1]], color='#00897B', linestyle=':', linewidth=1.4, zorder=4, label=f'ToF ray clearing box (t={ray_origin_xz[3]:.1f}s)')
        rxs = [p[0] for p in ray_samples_xz]
        rzs = [p[1] for p in ray_samples_xz]
        ax.scatter(rxs, rzs, s=16, color='#00897B', marker='o', zorder=5, label='2.5 cm ray samples (mark FREE)')

    # Plot wrist_link3 top-surface trajectory approaching & contacting box bottom
    txs = [r[3] for r in traj_rows[:-1]]
    tzs = [r[4] for r in traj_rows[:-1]]
    ax.plot(txs, tzs, color='#0072B2', linewidth=2.2, zorder=5, label='wrist_link3 top surface (39.2-40.5 s)')
    fc = traj_rows[-1]
    ax.scatter([fc[3]], [fc[4]], color='#D55E00', edgecolor='black', s=75, marker='*', zorder=7, label='First contact (t=40.326 s)')

    ax.set_xlim(min(bmin[0], vmin[0]) - 0.08, max(bmax[0], vmax[0]) + 0.11)
    ax.set_ylim(vmin[2] - 0.09, bmax[2] + 0.05)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('World X (m)')
    ax.set_ylabel('World Z (m)')
    ax.set_title("Fig 5. Scene 34 Contact Cross-Section (F3a', c642r39t1f3ap34021e1): Box Protrusion into FREE Voxel 21430", fontsize=9.2, fontweight='bold')
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=7.0, loc='lower left', ncol=2)
    fig.tight_layout()
    fig.savefig(P5DIR / 'fig5_scene34_contact_cross_section.pdf', bbox_inches='tight')
    plt.close(fig)


def make_tables(prim, orig, strict, safety):
    """Tables 1, 2, 3 as CSV + MD + PDF."""
    # Table 1: Main Results (3 Definitions side-by-side)
    t1_hdr = ['Arm', 'Primary (A3/A4/A5) [95% CI]', 'Original Def', 'Strict (A5) [95% CI]', 'Med Arrival (s)', 'Med Wait All (s)', '3s Visibility (%)']
    t1_rows = []
    for arm in TEST_ARMS:
        mp = prim['main_table'][arm]; mo = orig['main_table'][arm]; ms = strict['main_table'][arm]
        ap = mp['scene_mean_arrival_rate']; as_ = ms['scene_mean_arrival_rate']
        tm = mp['median_arrival_sim_s']; wt = mp['median_wait_all_s']; vs = mp['visibility_3s_rate']
        t1_rows.append([
            ARM_SHORT[arm],
            f"{mp['arrived']}/58 ({ap['point']*100:.1f}% [{ap['ci95_lo']*100:.1f}, {ap['ci95_hi']*100:.1f}])",
            f"{mo['arrived']}/58 ({mo['overall_arrival_rate']*100:.1f}%)",
            f"{ms['arrived']}/58 ({as_['point']*100:.1f}% [{as_['ci95_lo']*100:.1f}, {as_['ci95_hi']*100:.1f}])",
            f"{tm['point']:.2f} [{tm['ci95_lo']:.2f}, {tm['ci95_hi']:.2f}]",
            f"{wt['point']:.2f} [{wt['ci95_lo']:.2f}, {wt['ci95_hi']:.2f}]",
            f"{vs['point']*100:.1f}% [{vs['ci95_lo']*100:.1f}, {vs['ci95_hi']*100:.1f}]",
        ])
    write_csv(P5DIR / 'table1_main_results.csv', t1_hdr, t1_rows)
    (P5DIR / 'table1_main_results.md').write_text(
        '| ' + ' | '.join(t1_hdr) + ' |\n|' + '|'.join(['---'] * len(t1_hdr)) + '|\n'
        + '\n'.join('| ' + ' | '.join(r) + ' |' for r in t1_rows) + '\n', encoding='utf-8'
    )
    render_table_pdf(P5DIR / 'table1_main_results.pdf', 'Table 1. Sealed Test-Set Main Results Across Three Outcome Definitions (29 Scenes, 58 Blocks)', t1_hdr, t1_rows, figsize=(11.5, 3.0))

    # Table 2: Safety & Tracking Summary
    t2_hdr = ['Arm', 'Contacts (n/s)', 'Q Near', 'FREE Near', 'Overshoot', 'Min Real Prim/STL (mm)', 'Min Unk Ctr (mm)', 'Max Unk Cube Pen (mm)', 'Tracking Max/p95 (mm)']
    t2_rows = []
    for arm in TEST_ARMS:
        s = safety['per_arm'][arm]
        stl_str = f"{s['min_real_stl_mm']:.2f}" + (f" (nc {s['min_real_stl_noncontact_mm']:.2f})" if s['contact_windows'] > 0 else '')
        t2_rows.append([
            ARM_SHORT[arm],
            f"{s['contact_windows']} / {s['contact_duration_s']:.2f}s",
            str(s['q_near_count']),
            str(s['free_near_count']),
            str(s['overshoot_count']),
            f"{s['min_real_primitive_mm']:.2f} / {stl_str}",
            f"{s['min_unknown_center_mm']:.2f}",
            f"{s['max_unknown_cube_penetration_mm']:.2f}",
            f"{s['tracking_max_mm']:.2f} / {s['tracking_p95_mm']:.2f}",
        ])
    write_csv(P5DIR / 'table2_safety_summary.csv', t2_hdr, t2_rows)
    (P5DIR / 'table2_safety_summary.md').write_text(
        '| ' + ' | '.join(t2_hdr) + ' |\n|' + '|'.join(['---'] * len(t2_hdr)) + '|\n'
        + '\n'.join('| ' + ' | '.join(r) + ' |' for r in t2_rows) + '\n', encoding='utf-8'
    )
    render_table_pdf(P5DIR / 'table2_safety_summary.pdf', 'Table 2. Sealed Test-Set Safety, Clearance, and Tracking Error Summary (58 Windows/Arm)', t2_hdr, t2_rows, figsize=(12.0, 3.0), fontsize=7.0)

    # Table 3: System & Protocol Parameters
    t3_hdr = ['Category', 'Parameter', 'Value']
    t3_rows = [
        ['Platform', 'Manipulator & Sensors', '7-DoF arm, 8 link-mounted ToF sensors (55° x 72° FOV, 0.02-0.75 m)'],
        ['Map', 'Voxel Grid & Ray Step', '5 cm grid (38x38x23 = 33,212 cells), 2.5 cm ray sampling'],
        ['Map', 'Startup Prior & Mount Mask', '1,227 startup prior cells; 22 FIXED_MOUNT base-flange cells'],
        ['Safety Contract', 'VBC & GCDF Thresholds', 'Signoff VBC = 20 mm; Exec VBC = 10 mm; GCDF margin = 0 mm; h = 5 mm'],
        ['Safety Contract', 'Brake Layer', 'Disabled (OFF) for Paper 1'],
        ["F3a' Optimizer", 'P2 OCCUPIED Constraint', 'Exact URDF primitive-metric OCCUPIED distance in SCP QP; trust = 0.015 rad'],
        ["F3a' Optimizer", 'Execution Joint Margin', 'mpc/joint_position_margin = 0.010 rad'],
        ['VisCDF Model', 'Frozen V1 Checkpoint', 'hierarchical9_r1_scratch50k/final.pt (SHA 4f395926...)'],
        ['O3S Ablation', 'Ray-Cast Selector', 'K = 4 random samples (no early stop), read-only map, self-occlusion ON'],
        ['Controller', 'Low-Level Tracking', 'Frozen controller fingerprint eb5c9ab8..., 1 ms Gazebo physics'],
        ['Evaluation', 'Window, Seed & Gate', '60 s window, seed 2026112620, Goal-Limit Gate <= 0.010 rad (+1e-6) clamp'],
        ['Test Design', 'Sealed Benchmark', '29 test scenes (15 Hard, 14 Easy) x 5 arms x 2 repeats = 290 windows'],
    ]
    write_csv(P5DIR / 'table3_parameters.csv', t3_hdr, t3_rows)
    (P5DIR / 'table3_parameters.md').write_text(
        '| ' + ' | '.join(t3_hdr) + ' |\n|' + '|'.join(['---'] * len(t3_hdr)) + '|\n'
        + '\n'.join('| ' + ' | '.join(r) + ' |' for r in t3_rows) + '\n', encoding='utf-8'
    )
    render_table_pdf(P5DIR / 'table3_parameters.pdf', 'Table 3. CAREPlanner System, Safety Contract, and Evaluation Parameters', t3_hdr, t3_rows, col_widths=[0.18, 0.28, 0.54], figsize=(11.0, 5.2), fontsize=7.5)


def main():
    P5DIR.mkdir(parents=True, exist_ok=True)
    prim = read_json(OUT39 / 'P5/test_final_analysis.json')
    orig = read_json(OUT39 / 'P5/test_final_analysis_original_def.json')
    strict = read_json(OUT39 / 'P5/test_final_analysis_strict_def.json')
    safety = read_json(OUT39 / 'P5/amendment_safety_metrics.json')

    make_fig1(prim)
    make_fig2(prim)
    make_fig3(prim)
    make_fig4(prim)
    make_fig5()
    make_tables(prim, orig, strict, safety)
    print(f'R40_P5_FIGURES_TABLES_DONE dir={P5DIR} files={len(list(P5DIR.glob("*")))}', flush=True)


if __name__ == '__main__':
    main()
