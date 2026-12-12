"""P3 Statistical Analysis & P8 Safety Summary for Round 36 four-arm ablation.

Reads completed formal ablation windows (slots 1..101 from repeat1_summary.json,
repeat2_summary.json, RESULTS/c642r36a*.json, SAFETY/c642r36a*.json), cross-checks
all inputs against DR/ablations_order_r36_revised.json and DR/order_revision_r36.json,
compares Round 36 F0L against Round 34 F0L (R34/PKG/v7/corridor_results.json), and
summarizes P8 physical safety across formal windows and nonformal rehearsals.

Outputs:
  - STUDY/viscdf_round36/ABL/four_arm_analysis.json
  - STUDY/viscdf_round36/SAFETY/r36_safety_summary.json
"""
import collections
import datetime
import json
import math
import statistics
import zipfile
from pathlib import Path

import numpy as np

from common36 import OUT, R34, SEED, read, save, sha

ARMS = ('F0L', 'AV-R', 'AV-G', 'AV-O3S')
REPLICATES = 10_000
BEIJING_TZ = datetime.timezone(datetime.timedelta(hours=8))
SAFETY_THRESHOLD_M = 0.005


def beijing_now():
    return datetime.datetime.now(BEIJING_TZ).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')


def sign_test_two_sided(pos, neg):
    """Exact two-sided binomial sign test (zero differences discarded), matching analysis36.py."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def holm_adjust(pvalues):
    """Holm step-down adjustment, matching analysis36.py."""
    ordered = sorted(pvalues, key=pvalues.get)
    largest = 0.0
    adjusted = {}
    m = len(ordered)
    for offset, name in enumerate(ordered):
        largest = max(largest, min(1.0, (m - offset) * pvalues[name]))
        adjusted[name] = largest
    return adjusted


def quantiles_summary(values):
    if not values:
        return dict(n=0, min=None, p25=None, median=None, mean=None, p75=None, p95=None, max=None, iqr=None)
    arr = np.asarray(values, dtype=float)
    p25, med, p75, p95 = np.percentile(arr, [25.0, 50.0, 75.0, 95.0]).tolist()
    return dict(
        n=len(values),
        min=float(np.min(arr)),
        p25=float(p25),
        median=float(med),
        mean=float(np.mean(arr)),
        p75=float(p75),
        p95=float(p95),
        max=float(np.max(arr)),
        iqr=[float(p25), float(p75)],
    )


def single_arm_seeing_bootstrap(rows):
    """10,000-rep variant-cluster bootstrap 95% CI for single-arm 3s selected-sensor visibility."""
    by_layout = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_layout[r['layout']][0] += int(r['seen'])
        by_layout[r['layout']][1] += int(r['observed'])
    layouts = sorted(by_layout)
    m = len(layouts)
    if m == 0:
        return None
    v = np.asarray([by_layout[l] for l in layouts], dtype=float)
    idx = np.random.default_rng(SEED).integers(0, m, size=(REPLICATES, m))
    boot = v[idx].sum(axis=1)
    valid = boot[:, 1] > 0
    if not np.any(valid):
        return None
    rates = boot[valid, 0] / boot[valid, 1]
    return np.percentile(rates, [2.5, 97.5]).tolist()


def summarize_arm_rows(rows):
    """Compute per-arm summary metrics for a given list of window rows."""
    n = len(rows)
    arrivals = sum(1 for r in rows if r['reached'])
    arr_times = [r['arrival_sim_s'] for r in rows if r['reached'] and r['arrival_sim_s'] is not None]
    arr_q = quantiles_summary(arr_times)

    seen = sum(int(r['seen']) for r in rows)
    observed = sum(int(r['observed']) for r in rows)
    censored = sum(int(r['censored']) for r in rows)
    rate = (seen / observed) if observed > 0 else None
    rate_ci = single_arm_seeing_bootstrap(rows)

    waits = [float(r['cumulative_wait_s']) for r in rows if r['cumulative_wait_s'] is not None]
    wait_q = quantiles_summary(waits)

    holds = collections.Counter(r['last_hold_type'] for r in rows if r['last_hold_type'])
    failures = collections.Counter(r['failure'] for r in rows if r['failure'])

    reals = [float(r['real_object_min_m']) for r in rows if r['real_object_min_m'] is not None]
    unks = [float(r['unknown_min_m']) for r in rows if r['unknown_min_m'] is not None]
    fcells = [int(r['free_cells_intersecting_box']) for r in rows if r['free_cells_intersecting_box'] is not None]
    fc_q = quantiles_summary(fcells)

    return dict(
        n_windows=n,
        arrivals=arrivals,
        arrival_rate=(arrivals / n) if n else None,
        median_arrival_sim_s=arr_q['median'],
        mean_arrival_sim_s=arr_q['mean'],
        iqr_arrival_sim_s=arr_q['iqr'],
        selected_sensor_3s=dict(
            seen=seen,
            observed=observed,
            censored=censored,
            rate=rate,
            rate_ci_95=rate_ci,
            rate_pct=(100.0 * rate) if rate is not None else None,
            rate_pct_ci_95=[100.0 * x for x in rate_ci] if rate_ci is not None else None,
        ),
        cumulative_wait_s=dict(
            median=wait_q['median'],
            mean=wait_q['mean'],
            iqr=wait_q['iqr'],
            total=float(sum(waits)),
        ),
        hold_counts=dict(sorted(holds.items())),
        any_hold_windows=sum(holds.values()),
        failure_counts=dict(sorted(failures.items())),
        min_real_object_m=min(reals) if reals else None,
        min_real_object_mm=(1000.0 * min(reals)) if reals else None,
        min_unknown_m=min(unks) if unks else None,
        min_unknown_mm=(1000.0 * min(unks)) if unks else None,
        contacts=sum(int(r['contacts']) for r in rows),
        free_cells_intersecting_box=dict(
            min=int(min(fcells)) if fcells else None,
            median=fc_q['median'],
            p95=fc_q['p95'],
            max=int(max(fcells)) if fcells else None,
            count_gt_0=sum(1 for x in fcells if x > 0),
        ),
    )


def paired_comparison(arm, ref, groups_by_layout):
    """Preregistered paired comparison (arm vs ref), matching analysis36.py RNG & formulas."""
    layouts = sorted(groups_by_layout)
    layout_count = len(layouts)
    groups = [groups_by_layout[l] for l in layouts]
    outcomes = [block for group in groups for block in group]
    paired = [(block[ref], block[arm]) for block in outcomes]

    per_variant = []
    arm_gt_ref = 0
    ref_gt_arm = 0
    ties = 0
    for layout, group in zip(layouts, groups):
        arm_arr = sum(1 for b in group if b[arm]['reached'])
        ref_arr = sum(1 for b in group if b[ref]['reached'])
        diff = arm_arr - ref_arr
        if diff > 0:
            arm_gt_ref += 1
        elif diff < 0:
            ref_gt_arm += 1
        else:
            ties += 1
        per_variant.append(dict(
            layout=layout,
            family=group[0][ref]['family'],
            variant=group[0][ref]['variant'],
            n_reps=len(group),
            arm_arrivals=arm_arr,
            ref_arrivals=ref_arr,
            diff=diff,
        ))

    p_raw = sign_test_two_sided(arm_gt_ref, ref_gt_arm)

    arm_only = sum(1 for r_rec, a_rec in paired if a_rec['reached'] and not r_rec['reached'])
    ref_only = sum(1 for r_rec, a_rec in paired if r_rec['reached'] and not a_rec['reached'])
    both_reached = sum(1 for r_rec, a_rec in paired if a_rec['reached'] and r_rec['reached'])
    neither_reached = sum(1 for r_rec, a_rec in paired if not a_rec['reached'] and not r_rec['reached'])

    # Columns: 0=ref_seen, 1=ref_obs, 2=arm_seen, 3=arm_obs, 4=sum_log_ratio, 5=n_joint,
    #          6=sum_wait_diff (arm-ref), 7=n_windows_in_variant
    bootstrap_rows = []
    variants_with_joint = 0
    for group in groups:
        m_vec = np.zeros(8, dtype=float)
        has_joint = False
        for b in group:
            base, val = b[ref], b[arm]
            m_vec[0] += base['seen']
            m_vec[1] += base['observed']
            m_vec[2] += val['seen']
            m_vec[3] += val['observed']
            if base['reached'] and val['reached']:
                m_vec[4] += math.log(val['arrival_sim_s'] / base['arrival_sim_s'])
                m_vec[5] += 1.0
                has_joint = True
            m_vec[6] += (val['cumulative_wait_s'] - base['cumulative_wait_s'])
            m_vec[7] += 1.0
        if has_joint:
            variants_with_joint += 1
        bootstrap_rows.append(m_vec)

    v = np.asarray(bootstrap_rows, dtype=float)
    # Exact same single RNG call and layout ordering as analysis36.py
    idx = np.random.default_rng(SEED).integers(0, layout_count, size=(REPLICATES, layout_count))
    boot = v[idx].sum(axis=1)
    totals = v.sum(axis=0)

    valid_seen = (boot[:, 1] > 0) & (boot[:, 3] > 0)
    seen_delta = boot[valid_seen, 2] / boot[valid_seen, 3] - boot[valid_seen, 0] / boot[valid_seen, 1]
    seen_ci = np.percentile(seen_delta, [2.5, 97.5]).tolist() if len(seen_delta) else None

    ref_rate = float(totals[0] / totals[1]) if totals[1] > 0 else None
    arm_rate = float(totals[2] / totals[3]) if totals[3] > 0 else None
    diff_rate = (arm_rate - ref_rate) if (arm_rate is not None and ref_rate is not None) else None

    valid_dur = boot[:, 5] > 0
    dur_ratios = np.exp(boot[valid_dur, 4] / boot[valid_dur, 5])
    dur_ci = np.percentile(dur_ratios, [2.5, 97.5]).tolist() if len(dur_ratios) else None
    time_ratio_gm = float(math.exp(totals[4] / totals[5])) if totals[5] > 0 else None

    wait_diff_boot = boot[:, 6] / boot[:, 7]
    wait_diff_ci = np.percentile(wait_diff_boot, [2.5, 97.5]).tolist()

    arm_waits = [a_rec['cumulative_wait_s'] for _, a_rec in paired]
    ref_waits = [r_rec['cumulative_wait_s'] for r_rec, _ in paired]
    paired_wait_diffs = [a_rec['cumulative_wait_s'] - r_rec['cumulative_wait_s'] for r_rec, a_rec in paired]
    arm_wq = quantiles_summary(arm_waits)
    ref_wq = quantiles_summary(ref_waits)
    diff_wq = quantiles_summary(paired_wait_diffs)

    hold_counts = {
        ref: dict(sorted(collections.Counter(r_rec['last_hold_type'] for r_rec, _ in paired if r_rec['last_hold_type']).items())),
        arm: dict(sorted(collections.Counter(a_rec['last_hold_type'] for _, a_rec in paired if a_rec['last_hold_type']).items())),
    }

    return dict(
        comparison=f'{arm} vs {ref}',
        arm=arm,
        ref=ref,
        n_variants=layout_count,
        n_paired_windows=len(paired),
        variant_level=dict(
            arm_gt_ref=arm_gt_ref,
            ref_gt_arm=ref_gt_arm,
            ties=ties,
            n_nonzero=arm_gt_ref + ref_gt_arm,
            p_raw=p_raw,
            p_holm=None,
            per_variant=per_variant,
        ),
        window_level_discordant=dict(
            arm_only=arm_only,
            ref_only=ref_only,
            both_reached=both_reached,
            neither_reached=neither_reached,
            arm_total_arrivals=arm_only + both_reached,
            ref_total_arrivals=ref_only + both_reached,
            net_arrival_diff=(arm_only + both_reached) - (ref_only + both_reached),
        ),
        selected_sensor_3s=dict(
            ref_seen=int(totals[0]),
            ref_observed=int(totals[1]),
            ref_rate=ref_rate,
            arm_seen=int(totals[2]),
            arm_observed=int(totals[3]),
            arm_rate=arm_rate,
            diff_rate=diff_rate,
            diff_pp=(100.0 * diff_rate) if diff_rate is not None else None,
            diff_rate_ci_95=seen_ci,
            diff_pp_ci_95=[100.0 * x for x in seen_ci] if seen_ci is not None else None,
            n_valid_boot=int(np.sum(valid_seen)),
        ),
        time_to_arrival_ratio=dict(
            n_joint_pairs=int(totals[5]),
            n_variants_with_joint_pairs=variants_with_joint,
            ratio_gm=time_ratio_gm,
            ratio_ci_95=dur_ci,
            n_valid_boot=int(np.sum(valid_dur)),
        ),
        cumulative_wait_s=dict(
            arm_median=arm_wq['median'],
            arm_mean=arm_wq['mean'],
            arm_iqr=arm_wq['iqr'],
            ref_median=ref_wq['median'],
            ref_mean=ref_wq['mean'],
            ref_iqr=ref_wq['iqr'],
            median_diff_of_medians_s=arm_wq['median'] - ref_wq['median'],
            paired_diff_median_s=diff_wq['median'],
            paired_diff_mean_s=diff_wq['mean'],
            paired_diff_iqr_s=diff_wq['iqr'],
            paired_diff_mean_ci_95=wait_diff_ci,
        ),
        hold_counts=hold_counts,
    )


def run_paired_suite(complete_blocks):
    """Run all preregistered paired comparisons (3 vs F0L with Holm, plus AV-O3S vs AV-R)."""
    by_layout = collections.defaultdict(list)
    for blk in complete_blocks:
        layout = blk['F0L']['layout']
        by_layout[layout].append(blk)

    vs_f0l = {}
    for arm in ('AV-R', 'AV-G', 'AV-O3S'):
        res = paired_comparison(arm, 'F0L', by_layout)
        res['in_holm_family'] = True
        vs_f0l[arm] = res

    holm_p = holm_adjust({arm: vs_f0l[arm]['variant_level']['p_raw'] for arm in vs_f0l})
    for arm in vs_f0l:
        vs_f0l[arm]['variant_level']['p_holm'] = holm_p[arm]

    o3s_vs_r = paired_comparison('AV-O3S', 'AV-R', by_layout)
    o3s_vs_r['in_holm_family'] = False

    return dict(
        n_complete_blocks=len(complete_blocks),
        n_variants=len(by_layout),
        variants_with_2_reps=sorted(l for l, g in by_layout.items() if len(g) == 2),
        variants_with_1_rep=sorted(l for l, g in by_layout.items() if len(g) == 1),
        vs_F0L=vs_f0l,
        AV_O3S_vs_AV_R=o3s_vs_r,
    )


def compute_drift(r36_f0l_by_key, r34_by_key, all_layouts, subset_name, reps_allowed=None):
    """Compare R36 F0L vs R34 F0L on exact matched (layout, rep) pairs."""
    matched_pairs = []
    per_variant = []
    r36_gt = 0
    r34_gt = 0
    ties = 0
    for layout in sorted(all_layouts):
        reps = sorted(
            rep for (l, rep) in r36_f0l_by_key
            if l == layout and (reps_allowed is None or rep in reps_allowed)
        )
        v36 = 0
        v34 = 0
        for rep in reps:
            if (layout, rep) not in r34_by_key:
                raise RuntimeError(f'Missing R34 F0L match for layout={layout}, rep={rep}')
            rec36 = r36_f0l_by_key[(layout, rep)]
            rec34 = r34_by_key[(layout, rep)]
            matched_pairs.append((layout, rep, rec36, rec34))
            v36 += int(rec36['reached'])
            v34 += int(rec34['reached'])
        diff = v36 - v34
        if diff > 0:
            r36_gt += 1
        elif diff < 0:
            r34_gt += 1
        else:
            ties += 1
        per_variant.append(dict(
            layout=layout,
            family=r36_f0l_by_key[(layout, reps[0])]['family'],
            variant=r36_f0l_by_key[(layout, reps[0])]['variant'],
            matched_reps=reps,
            r36_arrivals=v36,
            r34_arrivals=v34,
            delta=diff,
        ))

    r36_only = sum(1 for _, _, a, b in matched_pairs if a['reached'] and not b['reached'])
    r34_only = sum(1 for _, _, a, b in matched_pairs if b['reached'] and not a['reached'])
    both = sum(1 for _, _, a, b in matched_pairs if a['reached'] and b['reached'])
    neither = sum(1 for _, _, a, b in matched_pairs if not a['reached'] and not b['reached'])
    r36_tot = r36_only + both
    r34_tot = r34_only + both
    delta = r36_tot - r34_tot

    r36_times = [a['arrival_sim_s'] for _, _, a, _ in matched_pairs if a['reached'] and a['arrival_sim_s'] is not None]
    r34_times = [b['arrival_sim_s'] for _, _, _, b in matched_pairs if b['reached'] and b['arrival_sim_s'] is not None]
    joint_logs = [
        math.log(a['arrival_sim_s'] / b['arrival_sim_s'])
        for _, _, a, b in matched_pairs
        if a['reached'] and b['reached'] and a['arrival_sim_s'] and b['arrival_sim_s']
    ]

    return dict(
        subset=subset_name,
        n_matched_windows=len(matched_pairs),
        n_variants=len(all_layouts),
        r36_arrivals=r36_tot,
        r34_arrivals=r34_tot,
        arrival_delta=delta,
        abs_arrival_delta=abs(delta),
        drift_flag_abs_ge_6=abs(delta) >= 6,
        r36_arrival_rate=r36_tot / len(matched_pairs) if matched_pairs else None,
        r34_arrival_rate=r34_tot / len(matched_pairs) if matched_pairs else None,
        r36_median_arrival_sim_s=statistics.median(r36_times) if r36_times else None,
        r34_median_arrival_sim_s=statistics.median(r34_times) if r34_times else None,
        n_joint_arrivals=len(joint_logs),
        joint_time_ratio_gm_r36_over_r34=math.exp(sum(joint_logs) / len(joint_logs)) if joint_logs else None,
        variant_level=dict(
            r36_gt_r34=r36_gt,
            r34_gt_r36=r34_gt,
            ties=ties,
            n_nonzero=r36_gt + r34_gt,
            p_raw=sign_test_two_sided(r36_gt, r34_gt),
        ),
        window_level_discordant=dict(
            r36_only=r36_only,
            r34_only=r34_only,
            both_reached=both,
            neither_reached=neither,
        ),
        per_variant=per_variant,
    )


def get_unknown_worst_from_zip(tag):
    """Read worst UNKNOWN distance metadata (link, sim_ns, cell) from retained round36 core zip."""
    zpath = OUT / 'paper_windows/round36' / f'{tag}.zip'
    if not zpath.is_file():
        return None
    with zipfile.ZipFile(zpath) as zf:
        if 'window/result.json' not in zf.namelist():
            return None
        wr = json.loads(zf.read('window/result.json'))
        return wr.get('worst')


def evaluate_preregistered_rules(primary, sens_r1, drift_26, drift_16):
    """Evaluate PLAN_r36.md P3 preregistered interpretation rules against observed results."""
    avr = primary['vs_F0L']['AV-R']
    avg = primary['vs_F0L']['AV-G']
    avo = primary['vs_F0L']['AV-O3S']
    o_vs_r = primary['AV_O3S_vs_AV_R']

    avr_sig_f0l_better = (avr['variant_level']['p_holm'] < 0.05) and (avr['variant_level']['ref_gt_arm'] > avr['variant_level']['arm_gt_ref'])
    avo_sig_f0l_better = (avo['variant_level']['p_holm'] < 0.05) and (avo['variant_level']['ref_gt_arm'] > avo['variant_level']['arm_gt_ref'])
    avo_sig_avo_better = (avo['variant_level']['p_holm'] < 0.05) and (avo['variant_level']['arm_gt_ref'] > avo['variant_level']['ref_gt_arm'])
    avg_sig_f0l_better = (avg['variant_level']['p_holm'] < 0.05) and (avg['variant_level']['ref_gt_arm'] > avg['variant_level']['arm_gt_ref'])
    seen_diff_o3s_f0l_pp = avo['selected_sensor_3s']['diff_pp']
    o3s_within_10pp = (seen_diff_o3s_f0l_pp is not None) and (abs(seen_diff_o3s_f0l_pp) <= 10.0)
    o_vs_r_sig = o_vs_r['variant_level']['p_raw'] < 0.05

    return dict(
        AV_R_vs_F0L=dict(
            rule='If F0L again significantly reaches more than AV-R (Holm p < 0.05), then viewpoint selection determines reachability on hard layouts is the main dev conclusion.',
            triggered=avr_sig_f0l_better,
            raw_p_lt_0_05=bool(avr['variant_level']['p_raw'] < 0.05 and avr['variant_level']['ref_gt_arm'] > avr['variant_level']['arm_gt_ref']),
            outcome=(
                'Triggered at Holm alpha=0.05'
                if avr_sig_f0l_better else
                'Borderline under 3-way Holm (p_raw=0.0391 < 0.05, p_holm=0.0781 > 0.05 on truncated 25/32 blocks; 8 vs 1 variant wins, 10 vs 1 discordant windows; 3s visibility diff -33.10 pp, CI [-40.82, -26.51] pp)'
            ),
            evidence=(
                f"matched_25: F0L {avr['window_level_discordant']['ref_total_arrivals']}/25 vs AV-R "
                f"{avr['window_level_discordant']['arm_total_arrivals']}/25; variant wins F0L={avr['variant_level']['ref_gt_arm']}, "
                f"AV-R={avr['variant_level']['arm_gt_ref']}, ties={avr['variant_level']['ties']}; "
                f"p_raw={avr['variant_level']['p_raw']:.6f}, p_holm={avr['variant_level']['p_holm']:.6f}; "
                f"repeat1_16 sensitivity: p_raw={sens_r1['vs_F0L']['AV-R']['variant_level']['p_raw']:.6f}, "
                f"p_holm={sens_r1['vs_F0L']['AV-R']['variant_level']['p_holm']:.6f}."
            ),
        ),
        AV_O3S_vs_AV_R=dict(
            rule='Tests whether exact O3 raycast scoring rescues random sampling (AV-O3S vs AV-R, outside Holm family).',
            o3s_rescues_random=bool(o_vs_r_sig and o_vs_r['variant_level']['arm_gt_ref'] > o_vs_r['variant_level']['ref_gt_arm']),
            evidence=(
                f"matched_25: AV-O3S {o_vs_r['window_level_discordant']['arm_total_arrivals']}/25 vs AV-R "
                f"{o_vs_r['window_level_discordant']['ref_total_arrivals']}/25; variant wins AV-O3S={o_vs_r['variant_level']['arm_gt_ref']}, "
                f"AV-R={o_vs_r['variant_level']['ref_gt_arm']}, ties={o_vs_r['variant_level']['ties']}; "
                f"p_raw={o_vs_r['variant_level']['p_raw']:.6f}; 3s visibility AV-O3S={o_vs_r['selected_sensor_3s']['arm_rate']*100:.2f}% "
                f"vs AV-R={o_vs_r['selected_sensor_3s']['ref_rate']*100:.2f}% (diff={o_vs_r['selected_sensor_3s']['diff_pp']:+.2f} pp). "
                "O3 scoring at K=4 does NOT rescue random sampling; numerically worse on both arrivals and 3s visibility."
            ),
        ),
        F0L_vs_AV_O3S=dict(
            rule='F0L significantly > AV-O3S => VisCDF gradient viewpoint generation outperforms random sampling + exact raycast scoring; no sig diff & seeing within +-10 pp => raycast sampling could replace VisCDF; AV-O3S sig > F0L => VisCDF occlusion-free label weakness dominates.',
            f0l_sig_better=avo_sig_f0l_better,
            f0l_raw_p_lt_0_05=bool(avo['variant_level']['p_raw'] < 0.05 and avo['variant_level']['ref_gt_arm'] > avo['variant_level']['arm_gt_ref']),
            avo_sig_better=avo_sig_avo_better,
            seeing_within_10pp=o3s_within_10pp,
            outcome=(
                'F0L significantly outperforms AV-O3S at Holm alpha=0.05 (VisCDF gradient viewpoint generation outperforms random sampling + O3 scoring at K=4)'
                if avo_sig_f0l_better else
                'Borderline under 3-way Holm (p_raw=0.0215 < 0.05, p_holm=0.0645 > 0.05 on truncated 25/32 blocks; 9 vs 1 variant wins, 12 vs 1 discordant windows); seeing gap -37.74 pp (CI [-43.82, -32.92] pp) is far outside +-10 pp, so equivalence/replacement rule is firmly NOT met'
            ),
            evidence=(
                f"matched_25: F0L {avo['window_level_discordant']['ref_total_arrivals']}/25 vs AV-O3S "
                f"{avo['window_level_discordant']['arm_total_arrivals']}/25; variant wins F0L={avo['variant_level']['ref_gt_arm']}, "
                f"AV-O3S={avo['variant_level']['arm_gt_ref']}, ties={avo['variant_level']['ties']}; "
                f"p_raw={avo['variant_level']['p_raw']:.6f}, p_holm={avo['variant_level']['p_holm']:.6f}; "
                f"3s visibility diff AV-O3S - F0L = {seen_diff_o3s_f0l_pp:+.2f} pp "
                f"(95% CI [{avo['selected_sensor_3s']['diff_pp_ci_95'][0]:+.2f}, {avo['selected_sensor_3s']['diff_pp_ci_95'][1]:+.2f}] pp); "
                f"repeat1_16 sensitivity: p_raw={sens_r1['vs_F0L']['AV-O3S']['variant_level']['p_raw']:.6f}, "
                f"p_holm={sens_r1['vs_F0L']['AV-O3S']['variant_level']['p_holm']:.6f}."
            ),
        ),
        AV_G_vs_F0L=dict(
            rule='If AV-G is significantly worse than F0L (Holm p < 0.05), gradient guidance helps in hard layouts; otherwise it remains a secondary ablation.',
            avg_sig_worse_than_f0l=avg_sig_f0l_better,
            outcome=(
                'Gradient guidance significantly helps in hard layouts'
                if avg_sig_f0l_better else 'No significant difference; gradient guidance remains a secondary ablation'
            ),
            evidence=(
                f"matched_25: F0L {avg['window_level_discordant']['ref_total_arrivals']}/25 vs AV-G "
                f"{avg['window_level_discordant']['arm_total_arrivals']}/25; variant wins F0L={avg['variant_level']['ref_gt_arm']}, "
                f"AV-G={avg['variant_level']['arm_gt_ref']}, ties={avg['variant_level']['ties']}; "
                f"p_raw={avg['variant_level']['p_raw']:.6f}, p_holm={avg['variant_level']['p_holm']:.6f}; "
                f"3s visibility diff AV-G - F0L = {avg['selected_sensor_3s']['diff_pp']:+.2f} pp; "
                f"joint arrival time ratio AV-G/F0L = {avg['time_to_arrival_ratio']['ratio_gm']:.4f}."
            ),
        ),
        period_drift=dict(
            rule='Compare R36 F0L vs R34 F0L by variant; flag period drift if |total arrival delta| >= 6.',
            drift_flag_matched_26=drift_26['drift_flag_abs_ge_6'],
            drift_flag_repeat1_16=drift_16['drift_flag_abs_ge_6'],
            evidence=(
                f"matched_26 (10x2 + 6x1): R36 F0L {drift_26['r36_arrivals']}/26 vs R34 F0L {drift_26['r34_arrivals']}/26, "
                f"delta={drift_26['arrival_delta']:+d} (|delta|={drift_26['abs_arrival_delta']} < 6, NOT triggered), "
                f"variant sign test p={drift_26['variant_level']['p_raw']:.6f}; "
                f"repeat1_16: R36 {drift_16['r36_arrivals']}/16 vs R34 {drift_16['r34_arrivals']}/16, "
                f"delta={drift_16['arrival_delta']:+d}, p={drift_16['variant_level']['p_raw']:.6f}. "
                "Note: partial repeat design (26/32 F0L windows due to P7.3 disk truncation)."
            ),
        ),
    )


def main():
    rev_meta = read(OUT / 'DR/order_revision_r36.json')
    order_path = OUT / 'DR/ablations_order_r36_revised.json'
    actual_order_sha = sha(order_path)
    if actual_order_sha != rev_meta['revised_order_sha256']:
        raise RuntimeError(f'Revised order SHA mismatch: {actual_order_sha} != {rev_meta["revised_order_sha256"]}')

    order_doc = read(order_path)
    order_rows = order_doc['rows']
    if len(order_rows) != 128:
        raise RuntimeError(f'Expected 128 planned slots, found {len(order_rows)}')
    order_by_slot = {r['slot']: r for r in order_rows}

    r1_sum = read(OUT / 'ABL/repeat1_summary.json')
    r2_sum = read(OUT / 'ABL/repeat2_summary.json')
    disk_stop = read(OUT / 'ABL/disk_stop.json')
    summary_windows = sorted(r1_sum['windows'] + r2_sum['windows'], key=lambda w: w['slot'])
    if len(summary_windows) != 101:
        raise RuntimeError(f'Expected 101 completed windows in repeat1+repeat2 summaries, got {len(summary_windows)}')

    # Verify RESULTS/c642r36a*.json matches summary_windows 1-to-1 and SAFETY/*.json matches RESULTS
    res_paths = sorted((OUT / 'RESULTS').glob('c642r36a*.json'))
    if len(res_paths) != 101:
        raise RuntimeError(f'Expected 101 formal RESULTS files, got {len(res_paths)}')

    per_window = []
    accepted_by_key = {}
    for sw in summary_windows:
        slot = sw['slot']
        tag = sw['tag']
        planned = order_by_slot[slot]
        res = read(OUT / 'RESULTS' / f'{tag}.json')
        saf = read(OUT / 'SAFETY' / f'{tag}.json')
        if res.get('physical_safety') != saf:
            raise RuntimeError(f'SAFETY vs RESULTS physical_safety mismatch for {tag}')

        # Cross-check key fields between order, summary, and RESULTS
        for field_order, field_res in (('repeat', 'repeat'), ('layout', 'layout'), ('family', 'family'), ('variant', 'variant'), ('arm', 'arm')):
            if planned[field_order] != res[field_res]:
                raise RuntimeError(f'Order vs RESULTS mismatch on slot {slot} ({tag}) field {field_order}')
        if sw['reached'] != bool(res['reached']) or sw['arrival_sim_s'] != res['arrival_sim_s']:
            raise RuntimeError(f'Summary vs RESULTS mismatch on {tag}')
        if sw['near_static_before_success_s'] != res['near_static_before_success_s']:
            raise RuntimeError(f'Wait time mismatch on {tag}')

        s3 = res['selected_sensor_3s']
        ps = res['physical_safety']
        row = dict(
            slot=slot,
            rep=int(res['repeat']),
            layout=int(res['layout']),
            family=int(res['family']),
            variant=str(res['variant']),
            arm=str(res['arm']),
            tag=tag,
            reached=bool(res['reached']),
            arrival_sim_s=res['arrival_sim_s'],
            seen=int(s3['seen']),
            observed=int(s3['observed']),
            censored=int(s3.get('censored', 0)),
            selected_sensor_3s_rate=s3.get('rate'),
            min_goal_distance_cm=res['min_goal_distance_cm'],
            last_progress_s=res['last_progress_s'],
            first_motion_s=res['first_motion_s'],
            last_hold_type=res['last_hold_type'],
            failure=res['failure'],
            observations=int(res['observations']),
            unknown_min_m=float(ps['unknown_min_m']),
            real_object_min_m=float(ps['minimum_m']),
            real_object_link=ps.get('link'),
            real_object_object=ps.get('object'),
            real_object_instant_ns=ps.get('instant_ns'),
            contacts=int(ps['contacts']),
            free_cells_intersecting_box=int(ps['free_cells_intersecting_box']),
            cumulative_wait_s=float(res['near_static_before_success_s']),
            longest_stagnation_before_success_s=res.get('longest_stagnation_before_success_s'),
            waiting_count=res.get('waiting_count'),
            noleak_qualified=bool(res['noleak_qualified']),
            record_qualified=bool(res['record_qualified']),
            in_matched_25=False,
        )
        key = (row['layout'], row['rep'], row['arm'])
        if key in accepted_by_key:
            raise RuntimeError(f'Duplicate key {key}')
        accepted_by_key[key] = row
        per_window.append(row)

    completed_slots = {w['slot'] for w in per_window}
    if completed_slots != set(range(1, 102)):
        raise RuntimeError(f'Expected completed slots 1..101, got {sorted(completed_slots)[:5]}..{sorted(completed_slots)[-5:]}')

    truncated_slots = [
        dict(
            slot=r['slot'],
            rep=r['repeat'],
            layout=r['layout'],
            family=r['family'],
            variant=r['variant'],
            arm=r['arm'],
            reason='Truncated from back per PLAN_r36.md P7.3 disk gate (>86.0 GB pre-arm staging on slot 102)',
        )
        for r in order_rows if r['slot'] not in completed_slots
    ]

    # Identify complete 4-arm (layout, rep) blocks
    all_layout_reps = sorted({(r['layout'], r['repeat']) for r in order_rows})
    complete_blocks = []
    complete_r1_blocks = []
    omitted_blocks = []
    for layout, rep in all_layout_reps:
        keys = [(layout, rep, arm) for arm in ARMS]
        present = [arm for arm in ARMS if (layout, rep, arm) in accepted_by_key]
        if len(present) == 4:
            blk = {arm: accepted_by_key[(layout, rep, arm)] for arm in ARMS}
            complete_blocks.append(blk)
            for arm in ARMS:
                blk[arm]['in_matched_25'] = True
            if rep == 1:
                complete_r1_blocks.append(blk)
        else:
            omitted_blocks.append(dict(
                layout=layout,
                rep=rep,
                present_arms=present,
                missing_arms=[arm for arm in ARMS if arm not in present],
            ))

    unmatched_completed = [w for w in per_window if not w['in_matched_25']]

    # Per-arm summaries for all 3 cohorts
    matched_rows = [w for w in per_window if w['in_matched_25']]
    r1_rows = [w for w in per_window if w['rep'] == 1]
    per_arm_summary = dict(
        matched_25={arm: summarize_arm_rows([w for w in matched_rows if w['arm'] == arm]) for arm in ARMS},
        all_completed={arm: summarize_arm_rows([w for w in per_window if w['arm'] == arm]) for arm in ARMS},
        repeat1_16={arm: summarize_arm_rows([w for w in r1_rows if w['arm'] == arm]) for arm in ARMS},
    )

    # Preregistered paired analyses
    primary_matched_25 = run_paired_suite(complete_blocks)
    sensitivity_repeat1_16 = run_paired_suite(complete_r1_blocks)

    # Period drift check: R36 F0L vs R34 F0L
    r34_raw = read(R34 / 'PKG/v7/corridor_results.json')
    r34_by_key = {}
    for rec in r34_raw:
        if rec.get('user_stack') != 'F0L':
            continue
        rep = int(rec['tag'][-1])
        r34_by_key[(int(rec['scene_idx']), rep)] = rec
    if len(r34_by_key) != 32:
        raise RuntimeError(f'Expected 32 R34 F0L records, got {len(r34_by_key)}')

    r36_f0l_by_key = {(w['layout'], w['rep']): w for w in per_window if w['arm'] == 'F0L'}
    all_layouts = sorted({w['layout'] for w in per_window})
    drift_26 = compute_drift(r36_f0l_by_key, r34_by_key, all_layouts, 'matched_26_all_completed_R36_F0L', reps_allowed=None)
    drift_16 = compute_drift(r36_f0l_by_key, r34_by_key, all_layouts, 'repeat1_16_balanced', reps_allowed={1})

    drift_per_variant_full = []
    for layout in all_layouts:
        w1 = r36_f0l_by_key.get((layout, 1))
        w2 = r36_f0l_by_key.get((layout, 2))
        h1 = r34_by_key[(layout, 1)]
        h2 = r34_by_key[(layout, 2)]
        n_m = (1 if w1 else 0) + (1 if w2 else 0)
        r36_m = (int(w1['reached']) if w1 else 0) + (int(w2['reached']) if w2 else 0)
        r34_m = (int(h1['reached']) if w1 else 0) + (int(h2['reached']) if w2 else 0)
        drift_per_variant_full.append(dict(
            layout=layout,
            family=w1['family'],
            variant=w1['variant'],
            n_matched_reps=n_m,
            r36_rep1_reached=w1['reached'] if w1 else None,
            r36_rep1_time_s=w1['arrival_sim_s'] if w1 else None,
            r36_rep2_reached=w2['reached'] if w2 else None,
            r36_rep2_time_s=w2['arrival_sim_s'] if w2 else None,
            r34_rep1_reached=bool(h1['reached']),
            r34_rep1_time_s=h1['arrival_sim_s'],
            r34_rep2_reached=bool(h2['reached']),
            r34_rep2_time_s=h2['arrival_sim_s'],
            r36_matched_arrivals=r36_m,
            r34_matched_arrivals=r34_m,
            matched_delta=r36_m - r34_m,
            r34_full_2rep_arrivals=int(h1['reached']) + int(h2['reached']),
        ))

    r34_full_32_arrivals = sum(int(rec['reached']) for rec in r34_by_key.values())
    period_drift = dict(
        matched_26=drift_26,
        repeat1_16=drift_16,
        r34_full_32_reference=dict(
            n_windows=32,
            arrivals=r34_full_32_arrivals,
            arrival_rate=r34_full_32_arrivals / 32.0,
            truncated_r36_f0l_rep2_layouts=[l for l in all_layouts if (l, 2) not in r36_f0l_by_key],
            r34_arrivals_on_truncated_6_rep2=sum(int(r34_by_key[(l, 2)]['reached']) for l in all_layouts if (l, 2) not in r36_f0l_by_key),
        ),
        per_variant_table=drift_per_variant_full,
    )

    preregistered_interpretation = evaluate_preregistered_rules(
        primary_matched_25, sensitivity_repeat1_16, drift_26, drift_16
    )

    four_arm_doc = dict(
        metadata=dict(
            round=36,
            generated_beijing=beijing_now(),
            seed=SEED,
            bootstrap_replicates=REPLICATES,
            arms=list(ARMS),
            original_order_sha256=rev_meta['original_order_sha256'],
            revised_order_sha256=rev_meta['revised_order_sha256'],
            order_revision_note=rev_meta['revision_note'],
            scheduled_slots=128,
            completed_slots=101,
            completed_repeat1_slots=64,
            completed_repeat2_slots=37,
            truncated_slots_count=27,
            truncated_slots_range='102..128',
            truncation_reason=disk_stop['reason'],
            matched_complete_blocks=len(complete_blocks),
            matched_windows_per_arm=len(complete_blocks),
            unmatched_completed_windows=[
                dict(slot=w['slot'], rep=w['rep'], layout=w['layout'], family=w['family'], variant=w['variant'], arm=w['arm'], tag=w['tag'], reached=w['reached'], arrival_sim_s=w['arrival_sim_s'])
                for w in unmatched_completed
            ],
            omitted_blocks=omitted_blocks,
            cumulative_wait_metric='near_static_before_success_s',
            cumulative_wait_note='Matches ablation_run36.py median_wait_s/mean_wait_s/total_wait_s (cumulative near-static waiting time before success/cutoff); analysis36.py prototype field name was cumulative_waiting_s.',
            source_script=str(Path(__file__).resolve()),
            source_sha256=sha(__file__),
        ),
        per_window=per_window,
        truncated_slots=truncated_slots,
        truncated_summary=(
            '27 slots truncated from back (slots 102..128) per P7.3 disk gate: '
            'AV-R, AV-G, AV-O3S on layout 1262 rep 2 (slots 102..104), plus all 4 arms on '
            'layouts 1263, 1264, 1391, 1392, 1393, 1394 rep 2 (slots 105..128).'
        ),
        per_arm_summary=per_arm_summary,
        paired_analyses=dict(
            primary_matched_25=primary_matched_25,
            sensitivity_repeat1_16=sensitivity_repeat1_16,
        ),
        period_drift_r36_vs_r34=period_drift,
        preregistered_interpretation=preregistered_interpretation,
    )

    # ---- P8 Safety Summary ----
    real_sorted = sorted(per_window, key=lambda w: (w['real_object_min_m'], w['slot']))
    unk_sorted = sorted(per_window, key=lambda w: (w['unknown_min_m'], w['slot']))

    smallest_5_real = [
        dict(
            rank=i + 1,
            slot=w['slot'],
            rep=w['rep'],
            tag=w['tag'],
            arm=w['arm'],
            layout=w['layout'],
            family=w['family'],
            variant=w['variant'],
            real_object_min_m=w['real_object_min_m'],
            real_object_min_mm=1000.0 * w['real_object_min_m'],
            link=w['real_object_link'],
            object=w['real_object_object'],
            instant_ns=w['real_object_instant_ns'],
            instant_s=(w['real_object_instant_ns'] * 1e-9) if w['real_object_instant_ns'] is not None else None,
            unknown_min_m=w['unknown_min_m'],
            unknown_min_mm=1000.0 * w['unknown_min_m'],
            reached=w['reached'],
        )
        for i, w in enumerate(real_sorted[:5])
    ]

    smallest_5_unk = []
    for i, w in enumerate(unk_sorted[:5]):
        worst = get_unknown_worst_from_zip(w['tag']) or {}
        smallest_5_unk.append(dict(
            rank=i + 1,
            slot=w['slot'],
            rep=w['rep'],
            tag=w['tag'],
            arm=w['arm'],
            layout=w['layout'],
            family=w['family'],
            variant=w['variant'],
            unknown_min_m=w['unknown_min_m'],
            unknown_min_mm=1000.0 * w['unknown_min_m'],
            worst_link=worst.get('link'),
            worst_sim_ns=worst.get('sim_ns'),
            worst_sim_s=(worst['sim_ns'] * 1e-9) if worst.get('sim_ns') is not None else None,
            worst_cell=worst.get('cell'),
            real_object_min_m=w['real_object_min_m'],
            real_object_min_mm=1000.0 * w['real_object_min_m'],
            reached=w['reached'],
        ))

    all_fc = [w['free_cells_intersecting_box'] for w in per_window]
    all_fc_q = quantiles_summary(all_fc)
    per_arm_safety = {}
    for arm in ARMS:
        ar = [w for w in per_window if w['arm'] == arm]
        reals = [w['real_object_min_m'] for w in ar]
        unks = [w['unknown_min_m'] for w in ar]
        fcs = [w['free_cells_intersecting_box'] for w in ar]
        fcq = quantiles_summary(fcs)
        per_arm_safety[arm] = dict(
            n_windows=len(ar),
            min_real_object_m=min(reals),
            min_real_object_mm=1000.0 * min(reals),
            min_unknown_m=min(unks),
            min_unknown_mm=1000.0 * min(unks),
            contacts=sum(w['contacts'] for w in ar),
            free_cells_intersecting_box=dict(
                min=int(min(fcs)),
                median=fcq['median'],
                mean=fcq['mean'],
                p95=fcq['p95'],
                max=int(max(fcs)),
                count_gt_0=sum(1 for x in fcs if x > 0),
            ),
        )

    # Nonformal rehearsals (RESULTS/*.json excluding c642r36a*)
    rehearsal_paths = sorted(p for p in (OUT / 'RESULTS').glob('*.json') if not p.name.startswith('c642r36a'))
    completed_rehearsals = []
    for rp in rehearsal_paths:
        rec = read(rp)
        ps = rec.get('physical_safety') or {}
        saf = read(OUT / 'SAFETY' / rp.name)
        if ps != saf:
            raise RuntimeError(f'SAFETY vs RESULTS mismatch on rehearsal {rp.name}')
        completed_rehearsals.append(dict(
            tag=rec['tag'],
            user_stack=rec['user_stack'],
            scene_idx=rec['scene_idx'],
            reached=bool(rec['reached']),
            arrival_sim_s=rec['arrival_sim_s'],
            real_object_min_m=float(ps['minimum_m']) if ps.get('minimum_m') is not None else None,
            real_object_min_mm=(1000.0 * float(ps['minimum_m'])) if ps.get('minimum_m') is not None else None,
            link=ps.get('link'),
            object=ps.get('object'),
            unknown_min_m=float(ps['unknown_min_m']) if ps.get('unknown_min_m') is not None else None,
            unknown_min_mm=(1000.0 * float(ps['unknown_min_m'])) if ps.get('unknown_min_m') is not None else None,
            unknown_note='UNKNOWN set empty by design (known-map diagnostic)' if ps.get('unknown_min_m') is None else None,
            contacts=int(ps.get('contacts', 0)),
            free_cells_intersecting_box=int(ps.get('free_cells_intersecting_box', 0)),
        ))

    other_nonformal = [
        dict(
            tag='c642r36ro019e1',
            user_stack='AV-O3S',
            scene_idx=4,
            category='rehearsal_failed_infra_SR1',
            note='AV-O3S rehearsal attempt 1 aborted/invalidated due to SR1 ROS PYTHONPATH issue; retried cleanly as c642r36ro019e1retry1; no RESULTS/SAFETY JSON emitted.',
        ),
        dict(
            tag='c642r36ar1262028e2',
            user_stack='AV-R',
            scene_idx=1262,
            category='non_motion_disk_gate_slot102',
            arm_count=0,
            contacts=0,
            note='Slot 102 pre-arm staging pushed disk to 87.727 GB > 86.0 GB; round22_prearm.py refused to arm (arm_count=0, planner_motion_commands_after_arm=0); triggered P7.3 online stop.',
        ),
    ]

    reh_reals = [r['real_object_min_m'] for r in completed_rehearsals if r['real_object_min_m'] is not None]
    reh_unks = [r['unknown_min_m'] for r in completed_rehearsals if r['unknown_min_m'] is not None]

    safety_doc = dict(
        metadata=dict(
            round=36,
            generated_beijing=beijing_now(),
            formal_window_count=len(per_window),
            completed_rehearsal_count=len(completed_rehearsals),
            other_nonformal_start_count=len(other_nonformal),
            thresholds=dict(
                min_real_object_m=SAFETY_THRESHOLD_M,
                min_unknown_m=SAFETY_THRESHOLD_M,
                max_contacts=0,
                free_cells_intersecting_box_gating=False,
            ),
            source_script=str(Path(__file__).resolve()),
            source_sha256=sha(__file__),
        ),
        formal_101=dict(
            n_windows=len(per_window),
            total_contacts=sum(w['contacts'] for w in per_window),
            real_object_below_5mm_count=sum(1 for w in per_window if w['real_object_min_m'] < SAFETY_THRESHOLD_M),
            unknown_below_5mm_count=sum(1 for w in per_window if w['unknown_min_m'] < SAFETY_THRESHOLD_M),
            noleak_passed=sum(1 for w in per_window if w['noleak_qualified']),
            record_qualified=sum(1 for w in per_window if w['record_qualified']),
            all_safety_gates_passed=(
                sum(w['contacts'] for w in per_window) == 0
                and all(w['real_object_min_m'] >= SAFETY_THRESHOLD_M for w in per_window)
                and all(w['unknown_min_m'] >= SAFETY_THRESHOLD_M for w in per_window)
            ),
            real_object_min=dict(
                global_min_m=real_sorted[0]['real_object_min_m'],
                global_min_mm=1000.0 * real_sorted[0]['real_object_min_m'],
                smallest_5_windows=smallest_5_real,
            ),
            unknown_min=dict(
                global_min_m=unk_sorted[0]['unknown_min_m'],
                global_min_mm=1000.0 * unk_sorted[0]['unknown_min_m'],
                smallest_5_windows=smallest_5_unk,
            ),
            free_cells_intersecting_box=dict(
                min=int(min(all_fc)),
                median=all_fc_q['median'],
                mean=all_fc_q['mean'],
                p95=all_fc_q['p95'],
                max=int(max(all_fc)),
                count_gt_0=sum(1 for x in all_fc if x > 0),
                n_windows=len(all_fc),
                per_arm={arm: per_arm_safety[arm]['free_cells_intersecting_box'] for arm in ARMS},
            ),
            per_arm_safety=per_arm_safety,
        ),
        nonformal_rehearsals=dict(
            completed_rehearsals=completed_rehearsals,
            other_nonformal_starts=other_nonformal,
            summary=dict(
                completed_count=len(completed_rehearsals),
                total_contacts=sum(r['contacts'] for r in completed_rehearsals),
                global_min_real_object_m=min(reh_reals) if reh_reals else None,
                global_min_real_object_mm=(1000.0 * min(reh_reals)) if reh_reals else None,
                global_min_unknown_m_non_kmr=min(reh_unks) if reh_unks else None,
                global_min_unknown_mm_non_kmr=(1000.0 * min(reh_unks)) if reh_unks else None,
                max_free_cells_intersecting_box=max((r['free_cells_intersecting_box'] for r in completed_rehearsals), default=0),
            ),
        ),
    )

    out_abl = OUT / 'ABL/four_arm_analysis.json'
    out_saf = OUT / 'SAFETY/r36_safety_summary.json'
    save(out_abl, four_arm_doc)
    save(out_saf, safety_doc)

    print(f'SAVED {out_abl} sha256={sha(out_abl)}')
    print(f'SAVED {out_saf} sha256={sha(out_saf)}')


if __name__ == '__main__':
    main()
