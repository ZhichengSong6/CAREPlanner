"""Benchmark AV-O3S K in {4, 8, 16, 32} vs F0L on Round 35 AV-R moments, and register K."""
import gzip
import json
import math
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault('OMP_NUM_THREADS', '1')

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
R34 = STUDY / 'viscdf_round34'
R35 = STUDY / 'viscdf_round35'
OUT = STUDY / 'viscdf_round36'
O3S_SCRIPTS = ROOT / '.runtime_tmp/viscdf_round36/AV-O3S/tree/src/care_visibility_cdf/scripts'
O3S_CACHE = ROOT / '.runtime_tmp/viscdf_round36/AV-O3S/native_geometry'
MASK_FILE = STUDY / '612_round11/b/phase_e_fixed_mount_voxels.json'
CKPT = ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
REF_URDF = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm.urdf'
SF_URDF = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'

os.environ['CARE_ETP_NATIVE_CACHE'] = str(O3S_CACHE)
os.environ['CARE_FIXED_MASK_FILE'] = str(MASK_FILE)
os.environ['CARE_VISCDF_AUDIT_LOG'] = 'false'

for p in (
    str(O3S_SCRIPTS),
    str(WT / 'experiments/viscdf_round36'),
    str(WT / 'experiments/viscdf_round35'),
    str(WT / 'experiments/viscdf_round32'),
    '/opt/ros/noetic/lib/python3/dist-packages',
):
    if p not in sys.path:
        sys.path.append(p)

from common36 import save, sha
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
from evaluate_direct_vs_projection_ascent import (
    DEFAULT_JOINT_NAMES,
    learned_ascent_step,
    learned_projection_step,
    model_value_and_grad_q,
)
from validate_visibility_oracle import fk_transform
from occupied_occlusion import first_blocker
from random_view_search import choose_o3s
from o3s_scoring import get_scorer
from map_codec29 import decode
from snapshot_decoder import native_state

Q_MIN = [-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20]
Q_MAX = [3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20]


def build_lattice_and_mask():
    shape = (38, 38, 23)
    ids = np.indices(shape).reshape(3, -1).T
    grid = np.array([-0.95, -0.95, 0.0], dtype=np.float64) + ids * 0.05
    mask_data = json.loads(MASK_FILE.read_text())
    mask3 = np.zeros(shape, dtype=bool)
    for item in mask_data['voxels']:
        ix, iy, iz = item['index']
        mask3[int(ix), int(iy), int(iz)] = True
    return grid, mask3.reshape(-1)


def load_window_maps(tag, stamps):
    audit = R35 / 'decision_audit' / tag
    index = json.loads((audit / 'consumed_float_maps.index.json').read_text())['rows']
    accepted = {r['sha256'] for r in index}
    with gzip.open(audit / 'published_decision_payloads.json.gz', 'rt') as stream:
        refs = json.load(stream)['map_receipt_join']
    if not refs.get('passed'):
        raise RuntimeError(f'Unqualified map receipt join for {tag}')
    choices = {}
    for t_ns in stamps:
        hits = [
            r for r in refs['rows']
            if r.get('publication_sim_ns') is not None
            and r['snapshot_sha256'] in accepted
            and t_ns - 500_000_000 <= r['publication_sim_ns'] <= t_ns
        ]
        if hits:
            choices[t_ns] = max(hits, key=lambda r: r['publication_sim_ns'])
    wanted = defaultdict(list)
    for t_ns, r in choices.items():
        wanted[r['snapshot_sha256']].append((t_ns, r['publication_sim_ns']))
    out = {}
    if not wanted:
        return out
    for data, row in decode(audit / 'consumed_float_maps.sblocks', index):
        ident = row['sha256']
        for t_ns, pub in wanted.pop(ident, []):
            out[t_ns] = (native_state(data, pub), ident, float(pub) * 1e-9, float(t_ns - pub) * 1e-9)
        if not wanted:
            break
    return out


def make_external_checker(rt, occupied, map_stamp_s):
    def check(points, q, sensor_id):
        tf = fk_transform(rt.sensor_chains[int(sensor_id)], dict(zip(DEFAULT_JOINT_NAMES, q)))
        hits = [
            dict(point=np.asarray(p).tolist(), **hit)
            for p in np.asarray(points, float).reshape(-1, 3)
            for hit in [first_blocker(tf[:3, 3], p, occupied)]
            if hit is not None
        ]
        return dict(
            available=True,
            blocked=bool(hits),
            map_stamp_s=float(map_stamp_s),
            sensor_id=int(sensor_id),
            sensor_origin=tf[:3, 3].tolist(),
            hits=hits,
        )
    return check


def f0l_full_decision(union_model, rt, points_np, q_nom_np):
    """Mirror vbc_deadline_waypoint_rolling_impl._generate_active_set_waypoint + per_sensor hybrid."""
    device = rt.device
    q_min = rt.q_min
    q_max = rt.q_max

    def clamp(q_t):
        return torch.maximum(torch.minimum(q_t, q_max[None, :]), q_min[None, :]).detach()

    def learned(x_t, q_t):
        f_t, g_t, _ = model_value_and_grad_q(x_t, q_t, union_model)
        return float(f_t[0].item()), g_t.detach()

    def refine_root(x_t, qa, fa, qb, fb):
        lo, hi = qa.detach().clone(), qb.detach().clone()
        flo, fhi = float(fa), float(fb)
        best_q, best_f = (lo.clone(), flo) if abs(flo) <= abs(fhi) else (hi.clone(), fhi)
        for _ in range(rt.root_refine_iters):
            mid = 0.5 * (lo + hi)
            with torch.no_grad():
                q_b = mid.expand(x_t.shape[0], -1)
                fm = float(torch.min(union_model(torch.cat([x_t, q_b], dim=-1))).item())
            if abs(fm) < abs(best_f):
                best_q, best_f = mid.detach().clone(), fm
            if abs(fm) <= rt.root_tolerance_f:
                return mid.detach(), fm
            if flo * fm <= 0.0:
                hi, fhi = mid.detach(), fm
            else:
                lo, flo = mid.detach(), fm
        return best_q.detach(), best_f

    x = torch.tensor(points_np, device=device, dtype=torch.float32)
    q0 = clamp(torch.tensor(q_nom_np.reshape(1, 7), device=device, dtype=torch.float32))
    q = q0.clone()
    f_cur, _ = learned(x, q)
    best_q, best_f = q.clone(), f_cur
    q_zero = None
    if f_cur >= 0.0 or abs(f_cur) <= rt.projection_epsilon_f:
        q_zero = q.clone()
    for _ in range(rt.projection_iters):
        if q_zero is not None:
            break
        f_t, g_t, _ = model_value_and_grad_q(x, q, union_model)
        q_next, _ = learned_projection_step(
            q=q, f=f_t, grad=g_t,
            damping=rt.projection_damping,
            max_step_norm=rt.projection_max_step_norm,
            eps=1e-8,
        )
        q_next = clamp(q_next)
        f_next, _ = learned(x, q_next)
        if f_next > best_f:
            best_f, best_q = f_next, q_next.clone()
        if f_cur * f_next <= 0.0 and f_cur != f_next:
            q_zero, _ = refine_root(x, q, f_cur, q_next, f_next)
            break
        if abs(f_next) <= rt.projection_epsilon_f:
            q_zero = q_next.detach()
            break
        q, f_cur = q_next.detach(), f_next
    if q_zero is not None:
        q_vis = q_zero.clone()
        for _ in range(rt.branch_ascent_steps):
            _, g_t, _ = model_value_and_grad_q(x, q_vis, union_model)
            q_next, _ = learned_ascent_step(
                q=q_vis, grad=g_t,
                step_size=rt.branch_step_size,
                max_step_norm=rt.branch_max_step_norm,
                eps=1e-8,
            )
            q_vis = clamp(q_next)
    else:
        q_vis = best_q.clone()
        best_sq, best_sf = q_vis.clone(), best_f
        for _ in range(rt.branch_fallback_ascent_steps):
            _, g_t, _ = model_value_and_grad_q(x, q_vis, union_model)
            q_next, _ = learned_ascent_step(
                q=q_vis, grad=g_t,
                step_size=rt.branch_step_size,
                max_step_norm=rt.branch_max_step_norm,
                eps=1e-8,
            )
            q_next = clamp(q_next)
            f_next, _ = learned(x, q_next)
            q_vis = q_next.detach()
            if f_next > best_sf:
                best_sf, best_sq = f_next, q_vis.clone()
        q_zero = best_q.clone()
    q_zero_np = q_zero[0].detach().cpu().numpy().astype(np.float64)
    return rt.generate(points_np, q_zero_np, branch_seed_row=q_nom_np)


def logged_r34_f0l_reference():
    burst_ms = []
    sel_ms = []
    for z in sorted((R34 / 'paper_windows/round34').glob('c642r34g*.zip')):
        with zipfile.ZipFile(z) as ar:
            qf = [n for n in ar.namelist() if 'queries_' in n]
            sf = [n for n in ar.namelist() if 'selected_' in n]
            if not qf or not sf:
                continue
            qs = [json.loads(l) for l in ar.read(qf[0]).splitlines()]
            ss = [json.loads(l) for l in ar.read(sf[0]).splitlines()]
            sel_qs = [q for q in qs if q.get('role') == 'selection']
            if sel_qs:
                start = sel_qs[0]['monotonic_ns']
                prev = start
                for q in sel_qs[1:]:
                    if q['monotonic_ns'] - prev > 50_000_000:
                        burst_ms.append((prev - start) / 1e6)
                        start = q['monotonic_ns']
                    prev = q['monotonic_ns']
                burst_ms.append((prev - start) / 1e6)
            prev_end = 0
            for s in ss:
                end = s['monotonic_ns']
                wqs = [q for q in sel_qs if prev_end < q['monotonic_ns'] <= end]
                prev_end = end
                if wqs:
                    span = (end - wqs[0]['monotonic_ns']) / 1e6
                    if span < 2000.0:
                        sel_ms.append(span)
    return dict(
        selection_query_bursts=dict(
            n=len(burst_ms),
            p50_ms=float(np.percentile(burst_ms, 50)) if burst_ms else None,
            p99_ms=float(np.percentile(burst_ms, 99)) if burst_ms else None,
            mean_ms=float(np.mean(burst_ms)) if burst_ms else None,
        ),
        selection_interval_to_selected=dict(
            n=len(sel_ms),
            p50_ms=float(np.percentile(sel_ms, 50)) if sel_ms else None,
            p99_ms=float(np.percentile(sel_ms, 99)) if sel_ms else None,
        ),
        note='Reference only (logged R34 online wall spans include OS scheduling and multi-attempt retries; K selection uses same-machine offline F0L benchmark).',
    )


def summarize_latency(vals):
    a = np.asarray(vals, dtype=np.float64)
    return dict(
        n=int(len(a)),
        min_ms=float(np.min(a)),
        p25_ms=float(np.percentile(a, 25)),
        p50_ms=float(np.percentile(a, 50)),
        p75_ms=float(np.percentile(a, 75)),
        p95_ms=float(np.percentile(a, 95)),
        p99_ms=float(np.percentile(a, 99)),
        max_ms=float(np.max(a)),
        mean_ms=float(np.mean(a)),
    )


def summarize_counts(vals):
    a = np.asarray(vals, dtype=np.float64)
    return dict(
        min=int(np.min(a)),
        p25=float(np.percentile(a, 25)),
        median=float(np.median(a)),
        p75=float(np.percentile(a, 75)),
        max=int(np.max(a)),
        mean=float(np.mean(a)),
        frac_ge_1=float(np.mean(a >= 1)),
        frac_ge_2=float(np.mean(a >= 2)),
    )


def main():
    grid, mask22 = build_lattice_and_mask()
    sensor_model, r1_ckpt = load_r1_checkpoint(str(CKPT), torch.device('cpu'))
    union_model = HierarchicalUnionView(sensor_model.full_model).to(torch.device('cpu')).eval()
    rt = PerSensorVisibilityRuntime(
        checkpoint_path=str(CKPT),
        reference_urdf_path=str(REF_URDF),
        self_filter_urdf_path=str(SF_URDF),
        device=torch.device('cpu'),
        q_min=Q_MIN, q_max=Q_MAX,
        allow_nominal_proposals=True,
        require_primitive_los=True,
        min_conservative_g=0.0,
        r1_bundle=(sensor_model, r1_ckpt),
    )
    rt.warmup()
    # Eagerly warm up O3 scorer once (same as online node init)
    get_scorer(rt)

    # Collect all eligible R35 AV-R moments across all 32 windows with verified RNG state
    moments = []
    skipped_no_map = 0
    total_logged = 0
    zips = sorted((R35 / 'paper_windows/round35').glob('c642r35ra*.zip'))
    for z in zips:
        tag = z.stem
        with zipfile.ZipFile(z) as ar:
            rs_files = [n for n in ar.namelist() if 'random_search_' in n]
            if not rs_files:
                continue
            rows = [json.loads(l) for l in ar.read(rs_files[0]).splitlines()]
        if not rows:
            continue
        stamps = {r['ros_ns'] for r in rows if r.get('ros_ns') is not None}
        maps = load_window_maps(tag, stamps)
        rng = np.random.RandomState(int(rows[0]['seed']))
        for r in rows:
            total_logged += 1
            state = rng.get_state()
            for att in r['choice']['attempts']:
                q_draw = rng.uniform(rt.q_min_np, rt.q_max_np)
                if not np.allclose(q_draw, att['q'], atol=1e-12):
                    raise RuntimeError(f'RNG mismatch in {tag} seq={r["sequence"]}')
                _ = rng.permutation(8)
            ros_ns = r.get('ros_ns')
            if ros_ns not in maps or r.get('branch_seed') is None:
                skipped_no_map += 1
                continue
            labels, snap_sha, pub_s, age_s = maps[ros_ns]
            occ_masked = grid[(labels == 2) & ~mask22]
            occ_raw = grid[labels == 2]
            moments.append(dict(
                tag=tag,
                sequence=int(r['sequence']),
                ros_ns=int(ros_ns),
                seed=int(r['seed']),
                points=np.asarray(r['points'], dtype=np.float64).reshape(-1, 3),
                q_ref=np.asarray(r['branch_seed'], dtype=np.float64).reshape(7),
                rng_state=state,
                occ_masked=occ_masked,
                occ_raw=occ_raw,
                snap_sha=snap_sha,
                pub_s=pub_s,
                age_s=age_s,
                av_r_found=bool(r['choice']['found']),
                av_r_poses=int(r['choice']['candidate_poses']),
                av_r_calls=int(r['choice']['filter_calls']),
            ))

    print(f'Loaded {len(moments)}/{total_logged} eligible R35 AV-R moments across {len(zips)} windows (skipped_no_map={skipped_no_map})', flush=True)

    # Benchmark F0L on the exact same moments (full waypoint decision AND generate-only)
    # Run with default CPU threads? Check both OMP_NUM_THREADS=1 (current) and report thread count.
    f0l_full_ms = []
    f0l_gen_ms = []
    for m in moments:
        rt.external_occlusion_check = make_external_checker(rt, m['occ_raw'], m['pub_s'])
        t0 = time.perf_counter_ns()
        f0l_full_decision(union_model, rt, m['points'], m['q_ref'])
        f0l_full_ms.append((time.perf_counter_ns() - t0) / 1e6)
        t1 = time.perf_counter_ns()
        rt.generate(m['points'], m['q_ref'], branch_seed_row=m['q_ref'])
        f0l_gen_ms.append((time.perf_counter_ns() - t1) / 1e6)

    f0l_full_stats = summarize_latency(f0l_full_ms)
    f0l_gen_stats = summarize_latency(f0l_gen_ms)
    print(f"F0L full_waypoint: p50={f0l_full_stats['p50_ms']:.2f}ms p99={f0l_full_stats['p99_ms']:.2f}ms mean={f0l_full_stats['mean_ms']:.2f}ms", flush=True)
    print(f"F0L generate_only: p50={f0l_gen_stats['p50_ms']:.2f}ms p99={f0l_gen_stats['p99_ms']:.2f}ms mean={f0l_gen_stats['mean_ms']:.2f}ms", flush=True)

    # Benchmark AV-O3S for K in {4, 8, 16, 32}
    k_results = {}
    for K in (4, 8, 16, 32):
        wall_ms = []
        o3_ms = []
        passing_counts = []
        pose_counts = []
        call_counts = []
        found_count = 0
        for m in moments:
            rt.external_occlusion_check = make_external_checker(rt, m['occ_raw'], m['pub_s'])
            rng = np.random.RandomState()
            rng.set_state(m['rng_state'])
            meta = dict(map_stamp_s=m['pub_s'], map_stamp_age_s=m['age_s'], map_msgs_received=1, o3_occupied_voxel_count=int(len(m['occ_masked'])))
            t0 = time.perf_counter_ns()
            ch = choose_o3s(rt, m['points'], rng, m['occ_raw'], m['q_ref'], K, o3_occupied=m['occ_masked'], map_meta=meta)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            wall_ms.append(elapsed_ms)
            o3_ms.append(ch['o3_score_wall_s'] * 1000.0)
            passing_counts.append(ch['passing_count'])
            pose_counts.append(ch['candidate_poses'])
            call_counts.append(ch['filter_calls'])
            if ch['found']:
                found_count += 1
        k_results[str(K)] = dict(
            K=K,
            pose_cap=max(K, 8 * K),
            latency=summarize_latency(wall_ms),
            o3_score_latency=summarize_latency(o3_ms),
            passing_count=summarize_counts(passing_counts),
            filter_calls=summarize_counts(call_counts),
            candidate_poses=summarize_counts(pose_counts),
            found_count=found_count,
            found_fraction=float(found_count / len(moments)),
        )
        r = k_results[str(K)]
        print(
            f"AV-O3S K={K:2d}: p50={r['latency']['p50_ms']:6.2f}ms p99={r['latency']['p99_ms']:6.2f}ms "
            f"(o3_p50={r['o3_score_latency']['p50_ms']:4.2f}ms) | "
            f"pass min={r['passing_count']['min']} p25={r['passing_count']['p25']:.1f} "
            f"med={r['passing_count']['median']:.1f} p75={r['passing_count']['p75']:.1f} "
            f"max={r['passing_count']['max']} mean={r['passing_count']['mean']:.2f} "
            f"frac>=2={r['passing_count']['frac_ge_2']:.3f} | found={found_count}/{len(moments)}",
            flush=True,
        )

    # Apply P1' K selection rule strictly using F0L full viewpoint decision p50
    f0l_p50 = f0l_full_stats['p50_ms']
    eligible_k = [K for K in (4, 8, 16, 32) if k_results[str(K)]['latency']['p50_ms'] <= f0l_p50]
    label = '匹配或快于 F0L（满足 p50 ≤ F0L p50 且通过数中位数 ≥ 2）'
    if eligible_k:
        chosen_k = max(eligible_k)
        if k_results[str(chosen_k)]['passing_count']['median'] < 2:
            ge2 = [K for K in (4, 8, 16, 32) if k_results[str(K)]['passing_count']['median'] >= 2]
            if ge2:
                chosen_k = min(ge2)
                label = '对基线有利（决策更慢）'
            else:
                chosen_k = 32
                label = '通过率低，可能接近 AV-R'
    else:
        ge2 = [K for K in (4, 8, 16, 32) if k_results[str(K)]['passing_count']['median'] >= 2]
        if ge2:
            chosen_k = min(ge2)
            label = '对基线有利（决策更慢）'
        else:
            chosen_k = 32
            label = '通过率低，可能接近 AV-R'

    # Also check what K would be selected against F0L_generate_only p50 for transparency
    eligible_gen = [K for K in (4, 8, 16, 32) if k_results[str(K)]['latency']['p50_ms'] <= f0l_gen_stats['p50_ms']]
    r34_ref = logged_r34_f0l_reference()

    bench = dict(
        wall_ns=time.time_ns(),
        python_executable=sys.executable,
        omp_num_threads=int(os.environ.get('OMP_NUM_THREADS', '0')),
        torch_num_threads=int(torch.get_num_threads()),
        moments_tested=len(moments),
        total_r35_avr_moments=total_logged,
        skipped_no_causal_map=skipped_no_map,
        windows_covered=len({m['tag'] for m in moments}),
        k_grid=[4, 8, 16, 32],
        results_by_k=k_results,
        f0l_same_machine_full_waypoint=f0l_full_stats,
        f0l_same_machine_per_sensor_generate_only=f0l_gen_stats,
        f0l_logged_r34_reference=r34_ref,
        selection=dict(
            selected_k=int(chosen_k),
            pose_cap=max(int(chosen_k), 8 * int(chosen_k)),
            label=label,
            f0l_reference_used='f0l_same_machine_full_waypoint',
            f0l_p50_ms=f0l_p50,
            selected_k_p50_ms=k_results[str(chosen_k)]['latency']['p50_ms'],
            selected_k_p99_ms=k_results[str(chosen_k)]['latency']['p99_ms'],
            selected_k_passing_median=k_results[str(chosen_k)]['passing_count']['median'],
            eligible_k_vs_f0l_full=eligible_k,
            eligible_k_vs_f0l_generate_only=eligible_gen,
        ),
        script_sha256=sha(__file__),
    )
    bench_path = OUT / 'O3S/k_benchmark.json'
    save(bench_path, bench)

    starts_file = OUT / 'windows/starts.jsonl'
    start_rows = [json.loads(l) for l in starts_file.read_text().splitlines() if l.strip()] if starts_file.is_file() else []
    formal_starts = sum(not r.get('rehearsal') for r in start_rows)
    rehearsal_starts = sum(bool(r.get('rehearsal')) for r in start_rows)
    reg_path = OUT / 'DR/o3s_k_registration.json'
    save(reg_path, dict(
        wall_ns=time.time_ns(),
        dr_id='DR-R36-O3S-K',
        selected_k=int(chosen_k),
        pose_cap=max(int(chosen_k), 8 * int(chosen_k)),
        label=label,
        rule='Max K in {4,8,16,32} with AV-O3S p50 <= F0L p50 (and median passing >= 2; fallback min K with median >= 2 or K=32).',
        f0l_p50_ms=f0l_p50,
        f0l_p99_ms=f0l_full_stats['p99_ms'],
        av_o3s_p50_ms=k_results[str(chosen_k)]['latency']['p50_ms'],
        av_o3s_p99_ms=k_results[str(chosen_k)]['latency']['p99_ms'],
        passing_median=k_results[str(chosen_k)]['passing_count']['median'],
        passing_frac_ge_2=k_results[str(chosen_k)]['passing_count']['frac_ge_2'],
        moments_tested=len(moments),
        benchmark_file=str(bench_path),
        benchmark_sha256=sha(bench_path),
        loop_semantics='Sample random poses q = rng.uniform(q_min, q_max) and sensor permutations rng.permutation(8) identically to AV-R, skipping frustum misses before geometric filter, stopping once filter_calls == K or candidate_poses == pose_cap (pose_cap = max(K, 8*K)). Guarantees 1-to-1 prefix identity with AV-R on first m filter calls and bounded termination.',
        formal_starts_at_registration=formal_starts,
        rehearsal_starts_at_registration=rehearsal_starts,
        registered_before_formal_windows=(formal_starts == 0),
    ))
    print(f"SELECTED K={chosen_k} (label={label!r}) | eligible_vs_full={eligible_k} eligible_vs_gen_only={eligible_gen}", flush=True)
    print(f"Saved {bench_path} and {reg_path}", flush=True)


if __name__ == '__main__':
    main()
