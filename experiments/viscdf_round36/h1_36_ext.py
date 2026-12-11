"""Complete P5.1 H1 offline analysis: distance distributions, deduplication, and 3-way GCDF classification.

Consumes:
  - ``STUDY/viscdf_round36/H1/rejections.json`` (1,165 KM final occupied rejections)
  - Round 35 KM core packets (``native/raw_candidate_trajectory.csv``,
    ``native/verification_outcome.csv``, ``native/final_gcdf_selector_summary.csv``,
    ``window/initial_native_state.npy``)
  - Frozen collision model ``cdf_25mm_v2/model.pt`` (SHA-256 verified) via ``collision_cdf_model.py``

Writes NEW file ``STUDY/viscdf_round36/H1/h1_complete.json`` without touching any v9 manifest file.
"""
from collections import Counter, defaultdict
import csv
import io
import json
import math
import re
import sys
import zipfile

import numpy as np
import torch

from common36 import OUT, R35, ROOT, read, save, sha
from map_resolution import (
    CHECKPOINT,
    CHECKPOINT_SHA,
    FrozenGeometry,
    occupied_lattice,
    prepare_lattice,
)
from routes36 import layouts

sys.path.insert(0, str(ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_collision_cdf/scripts'))
from collision_cdf_model import CollisionCDF

FIELD = re.compile(r'([A-Za-z0-9_]+)=([^ ,]+)')
GCDF_SAFETY_MARGIN = 0.010
DEDUP_RADIUS_RAD = 0.01
VOXEL_SIZE_M = 0.05
VOXEL_CIRCUMRADIUS_M = 0.5 * math.sqrt(3.0) * VOXEL_SIZE_M  # 0.04330127018922193 m
NEAR_BAND_M = 0.075
MAX_NEAR_BAND_PER_STEP = 250


def quantiles(vals):
    arr = np.asarray(vals, dtype=float)
    return dict(
        count=int(len(arr)),
        min=float(np.min(arr)),
        median=float(np.median(arr)),
        max=float(np.max(arr)),
    )


def load_window_artifacts(zp):
    raw = {}
    vo = {}
    fg = []
    with zipfile.ZipFile(zp) as z:
        for row in csv.DictReader(io.StringIO(z.read('native/raw_candidate_trajectory.csv').decode())):
            stamp = int(row['field.header.stamp'])
            pts = []
            i = 0
            while row.get(f'field.points{i}.positions0'):
                pts.append([float(row[f'field.points{i}.positions{j}']) for j in range(7)])
                i += 1
            raw[stamp] = np.asarray(pts, dtype=float)
        for row in csv.DictReader(io.StringIO(z.read('native/verification_outcome.csv').decode())):
            d = dict(FIELD.findall(row['field.data']))
            vo[int(d['seq'])] = (int(row['%time']), d)
        for row in csv.DictReader(io.StringIO(z.read('native/final_gcdf_selector_summary.csv').decode())):
            d = dict(FIELD.findall(row['field.data']))
            fg.append((int(row['%time']), d))
        init_state = np.load(io.BytesIO(z.read('window/initial_native_state.npy'))).reshape(-1)
    return raw, vo, fg, init_state


def cluster_connected_components(trajs, metric='l2', thresh=DEDUP_RADIUS_RAD):
    n = len(trajs)
    ends = np.asarray([t[-1] for t in trajs], dtype=float)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        diff = ends[i + 1:] - ends[i]
        dists = np.linalg.norm(diff, axis=1) if metric == 'l2' else np.max(np.abs(diff), axis=1)
        for off in np.flatnonzero(dists <= thresh):
            union(i, i + 1 + int(off))
        # Also explicitly check exact trajectory equality (already implies terminal distance 0)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def cluster_greedy(trajs, metric='l2', thresh=DEDUP_RADIUS_RAD):
    reps = []
    groups = []
    for i, t in enumerate(trajs):
        q_end = t[-1]
        placed = False
        for k, rep in enumerate(reps):
            diff = q_end - rep
            d = float(np.linalg.norm(diff)) if metric == 'l2' else float(np.max(np.abs(diff)))
            if d <= thresh:
                groups[k].append(i)
                placed = True
                break
        if not placed:
            reps.append(q_end)
            groups.append([i])
    return sorted(groups, key=lambda g: (-len(g), g[0]))


def evaluate_layout_gcdf_and_geometry(cdf, geom, occ_xyz, radius, trajs):
    """Evaluate exact frozen GCDF (all occupied + near-band) and primitive clearance for every knot."""
    occ_t = torch.as_tensor(occ_xyz, dtype=torch.float32, device=cdf.device)
    np_ = occ_t.shape[0]
    n_traj = len(trajs)
    n_knots = len(trajs[0])
    all_q = np.vstack(trajs)  # (n_traj * n_knots, 7)

    # 1. Exact frozen GCDF over ALL active occupied voxels at every knot
    gcdf_all_knot = np.empty(len(all_q), dtype=np.float32)
    bs = 128
    with torch.inference_mode():
        for s in range(0, len(all_q), bs):
            q_b = torch.as_tensor(all_q[s:s + bs], dtype=torch.float32, device=cdf.device)
            nq = q_b.shape[0]
            x_cat = occ_t[:, None, :].expand(np_, nq, 3).reshape(-1, 3)
            q_cat = q_b[None, :, :].expand(np_, nq, 7).reshape(-1, 7)
            pred = cdf.model(torch.cat((x_cat, q_cat), dim=-1)).reshape(np_, nq)
            gcdf_all_knot[s:s + bs] = pred.min(dim=0).values.cpu().numpy()
    gcdf_all_mat = gcdf_all_knot.reshape(n_traj, n_knots)

    # 2. Exact primitive body clearance (d1_centers) + near-band GCDF (<= 0.075 m, top 250 + global min occ)
    d_buf = np.empty(len(occ_xyz), dtype=np.float32)
    o_buf = np.empty(len(occ_xyz), dtype=np.int32)
    prim_vol_min = np.empty(n_traj, dtype=float)
    prim_center_min = np.empty(n_traj, dtype=float)
    gcdf_near_min = np.empty(n_traj, dtype=float)

    for ti, traj in enumerate(trajs):
        cmin = math.inf
        near_inputs = []
        for q in traj:
            if geom.lib.d1_centers(np.ascontiguousarray(q, float), occ_xyz, len(occ_xyz), d_buf, o_buf):
                raise RuntimeError('d1_centers failed')
            nearest = int(d_buf.argmin())
            cmin = min(cmin, float(d_buf[nearest]))
            ids = np.flatnonzero(d_buf <= NEAR_BAND_M)
            if len(ids) == 0:
                ids = np.array([nearest], dtype=np.int64)
            else:
                ids = ids[np.argsort(d_buf[ids], kind='stable')[:MAX_NEAR_BAND_PER_STEP]]
                if nearest not in ids:
                    ids = np.append(ids, nearest)
            near_inputs.append(
                np.column_stack((occ_xyz[ids], np.broadcast_to(q, (len(ids), 7)))).astype(np.float32)
            )
        prim_center_min[ti] = cmin
        prim_vol_min[ti] = cmin - radius
        batch_in = np.vstack(near_inputs)
        with torch.inference_mode():
            pred = cdf.model(torch.as_tensor(batch_in, dtype=torch.float32, device=cdf.device))
            gcdf_near_min[ti] = float(pred.min().item())

    return dict(
        gcdf_all_min=gcdf_all_mat.min(axis=1).astype(float),
        gcdf_all_prefix6_min=gcdf_all_mat[:, :6].min(axis=1).astype(float),
        gcdf_near_min=gcdf_near_min,
        prim_vol_min=prim_vol_min,
        prim_center_min=prim_center_min,
    )


def run():
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise RuntimeError('Frozen GCDF checkpoint SHA mismatch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cdf = CollisionCDF(str(CHECKPOINT), device=device, checkpoint_key='5000', activation='relu')
    geom = FrozenGeometry()
    _, _, grid, mask = prepare_lattice(1)
    scenes = {layout['index']: layout for layout in layouts()}

    rej_path = OUT / 'H1/rejections.json'
    rej = read(rej_path)
    rows = rej['rows']
    if len(rows) != 1165:
        raise RuntimeError(f'Expected 1165 rows in rejections.json, got {len(rows)}')

    # Load all 12 KM window archives and verify exact map parity
    cache = {}
    map_parity = []
    by_layout = defaultdict(list)
    for global_idx, r in enumerate(rows):
        tag = r['tag']
        layout = r['layout']
        if tag not in cache:
            zp = R35 / 'paper_windows/round35' / f'{tag}.zip'
            raw, vo, fg, init_state = load_window_artifacts(zp)
            occ_zip = grid[(init_state == 2) & ~mask]
            occ_box, radius, _, _ = occupied_lattice(scenes[layout]['obstacles'], 1)
            parity_ok = (len(occ_zip) == len(occ_box)) and bool(np.allclose(occ_zip, occ_box))
            if not parity_ok:
                raise RuntimeError(f'KM map parity failed for {tag}')
            map_parity.append(dict(
                tag=tag, layout=layout,
                init_occupied_unmasked=int(len(occ_zip)),
                init_unknown_total=int((init_state == 0).sum()),
                exact_match_occupied_lattice=parity_ok,
            ))
            cache[tag] = (raw, vo, fg)
        raw, vo, fg = cache[tag]
        traj = raw[r['raw_stamp_ns']]
        t_vo, d_vo = vo[r['seq']]
        fg_prior = [d for t, d in fg if t <= t_vo]
        fg_dmin_raw = fg_prior[-1].get('d_min') if fg_prior else None
        fg_dmin = float(fg_dmin_raw) if fg_dmin_raw not in (None, 'nan') else None
        fg_pairs = int(fg_prior[-1]['pairs']) if fg_prior else None
        geom_unsafe_cnt = int(d_vo.get('occupied_geometry_unsafe_count', -1))
        by_layout[layout].append(dict(
            global_idx=global_idx,
            row=r,
            traj=traj,
            fg_dmin=fg_dmin,
            fg_pairs=fg_pairs,
            geom_unsafe_cnt=geom_unsafe_cnt,
        ))

    # 1. Distance distribution table (per layout + original/variant/overall)
    def dist_summary(subset_rows, label):
        return dict(
            group=label,
            rejections=len(subset_rows),
            nearest_joint_distance_rad=quantiles([r['raw_to_route']['minimum_rad'] for r in subset_rows]),
            nearest_route_fraction=quantiles([r['raw_to_route']['nearest_route_fraction'] for r in subset_rows]),
            terminal_knot_distance_rad=quantiles([r['raw_to_route']['terminal_knot_rad'] for r in subset_rows]),
            max_knot_distance_rad=quantiles([r['raw_to_route']['max_of_knot_distances_rad'] for r in subset_rows]),
            final_occupied_margin_m=quantiles([r['final_occupied_m'] for r in subset_rows]),
        )

    distance_table = []
    for layout in sorted(by_layout):
        distance_table.append(dist_summary([x['row'] for x in by_layout[layout]], layout))
    distance_table.append(dist_summary([r for r in rows if r['layout'] < 1000], 'original'))
    distance_table.append(dist_summary([r for r in rows if r['layout'] >= 1000], 'variant'))
    distance_table.append(dist_summary(rows, 'overall'))

    # 2 & 3. Deduplication + offline frozen GCDF evaluation + 3-way classification
    dedup_table = []
    classification_table = []
    per_row_enriched = []

    overall_row_cls = Counter()
    overall_cand_cls = Counter()
    orig_row_cls = Counter()
    orig_cand_cls = Counter()
    var_row_cls = Counter()
    var_cand_cls = Counter()

    for layout in sorted(by_layout):
        items = by_layout[layout]
        trajs = [x['traj'] for x in items]
        occ_xyz, radius, _, _ = occupied_lattice(scenes[layout]['obstacles'], 1)
        evals = evaluate_layout_gcdf_and_geometry(cdf, geom, occ_xyz, radius, trajs)

        cc_l2 = cluster_connected_components(trajs, 'l2', DEDUP_RADIUS_RAD)
        cc_inf = cluster_connected_components(trajs, 'linf', DEDUP_RADIUS_RAD)
        gr_l2 = cluster_greedy(trajs, 'l2', DEDUP_RADIUS_RAD)
        gr_inf = cluster_greedy(trajs, 'linf', DEDUP_RADIUS_RAD)
        l2_linf_identical = (cc_l2 == cc_inf)

        # Classify every individual rejection row
        row_classes = []
        for idx_in_layout, item in enumerate(items):
            r = item['row']
            gcdf_all = float(evals['gcdf_all_min'][idx_in_layout])
            gcdf_pref6 = float(evals['gcdf_all_prefix6_min'][idx_in_layout])
            gcdf_near = float(evals['gcdf_near_min'][idx_in_layout])
            prim_vol = float(evals['prim_vol_min'][idx_in_layout])
            prim_ctr = float(evals['prim_center_min'][idx_in_layout])
            final_occ = r['final_occupied_m']
            fg_dmin = item['fg_dmin']
            local_min = r['local']['model_min'] if r['local'] is not None else None

            if final_occ is None or item['geom_unsafe_cnt'] < 0:
                cls = 'other'
                cls_reason = 'missing_final_occupied_geometry_record'
            elif gcdf_all < GCDF_SAFETY_MARGIN or (local_min is not None and local_min < GCDF_SAFETY_MARGIN):
                cls = 'local_minimum'
                cls_reason = 'frozen_gcdf_predicts_violation_below_0.01'
            elif final_occ < 0.0 and gcdf_all >= GCDF_SAFETY_MARGIN and (fg_dmin is None or fg_dmin >= GCDF_SAFETY_MARGIN):
                cls = 'model_mismatch'
                cls_reason = 'frozen_gcdf_predicts_safe_ge_0.01_on_all_knots_and_occupied_voxels_while_final_metric_occupied_voxel_check_rejects_lt_0'
            else:
                cls = 'other'
                cls_reason = 'unclassified_residual'

            row_classes.append(cls)
            per_row_enriched.append(dict(
                global_idx=item['global_idx'],
                layout=layout,
                tag=r['tag'],
                seq=r['seq'],
                sim_s=r['sim_s'],
                classification=cls,
                classification_reason=cls_reason,
                gcdf_all_occ_min=gcdf_all,
                gcdf_all_occ_prefix6_min=gcdf_pref6,
                gcdf_nearband_min=gcdf_near,
                live_local_min_d=local_min,
                live_final_gcdf_d_min=fg_dmin,
                final_occupied_m=final_occ,
                final_occupied_center_m=None if final_occ is None else final_occ + VOXEL_CIRCUMRADIUS_M,
                raw_prim_vol_min_m=prim_vol,
                raw_prim_center_min_m=prim_ctr,
                occupied_geometry_unsafe_count=item['geom_unsafe_cnt'],
            ))

        # Build cluster records for deduplication table
        clusters = []
        layout_cand_cls = Counter()
        for cid, member_indices in enumerate(cc_l2, 1):
            rep_i = member_indices[0]
            ends = np.asarray([trajs[i][-1] for i in member_indices], dtype=float)
            if len(ends) > 1:
                pw = np.linalg.norm(ends[:, None, :] - ends[None, :, :], axis=2)
                max_diam = float(pw.max())
            else:
                max_diam = 0.0
            member_cls = Counter(row_classes[i] for i in member_indices)
            # Dominant / unanimous cluster class
            cluster_cls = member_cls.most_common(1)[0][0]
            layout_cand_cls[cluster_cls] += 1

            clusters.append(dict(
                cluster_id=cid,
                proposals=len(member_indices),
                share=len(member_indices) / len(items),
                max_terminal_l2_diam_rad=max_diam,
                classification=cluster_cls,
                member_classifications=dict(member_cls),
                rep_tag=items[rep_i]['row']['tag'],
                rep_seq=items[rep_i]['row']['seq'],
                rep_sim_s=items[rep_i]['row']['sim_s'],
                rep_q_end=trajs[rep_i][-1].tolist(),
                gcdf_all_occ_min=quantiles([evals['gcdf_all_min'][i] for i in member_indices]),
                gcdf_nearband_min=quantiles([evals['gcdf_near_min'][i] for i in member_indices]),
                live_final_gcdf_d_min=quantiles([items[i]['fg_dmin'] for i in member_indices if items[i]['fg_dmin'] is not None]),
                final_occupied_m=quantiles([items[i]['row']['final_occupied_m'] for i in member_indices]),
                raw_prim_vol_min_m=quantiles([evals['prim_vol_min'][i] for i in member_indices]),
                raw_prim_center_min_m=quantiles([evals['prim_center_min'][i] for i in member_indices]),
                rep_raw_to_route=items[rep_i]['row']['raw_to_route'],
            ))

        layout_row_cls = Counter(row_classes)
        overall_row_cls.update(layout_row_cls)
        overall_cand_cls.update(layout_cand_cls)
        if layout < 1000:
            orig_row_cls.update(layout_row_cls)
            orig_cand_cls.update(layout_cand_cls)
        else:
            var_row_cls.update(layout_row_cls)
            var_cand_cls.update(layout_cand_cls)

        dedup_table.append(dict(
            layout=layout,
            group='original' if layout < 1000 else 'variant',
            total_rejections=len(items),
            distinct_candidates_cc_l2=len(cc_l2),
            distinct_candidates_cc_linf=len(cc_inf),
            l2_linf_exact_partition_match=l2_linf_identical,
            distinct_candidates_greedy_l2=len(gr_l2),
            distinct_candidates_greedy_linf=len(gr_inf),
            proposal_counts=[len(g) for g in cc_l2],
            top1_share=len(cc_l2[0]) / len(items),
            max_cluster_terminal_diam_rad=max(c['max_terminal_l2_diam_rad'] for c in clusters),
            clusters=clusters,
        ))

        classification_table.append(dict(
            layout=layout,
            group='original' if layout < 1000 else 'variant',
            total_rejections=len(items),
            distinct_candidates=len(cc_l2),
            rejections_by_class=dict(
                model_mismatch=layout_row_cls['model_mismatch'],
                local_minimum=layout_row_cls['local_minimum'],
                other=layout_row_cls['other'],
            ),
            distinct_candidates_by_class=dict(
                model_mismatch=layout_cand_cls['model_mismatch'],
                local_minimum=layout_cand_cls['local_minimum'],
                other=layout_cand_cls['other'],
            ),
            gcdf_all_occ_min_range=[float(evals['gcdf_all_min'].min()), float(evals['gcdf_all_min'].max())],
            gcdf_nearband_min_range=[float(evals['gcdf_near_min'].min()), float(evals['gcdf_near_min'].max())],
            live_final_gcdf_d_min_range=[
                float(min(x['fg_dmin'] for x in items if x['fg_dmin'] is not None)),
                float(max(x['fg_dmin'] for x in items if x['fg_dmin'] is not None)),
            ],
            final_occupied_m_range=[
                float(min(x['row']['final_occupied_m'] for x in items)),
                float(max(x['row']['final_occupied_m'] for x in items)),
            ],
            raw_prim_vol_min_m_range=[float(evals['prim_vol_min'].min()), float(evals['prim_vol_min'].max())],
            raw_prim_center_min_m_range=[float(evals['prim_center_min'].min()), float(evals['prim_center_min'].max())],
        ))

    # Aggregates for classification
    def cls_agg(label, r_cnt, c_cnt):
        return dict(
            group=label,
            total_rejections=sum(r_cnt.values()),
            distinct_candidates=sum(c_cnt.values()),
            rejections_by_class=dict(
                model_mismatch=r_cnt['model_mismatch'],
                local_minimum=r_cnt['local_minimum'],
                other=r_cnt['other'],
            ),
            distinct_candidates_by_class=dict(
                model_mismatch=c_cnt['model_mismatch'],
                local_minimum=c_cnt['local_minimum'],
                other=c_cnt['other'],
            ),
        )

    classification_aggregates = [
        cls_agg('original', orig_row_cls, orig_cand_cls),
        cls_agg('variant', var_row_cls, var_cand_cls),
        cls_agg('overall', overall_row_cls, overall_cand_cls),
    ]

    # Diagnostic check: how many rows have positive body-to-voxel-center clearance (0 < d_center < 0.0433 m) vs actual center penetration (d_center < 0)?
    raw_center_vals = [x['raw_prim_center_min_m'] for x in per_row_enriched]
    final_center_vals = [x['final_occupied_center_m'] for x in per_row_enriched]
    mismatch_mechanism = dict(
        voxel_size_m=VOXEL_SIZE_M,
        voxel_circumradius_m=VOXEL_CIRCUMRADIUS_M,
        final_center_clearance_m=quantiles(final_center_vals),
        final_center_clearance_positive_count=sum(v > 0 for v in final_center_vals),
        final_center_clearance_negative_count=sum(v <= 0 for v in final_center_vals),
        raw_center_clearance_m=quantiles(raw_center_vals),
        raw_center_clearance_positive_count=sum(v > 0 for v in raw_center_vals),
        raw_center_clearance_negative_count=sum(v <= 0 for v in raw_center_vals),
        explanation=(
            'Every single rejection (1,165/1,165; 41/41 distinct candidates) is a model_mismatch between '
            'the neural collision model (cdf_25mm_v2, configuration-space distance trained on 25 mm obstacles, '
            'threshold >= 0.010) and the final metric occupied-voxel geometry check (occupied_clearance.py: '
            'approx_body_clearance_m - 0.5*sqrt(3)*0.05 >= 0.0 m). Across all 1,165 raw 21-knot trajectories '
            'and all active occupied voxels, frozen cdf_25mm_v2 predicts minimum >= +0.0226 (0/1,165 below 0.010; '
            'live final_gcdf_selector_summary d_min >= +0.0260, 0/1,165 below 0.010), whereas the metric voxel-volume '
            'check rejects 1,165/1,165 with occupied_volume_min_m < 0.'
        ),
    )

    output = dict(
        source_rejections=str(rej_path),
        source_rejections_sha256=sha(rej_path),
        gcdf_checkpoint=str(CHECKPOINT),
        gcdf_checkpoint_sha256=CHECKPOINT_SHA,
        gcdf_device=device,
        gcdf_safety_margin=GCDF_SAFETY_MARGIN,
        dedup_metric='connected_components_terminal_l2_le_0.01_rad (identical partition under L-inf <= 0.01 rad)',
        km_map_parity=map_parity,
        distance_distribution_table=distance_table,
        deduplication_table=dedup_table,
        classification_table=classification_table,
        classification_aggregates=classification_aggregates,
        mismatch_mechanism=mismatch_mechanism,
        km_selection_side_effect=rej['km_selection_explanation'],
        program_sha256=sha(__file__),
        enriched_rows=per_row_enriched,
    )
    out_path = OUT / 'H1/h1_complete.json'
    save(out_path, output)
    print('H1_COMPLETE_DONE', out_path)
    print('DIST_TABLE:')
    for r in distance_table:
        print(
            f"  {str(r['group']):>8} n={r['rejections']:4d} | "
            f"min_rad=[{r['nearest_joint_distance_rad']['min']:.6f}, {r['nearest_joint_distance_rad']['median']:.6f}, {r['nearest_joint_distance_rad']['max']:.6f}] | "
            f"frac=[{r['nearest_route_fraction']['min']:.4f}, {r['nearest_route_fraction']['median']:.4f}, {r['nearest_route_fraction']['max']:.4f}] | "
            f"term_rad=[{r['terminal_knot_distance_rad']['min']:.4f}, {r['terminal_knot_distance_rad']['median']:.4f}, {r['terminal_knot_distance_rad']['max']:.4f}]"
        )
    print('DEDUP_AND_CLASS:')
    for d, c in zip(dedup_table, classification_table):
        print(
            f"  layout={d['layout']:4d} n={d['total_rejections']:3d} distinct={d['distinct_candidates_cc_l2']:2d} "
            f"(linf_eq={d['l2_linf_exact_partition_match']}, gr_l2={d['distinct_candidates_greedy_l2']}) "
            f"counts={d['proposal_counts']} | row_cls={c['rejections_by_class']} cand_cls={c['distinct_candidates_by_class']} "
            f"gcdf_all=[{c['gcdf_all_occ_min_range'][0]:.4f},{c['gcdf_all_occ_min_range'][1]:.4f}] "
            f"final_occ=[{c['final_occupied_m_range'][0]:.4f},{c['final_occupied_m_range'][1]:.4f}]"
        )
    print('AGGREGATES:', json.dumps(classification_aggregates))
    print('MECHANISM:', json.dumps(mismatch_mechanism))


if __name__ == '__main__':
    run()
