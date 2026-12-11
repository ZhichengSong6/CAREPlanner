"""Offline equivalence test: frozen AV-R (AVX_final) vs AV-O3S (AV-O3S/tree) at registered K."""
import argparse
import gzip
import hashlib
import importlib.util
import json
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
R35 = STUDY / 'viscdf_round35'
OUT = STUDY / 'viscdf_round36'
AVX_SCRIPTS = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_visibility_cdf/scripts'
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

from common36 import read, save, sha
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
from validate_visibility_oracle import fk_transform, DEFAULT_JOINT_NAMES
from occupied_occlusion import first_blocker
from map_codec29 import decode
from snapshot_decoder import native_state
import random_view_search as o3s_search
from o3s_scoring import get_scorer

# Load frozen AV-R random_view_search.py separately from AVX_final/tree
spec = importlib.util.spec_from_file_location('frozen_avr_random_view_search', AVX_SCRIPTS / 'random_view_search.py')
avr_search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(avr_search)

Q_MIN = [-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20]
Q_MAX = [3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20]


def cand_hash(q, sid=None):
    payload = json.dumps(
        dict(q=[float(x) for x in q], sid=None if sid is None else int(sid)),
        separators=(',', ':'),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def extract_filter_hashes(choice):
    out = []
    for att in choice['attempts']:
        for h in att['heads']:
            out.append(cand_hash(att['q'], h['sensor_id']))
    return out


def extract_passing_hashes(choice):
    out = []
    for att in choice['attempts']:
        for h in att['heads']:
            if any(h['point_passes']):
                out.append(cand_hash(att['q'], h['sensor_id']))
    return out


def extract_pose_hashes(choice):
    return [cand_hash(att['q']) for att in choice['attempts']]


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
            out[t_ns] = (native_state(data, pub), float(pub) * 1e-9, float(t_ns - pub) * 1e-9)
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


def main(k_override=None):
    reg = read(OUT / 'DR/o3s_k_registration.json')
    K = int(reg['selected_k'] if k_override is None else k_override)
    grid, mask22 = build_lattice_and_mask()
    rt = PerSensorVisibilityRuntime(
        checkpoint_path=str(CKPT),
        reference_urdf_path=str(REF_URDF),
        self_filter_urdf_path=str(SF_URDF),
        device=torch.device('cpu'),
        q_min=Q_MIN, q_max=Q_MAX,
        allow_nominal_proposals=True,
        require_primitive_los=True,
        min_conservative_g=0.0,
    )
    get_scorer(rt)

    zips = sorted((R35 / 'paper_windows/round35').glob('c642r35ra*.zip'))
    moments = []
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
            state = rng.get_state()
            for att in r['choice']['attempts']:
                q_draw = rng.uniform(rt.q_min_np, rt.q_max_np)
                if not np.allclose(q_draw, att['q'], atol=1e-12):
                    raise RuntimeError(f'RNG mismatch in {tag} seq={r["sequence"]}')
                _ = rng.permutation(8)
            ros_ns = r.get('ros_ns')
            if ros_ns not in maps or r.get('branch_seed') is None:
                continue
            labels, pub_s, age_s = maps[ros_ns]
            moments.append(dict(
                tag=tag,
                sequence=int(r['sequence']),
                ros_ns=int(ros_ns),
                points=np.asarray(r['points'], dtype=np.float64).reshape(-1, 3),
                q_ref=np.asarray(r['branch_seed'], dtype=np.float64).reshape(7),
                rng_state=state,
                occ_masked=grid[(labels == 2) & ~mask22],
                occ_raw=grid[labels == 2],
                pub_s=pub_s,
                age_s=age_s,
            ))

    prefix_filter_ok = 0
    prefix_pose_ok = 0
    superset_filter_ok = 0
    superset_passing_ok = 0
    disabled_exact_ok = 0
    avr_found = 0
    o3s_found = 0
    both_found = 0
    o3s_found_avr_not = 0
    selected_differs_all = 0
    selected_differs_when_both_found = 0
    sample_rows = []

    for m in moments:
        rt.external_occlusion_check = make_external_checker(rt, m['occ_raw'], m['pub_s'])

        rng_avr = np.random.RandomState()
        rng_avr.set_state(m['rng_state'])
        ch_avr = avr_search.choose(rt, m['points'], rng_avr, m['occ_raw'])

        # Check AV-O3S tree's choose() (when CARE_AV_O3S_ENABLED=false) is bit-identical to frozen AV-R
        rng_off = np.random.RandomState()
        rng_off.set_state(m['rng_state'])
        ch_off = o3s_search.choose(rt, m['points'], rng_off, m['occ_raw'])
        off_ok = (
            ch_off['found'] == ch_avr['found']
            and ch_off['selected_sensor'] == ch_avr['selected_sensor']
            and ch_off['q'] == ch_avr['q']
            and extract_filter_hashes(ch_off) == extract_filter_hashes(ch_avr)
            and extract_pose_hashes(ch_off) == extract_pose_hashes(ch_avr)
        )
        if off_ok:
            disabled_exact_ok += 1

        rng_o3s = np.random.RandomState()
        rng_o3s.set_state(m['rng_state'])
        meta = dict(map_stamp_s=m['pub_s'], map_stamp_age_s=m['age_s'], map_msgs_received=1, o3_occupied_voxel_count=int(len(m['occ_masked'])))
        ch_o3s = o3s_search.choose_o3s(rt, m['points'], rng_o3s, m['occ_raw'], m['q_ref'], K, o3_occupied=m['occ_masked'], map_meta=meta)

        avr_f = extract_filter_hashes(ch_avr)
        o3s_f = extract_filter_hashes(ch_o3s)
        avr_p = extract_pose_hashes(ch_avr)
        o3s_p = extract_pose_hashes(ch_o3s)
        avr_pass = extract_passing_hashes(ch_avr)
        o3s_pass = extract_passing_hashes(ch_o3s)

        m_calls = len(avr_f)
        m_poses = len(avr_p)
        pf_match = (o3s_f[:m_calls] == avr_f)
        pp_match = (o3s_p[:m_poses] == avr_p)
        sf_match = set(avr_f).issubset(set(o3s_f))
        sp_match = set(avr_pass).issubset(set(o3s_pass))

        if pf_match:
            prefix_filter_ok += 1
        if pp_match:
            prefix_pose_ok += 1
        if sf_match:
            superset_filter_ok += 1
        if sp_match:
            superset_passing_ok += 1

        avr_sel = cand_hash(ch_avr['q'], ch_avr['selected_sensor']) if ch_avr['found'] else None
        o3s_sel = cand_hash(ch_o3s['q'], ch_o3s['selected_sensor']) if ch_o3s['found'] else None
        differs = (avr_sel != o3s_sel)
        if ch_avr['found']:
            avr_found += 1
        if ch_o3s['found']:
            o3s_found += 1
        if ch_avr['found'] and ch_o3s['found']:
            both_found += 1
            if differs:
                selected_differs_when_both_found += 1
        if (not ch_avr['found']) and ch_o3s['found']:
            o3s_found_avr_not += 1
        if differs:
            selected_differs_all += 1

        sample_rows.append(dict(
            tag=m['tag'],
            sequence=m['sequence'],
            avr_poses=m_poses,
            avr_filter_calls=m_calls,
            o3s_poses=len(o3s_p),
            o3s_filter_calls=len(o3s_f),
            o3s_passing_count=ch_o3s['passing_count'],
            o3s_selected_idx=ch_o3s['selected_idx'],
            prefix_filter_match=pf_match,
            prefix_pose_match=pp_match,
            superset_filter_match=sf_match,
            superset_passing_match=sp_match,
            avr_found=ch_avr['found'],
            o3s_found=ch_o3s['found'],
            selected_differs=differs,
        ))

    n = len(moments)
    passed = (
        n >= 30
        and prefix_filter_ok == n
        and prefix_pose_ok == n
        and superset_filter_ok == n
        and superset_passing_ok == n
        and disabled_exact_ok == n
    )
    report = dict(
        wall_ns=time.time_ns(),
        qualified=passed,
        selected_k=K,
        pose_cap=max(K, 8 * K),
        moments_tested=n,
        windows_covered=len({m['tag'] for m in moments}),
        prefix_filter_match_count=prefix_filter_ok,
        prefix_pose_match_count=prefix_pose_ok,
        superset_candidate_match_count=superset_filter_ok,
        superset_passing_match_count=superset_passing_ok,
        o3s_disabled_exact_avr_match_count=disabled_exact_ok,
        avr_found_count=avr_found,
        o3s_found_count=o3s_found,
        both_found_count=both_found,
        o3s_found_when_avr_failed_count=o3s_found_avr_not,
        selected_differs_all_count=selected_differs_all,
        selected_differs_all_pct=100.0 * selected_differs_all / n if n else 0.0,
        selected_differs_when_both_found_count=selected_differs_when_both_found,
        selected_differs_when_both_found_pct=(
            100.0 * selected_differs_when_both_found / both_found if both_found else 0.0
        ),
        frozen_avr_search_sha256=sha(AVX_SCRIPTS / 'random_view_search.py'),
        avo3s_search_sha256=sha(O3S_SCRIPTS / 'random_view_search.py'),
        script_sha256=sha(__file__),
        per_moment=sample_rows,
    )
    out_path = OUT / 'O3S/offline_equivalence.json'
    save(out_path, report)
    print(
        f"OFFLINE EQUIVALENCE passed={passed} K={K} n={n} | "
        f"prefix_filter={prefix_filter_ok}/{n} prefix_pose={prefix_pose_ok}/{n} "
        f"superset_filter={superset_filter_ok}/{n} superset_passing={superset_passing_ok}/{n} "
        f"disabled_exact={disabled_exact_ok}/{n} | "
        f"differs_all={selected_differs_all}/{n} ({report['selected_differs_all_pct']:.1f}%) "
        f"differs_both_found={selected_differs_when_both_found}/{both_found} ({report['selected_differs_when_both_found_pct']:.1f}%) "
        f"o3s_found_avr_failed={o3s_found_avr_not}",
        flush=True,
    )
    if not passed:
        raise SystemExit(2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=None)
    args = ap.parse_args()
    main(args.k)
