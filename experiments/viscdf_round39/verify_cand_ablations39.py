#!/usr/bin/env python3
"""Offline equivalence & binary/source parity verification for Round 39 Cand-AV-{R,O3S,G}.

Proves:
  1. All 3 builds (Cand-AV-R, Cand-AV-O3S, Cand-AV-G) have 26/26 C++ binaries
     byte-identical to frozen F3a' (22cdd037...).
  2. Cand-AV-R & Cand-AV-G have 0 source diffs vs F3a' (differ solely in runtime switches
     while keeping CARE_P2_OCCUPIED_METRIC_QP=true and p2_trust_region_fix=true).
  3. Cand-AV-O3S differs from F3a' in ONLY the 8 whitelisted AV-O3S viewpoint-scoring
     files (0 out-of-scope diffs), all 8 byte-identical to frozen AV-O3S, reusing prebuilt
     care_a1_5adbb19e41f9ddc4d481.so (b69fb2e7...) with 0 c++ invocations at runtime.
  4. Offline behavioral equivalence on >= 30 Round 35 AV-R moments:
       - Cand-AV-O3S (K=4) matches frozen AV-O3S (K=4) 100% bit-for-bit on candidate sets,
         candidate_scores, selected_idx, selected_sensor, q, and VisCDF_queries==0.
       - Cand-AV-R matches frozen AV-R 100% bit-for-bit (poses<=4, calls<=4, VisCDF_queries==0).
       - Prebuilt .so loaded directly without invoking c++ compiler.
"""
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CARE_VISCDF_AUDIT_LOG'] = 'false'

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
R35 = STUDY / 'viscdf_round35'
R36 = STUDY / 'viscdf_round36'
R38 = STUDY / 'viscdf_round38'
OUT = STUDY / 'viscdf_round39'
TMP = ROOT / '.runtime_tmp/viscdf_round39'
BEIJING = timezone(timedelta(hours=8))

F3AP_MANIFEST = R38 / 'c/native_F3ap_scope2.json'
F3AP_TREE = ROOT / '.runtime_tmp/viscdf_round38/F3a_prime/tree'
AVO3S_MANIFEST = R36 / 'c/native_AV-O3S_scope2.json'
AVO3S_TREE = ROOT / '.runtime_tmp/viscdf_round36/AV-O3S/tree'
AVO3S_CACHE = ROOT / '.runtime_tmp/viscdf_round36/AV-O3S/native_geometry'
AVX_SCRIPTS = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_visibility_cdf/scripts'

CAND_O3S_TREE = TMP / 'Cand-AV-O3S/tree'
CAND_O3S_SCRIPTS = CAND_O3S_TREE / 'src/care_visibility_cdf/scripts'
CAND_O3S_CACHE = TMP / 'Cand-AV-O3S/native_geometry'
CAND_AVR_SCRIPTS = TMP / 'Cand-AV-R/tree/src/care_visibility_cdf/scripts'
AVO3S_SCRIPTS = AVO3S_TREE / 'src/care_visibility_cdf/scripts'

MASK_FILE = STUDY / '612_round11/b/phase_e_fixed_mount_voxels.json'
CKPT = ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
REF_URDF = F3AP_TREE / 'src/arm_description/urdf/Arm.urdf'
SF_URDF = F3AP_TREE / 'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'

os.environ['CARE_FIXED_MASK_FILE'] = str(MASK_FILE)
os.environ['CARE_ETP_NATIVE_CACHE'] = str(CAND_O3S_CACHE)

for p in (
    str(WT / 'experiments/viscdf_round39'),
    str(WT / 'experiments/viscdf_round35'),
    str(WT / 'experiments/viscdf_round32'),
    str(CAND_O3S_SCRIPTS),
    '/opt/ros/noetic/lib/python3/dist-packages',
):
    if p not in sys.path:
        sys.path.append(p)

from build_cand_ablations39 import (
    O3S_WHITELIST_8,
    PROTECTED_ZERO_DIFF_VS_F3AP,
    diff_trees,
    read_json,
    save_json,
    sha,
    verify_binaries_identical_to_f3ap,
    verify_manifest_source_invariants,
    verify_protected_zero_diff,
)
from map_codec29 import decode
from snapshot_decoder import native_state

Q_MIN = [-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20]
Q_MAX = [3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20]


def beijing_now() -> str:
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')


def cand_hash(q, sid=None):
    payload = json.dumps(
        dict(q=[float(x) for x in q], sid=None if sid is None else int(sid)),
        separators=(',', ':'),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def extract_filter_hashes(choice):
    return [
        cand_hash(att['q'], h['sensor_id'])
        for att in choice['attempts']
        for h in att['heads']
    ]


def extract_passing_hashes(choice):
    return [
        cand_hash(att['q'], h['sensor_id'])
        for att in choice['attempts']
        for h in att['heads']
        if any(h['point_passes'])
    ]


def extract_pose_hashes(choice):
    return [cand_hash(att['q']) for att in choice['attempts']]


def build_lattice_and_mask():
    shape = (38, 38, 23)
    ids = np.indices(shape).reshape(3, -1).T
    grid = np.array([-0.95, -0.95, 0.0], dtype=np.float64) + ids * 0.05
    mask_data = json.loads(MASK_FILE.read_text(encoding='utf-8'))
    mask3 = np.zeros(shape, dtype=bool)
    for item in mask_data['voxels']:
        ix, iy, iz = item['index']
        mask3[int(ix), int(iy), int(iz)] = True
    return grid, mask3.reshape(-1)


def load_window_maps(tag, stamps):
    audit = R35 / 'decision_audit' / tag
    index = json.loads((audit / 'consumed_float_maps.index.json').read_text(encoding='utf-8'))['rows']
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


def make_external_checker(rt, occupied, map_stamp_s, fk_transform, DEFAULT_JOINT_NAMES, first_blocker):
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


def load_isolated_o3s_bundle(scripts_dir: Path, cache_dir: Path, label: str):
    """Load an isolated (random_view_search, O3Scorer) pair from scripts_dir with cache_dir.

    Patches subprocess.run during Oracle construction so any accidental c++ invocation
    fails closed immediately.
    """
    saved_cache = os.environ.get('CARE_ETP_NATIVE_CACHE')
    saved_sys_path = list(sys.path)
    saved_mods = {
        name: sys.modules.pop(name, None)
        for name in (
            'etp_geometry_paths',
            'etp_geometry_oracle',
            'etp_batch_gain',
            'o3s_scoring',
            'random_view_search',
        )
    }
    orig_subproc_run = subprocess.run
    cpp_calls = []

    def forbid_cpp(*args, **kwargs):
        cpp_calls.append(args)
        raise RuntimeError(f'Forbidden runtime subprocess/c++ call in {label}: {args}')

    try:
        os.environ['CARE_ETP_NATIVE_CACHE'] = str(cache_dir)
        sys.path.insert(0, str(scripts_dir))
        subprocess.run = forbid_cpp

        def _load(mod_name: str, file_name: str):
            spec = importlib.util.spec_from_file_location(mod_name, scripts_dir / file_name)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod

        _load('etp_geometry_paths', 'etp_geometry_paths.py')
        _load('etp_geometry_oracle', 'etp_geometry_oracle.py')
        _load('etp_batch_gain', 'etp_batch_gain.py')
        o3s_mod = _load('o3s_scoring', 'o3s_scoring.py')
        rvs_mod = _load('random_view_search', 'random_view_search.py')
        scorer = o3s_mod.O3Scorer()
        return rvs_mod, o3s_mod, scorer, len(cpp_calls)
    finally:
        subprocess.run = orig_subproc_run
        sys.path[:] = saved_sys_path
        for name, old in saved_mods.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
        if saved_cache is None:
            os.environ.pop('CARE_ETP_NATIVE_CACHE', None)
        else:
            os.environ['CARE_ETP_NATIVE_CACHE'] = saved_cache


def load_module_direct(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_static_parity() -> dict:
    f3ap_sha = sha(F3AP_MANIFEST)
    f3ap = read_json(F3AP_MANIFEST)
    avo3s = read_json(AVO3S_MANIFEST)
    f3ap_bins = f3ap['binaries']
    summary = {}

    for name, expected_diffs in (
        ('Cand-AV-R', []),
        ('Cand-AV-G', []),
        ('Cand-AV-O3S', sorted(O3S_WHITELIST_8)),
    ):
        mpath = OUT / 'c' / f'native_{name}_scope2.json'
        m = read_json(mpath)
        msha = sha(mpath)
        tree = Path(m['source_tree'])
        native_dir = tree.parent / 'native'

        assert m['mode'] == name
        assert m['parent_f3ap_manifest_sha256'] == f3ap_sha
        assert m['p2_occupied_metric_qp'] is True
        assert m['p2_trust_region_fix'] is True
        assert abs(float(m['p2_final_iter_trust_rad']) - 0.015) < 1e-12
        assert m['binaries'] == f3ap_bins

        bin_rows = verify_binaries_identical_to_f3ap(f3ap_bins, native_dir)
        assert len(bin_rows) == 26 and all(r['identical_to_F3ap'] for r in bin_rows)
        verify_manifest_source_invariants(m, tree)
        prot = verify_protected_zero_diff(F3AP_TREE, tree)

        diffs, scanned = diff_trees(F3AP_TREE, tree)
        out_of_scope = sorted(set(diffs) - set(expected_diffs))
        missing_expected = sorted(set(expected_diffs) - set(diffs))
        assert not out_of_scope and not missing_expected, (
            f'{name} tree diff mismatch: out_of_scope={out_of_scope}, missing={missing_expected}'
        )

        extra = {}
        if name == 'Cand-AV-O3S':
            assert m['av_o3s_k'] == 4
            assert m['av_o3s_pose_cap'] == 32
            assert m['av_o3s_omp_num_threads'] == 1
            for rel in O3S_WHITELIST_8:
                assert sha(tree / rel) == sha(AVO3S_TREE / rel), f'{rel} differs from frozen AV-O3S'
            so_path = Path(m['av_o3s_o3_library'])
            assert sha(so_path) == avo3s['av_o3s_o3_library_sha256']
            extra = dict(
                av_o3s_k=4,
                av_o3s_pose_cap=32,
                o3_library_sha256=sha(so_path),
                o3_library_matches_frozen_AV_O3S=True,
                all_8_whitelisted_files_byte_identical_to_frozen_AV_O3S=True,
            )

        summary[name] = dict(
            manifest_path=str(mpath),
            manifest_sha256=msha,
            source_tree=str(tree),
            p2_occupied_metric_qp=True,
            p2_trust_region_fix=True,
            cpp_binaries_identical_to_F3ap='26/26',
            source_diffs_vs_F3ap=len(diffs),
            modified_files_vs_F3ap=diffs,
            out_of_scope_diffs_vs_F3ap=0,
            full_tree_files_scanned=scanned,
            protected_zero_diff_count=len(prot),
            **extra,
        )
    return summary


def main():
    static = verify_static_parity()

    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from validate_visibility_oracle import fk_transform, DEFAULT_JOINT_NAMES
    from occupied_occlusion import first_blocker

    # Load isolated O3S bundles (Cand-AV-O3S vs frozen AV-O3S) with c++ compiler forbidden
    cand_o3s_rvs, _, cand_o3s_scorer, cand_cpp_calls = load_isolated_o3s_bundle(
        CAND_O3S_SCRIPTS, CAND_O3S_CACHE, 'Cand-AV-O3S'
    )
    frozen_o3s_rvs, _, frozen_o3s_scorer, frozen_cpp_calls = load_isolated_o3s_bundle(
        AVO3S_SCRIPTS, AVO3S_CACHE, 'AV-O3S'
    )
    cand_avr_rvs = load_module_direct('cand_avr_rvs', CAND_AVR_SCRIPTS / 'random_view_search.py')
    frozen_avr_rvs = load_module_direct('frozen_avr_rvs', AVX_SCRIPTS / 'random_view_search.py')

    assert cand_cpp_calls == 0 and frozen_cpp_calls == 0

    grid, mask22 = build_lattice_and_mask()
    rt = PerSensorVisibilityRuntime(
        checkpoint_path=str(CKPT),
        reference_urdf_path=str(REF_URDF),
        self_filter_urdf_path=str(SF_URDF),
        device=torch.device('cpu'),
        q_min=Q_MIN,
        q_max=Q_MAX,
        allow_nominal_proposals=True,
        require_primitive_los=True,
        min_conservative_g=0.0,
    )

    # Wrap rt.model.forward to prove 0 VisCDF queries during selection
    model_forward_calls = [0]
    orig_forward = rt.model.forward

    def counted_forward(*args, **kwargs):
        model_forward_calls[0] += 1
        return orig_forward(*args, **kwargs)

    rt.model.forward = counted_forward

    # Load Round 35 AV-R moments (same corpus as R36 verify_o3s_equivalence.py)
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

    K = 4
    pose_cap = 32
    n = len(moments)
    assert n >= 30, f'Expected >= 30 Round 35 AV-R moments, got {n}'

    o3s_bit_exact = 0
    o3s_budget_ok = 0
    o3s_viscdf_zero = 0
    o3s_found_count = 0
    o3s_scored_total = 0

    avr_bit_exact = 0
    avr_budget_ok = 0
    avr_viscdf_zero = 0

    o3s_disabled_exact = 0
    prefix_superset_ok = 0
    per_moment_rows = []

    for m in moments:
        rt.external_occlusion_check = make_external_checker(
            rt, m['occ_raw'], m['pub_s'], fk_transform, DEFAULT_JOINT_NAMES, first_blocker
        )
        meta = dict(
            map_stamp_s=m['pub_s'],
            map_stamp_age_s=m['age_s'],
            map_msgs_received=1,
            o3_occupied_voxel_count=int(len(m['occ_masked'])),
        )

        # 1. Cand-AV-O3S (K=4)
        rt._o3s_scorer = cand_o3s_scorer
        q_before = model_forward_calls[0]
        rng1 = np.random.RandomState()
        rng1.set_state(m['rng_state'])
        ch_cand_o3s = cand_o3s_rvs.choose_o3s(
            rt, m['points'], rng1, m['occ_raw'], m['q_ref'], K,
            o3_occupied=m['occ_masked'], map_meta=meta,
        )
        cand_o3s_vqueries = model_forward_calls[0] - q_before

        # 2. Frozen AV-O3S (K=4)
        rt._o3s_scorer = frozen_o3s_scorer
        rng2 = np.random.RandomState()
        rng2.set_state(m['rng_state'])
        ch_froz_o3s = frozen_o3s_rvs.choose_o3s(
            rt, m['points'], rng2, m['occ_raw'], m['q_ref'], K,
            o3_occupied=m['occ_masked'], map_meta=meta,
        )

        o3s_match = (
            ch_cand_o3s['found'] == ch_froz_o3s['found']
            and ch_cand_o3s['selected_sensor'] == ch_froz_o3s['selected_sensor']
            and ch_cand_o3s['selected_idx'] == ch_froz_o3s['selected_idx']
            and ch_cand_o3s['q'] == ch_froz_o3s['q']
            and ch_cand_o3s['candidate_poses'] == ch_froz_o3s['candidate_poses']
            and ch_cand_o3s['filter_calls'] == ch_froz_o3s['filter_calls']
            and ch_cand_o3s['passing_count'] == ch_froz_o3s['passing_count']
            and ch_cand_o3s['o3_calls'] == ch_froz_o3s['o3_calls']
            and ch_cand_o3s['candidate_scores'] == ch_froz_o3s['candidate_scores']
            and extract_filter_hashes(ch_cand_o3s) == extract_filter_hashes(ch_froz_o3s)
            and extract_pose_hashes(ch_cand_o3s) == extract_pose_hashes(ch_froz_o3s)
            and extract_passing_hashes(ch_cand_o3s) == extract_passing_hashes(ch_froz_o3s)
        )
        b_ok = (ch_cand_o3s['candidate_poses'] <= pose_cap and ch_cand_o3s['filter_calls'] <= K)
        if o3s_match:
            o3s_bit_exact += 1
        if b_ok:
            o3s_budget_ok += 1
        if cand_o3s_vqueries == 0:
            o3s_viscdf_zero += 1
        if ch_cand_o3s['found']:
            o3s_found_count += 1
            o3s_scored_total += int(ch_cand_o3s['o3_scored_candidates'])

        # 3. Cand-AV-R vs Frozen AV-R
        q_before_r = model_forward_calls[0]
        rng3 = np.random.RandomState()
        rng3.set_state(m['rng_state'])
        ch_cand_avr = cand_avr_rvs.choose(rt, m['points'], rng3, m['occ_raw'])
        cand_avr_vqueries = model_forward_calls[0] - q_before_r

        rng4 = np.random.RandomState()
        rng4.set_state(m['rng_state'])
        ch_froz_avr = frozen_avr_rvs.choose(rt, m['points'], rng4, m['occ_raw'])

        avr_match = (
            ch_cand_avr['found'] == ch_froz_avr['found']
            and ch_cand_avr['selected_sensor'] == ch_froz_avr['selected_sensor']
            and ch_cand_avr['q'] == ch_froz_avr['q']
            and extract_filter_hashes(ch_cand_avr) == extract_filter_hashes(ch_froz_avr)
            and extract_pose_hashes(ch_cand_avr) == extract_pose_hashes(ch_froz_avr)
        )
        avr_b_ok = (ch_cand_avr['candidate_poses'] <= 4 and ch_cand_avr['filter_calls'] <= 4)
        if avr_match:
            avr_bit_exact += 1
        if avr_b_ok:
            avr_budget_ok += 1
        if cand_avr_vqueries == 0:
            avr_viscdf_zero += 1

        # 4. Cand-AV-O3S choose() when O3S disabled matches frozen AV-R + prefix/superset invariant
        rng5 = np.random.RandomState()
        rng5.set_state(m['rng_state'])
        ch_o3s_off = cand_o3s_rvs.choose(rt, m['points'], rng5, m['occ_raw'])
        if (
            ch_o3s_off['found'] == ch_froz_avr['found']
            and ch_o3s_off['selected_sensor'] == ch_froz_avr['selected_sensor']
            and ch_o3s_off['q'] == ch_froz_avr['q']
            and extract_filter_hashes(ch_o3s_off) == extract_filter_hashes(ch_froz_avr)
        ):
            o3s_disabled_exact += 1

        avr_f = extract_filter_hashes(ch_froz_avr)
        o3s_f = extract_filter_hashes(ch_cand_o3s)
        avr_p = extract_pose_hashes(ch_froz_avr)
        o3s_p = extract_pose_hashes(ch_cand_o3s)
        if o3s_f[:len(avr_f)] == avr_f and o3s_p[:len(avr_p)] == avr_p:
            prefix_superset_ok += 1

        per_moment_rows.append(dict(
            tag=m['tag'],
            sequence=m['sequence'],
            o3s_bit_exact=o3s_match,
            o3s_found=ch_cand_o3s['found'],
            o3s_poses=ch_cand_o3s['candidate_poses'],
            o3s_filter_calls=ch_cand_o3s['filter_calls'],
            o3s_passing_count=ch_cand_o3s['passing_count'],
            o3s_selected_idx=ch_cand_o3s['selected_idx'],
            o3s_viscdf_queries=cand_o3s_vqueries,
            avr_bit_exact=avr_match,
            avr_poses=ch_cand_avr['candidate_poses'],
            avr_filter_calls=ch_cand_avr['filter_calls'],
            avr_viscdf_queries=cand_avr_vqueries,
        ))

    passed = (
        n >= 30
        and o3s_bit_exact == n
        and o3s_budget_ok == n
        and o3s_viscdf_zero == n
        and avr_bit_exact == n
        and avr_budget_ok == n
        and avr_viscdf_zero == n
        and o3s_disabled_exact == n
        and prefix_superset_ok == n
        and model_forward_calls[0] == 0
    )

    report = dict(
        round=39,
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        qualified=passed,
        parent_F3ap_manifest=str(F3AP_MANIFEST),
        parent_F3ap_manifest_sha256=sha(F3AP_MANIFEST),
        frozen_AV_O3S_manifest=str(AVO3S_MANIFEST),
        frozen_AV_O3S_manifest_sha256=sha(AVO3S_MANIFEST),
        static_parity=static,
        offline_equivalence=dict(
            corpus='Round 35 AV-R moments (c642r35ra*.zip + consumed_float_maps)',
            moments_tested=n,
            windows_covered=len({m['tag'] for m in moments}),
            o3s_k=K,
            o3s_pose_cap=pose_cap,
            cand_o3s_vs_frozen_o3s_bit_exact=f'{o3s_bit_exact}/{n}',
            cand_o3s_budget_ok=f'{o3s_budget_ok}/{n}',
            cand_o3s_viscdf_queries_zero=f'{o3s_viscdf_zero}/{n}',
            cand_o3s_found_count=o3s_found_count,
            cand_o3s_total_scored_candidates=o3s_scored_total,
            cand_o3s_cpp_invocations=cand_cpp_calls,
            cand_avr_vs_frozen_avr_bit_exact=f'{avr_bit_exact}/{n}',
            cand_avr_budget_ok=f'{avr_budget_ok}/{n}',
            cand_avr_viscdf_queries_zero=f'{avr_viscdf_zero}/{n}',
            cand_o3s_disabled_exact_avr=f'{o3s_disabled_exact}/{n}',
            cand_o3s_avr_prefix_match=f'{prefix_superset_ok}/{n}',
            total_viscdf_model_forwards_in_selection=model_forward_calls[0],
        ),
        script_sha256=sha(__file__),
        per_moment=per_moment_rows,
    )
    out_path = OUT / 'P2/cand_ablations_offline_equiv.json'
    save_json(out_path, report)
    print(
        f'R39_OFFLINE_EQUIV passed={passed} n={n} windows={len({m["tag"] for m in moments})} | '
        f'Cand-AV-O3S==AV-O3S:{o3s_bit_exact}/{n} (K={K}, found={o3s_found_count}, viscdf_q=0:{o3s_viscdf_zero}/{n}, cpp=0) | '
        f'Cand-AV-R==AV-R:{avr_bit_exact}/{n} (viscdf_q=0:{avr_viscdf_zero}/{n}) | '
        f'prefix={prefix_superset_ok}/{n} | out={out_path} sha={sha(out_path)}',
        flush=True,
    )
    if not passed:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
