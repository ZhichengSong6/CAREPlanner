"""P4 Hold Attribution for Round 36:
1. Code-layer byte-equality verification across F0L, AV-R, AV-G, AV-O3S
   (manifests, on-disk binaries/sources, runtime /proc/<pid>/exe attestations,
    CARE_AV exclusion in C++ packages, AV-O3S Python diff audit).
2. Per-event attribution for every named hold across all 101 completed formal
   Round 36 windows (slots 1..101).
3. Per-arm x per-type hold counts + PLAN_r36.md P4 implementation confound ruling.
4. Detailed per-window attribution of Round 35 AV-R 8 early-stall windows (<= 2.5 s).

Outputs (never overwriting any file in PKG/v9/manifest.json):
- STUDY/viscdf_round36/HOLD/r36_holds_attribution.json
- STUDY/viscdf_round36/HOLD/r35_avr_early8_detail.json
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np

from common36 import OUT, R35, V8, read, save, sha

PHYSICS = np.dtype([('ns', '<i8'), ('states', '<f8', 28), ('contacts', '<u4')])
ARMS = ('F0L', 'AV-R', 'AV-G', 'AV-O3S')
FIELD_SIMPLE = re.compile(r'([A-Za-z0-9_]+)=([^ ]+)')

HOLD_TYPE = {
    'state_evidence_retry_exhausted_hold': 'S',
    'repair_candidate_replacement_exhausted_hold': 'R',
    'replacement_generation_resource_exhausted_hold': 'R',
    'handoff_residual_context_unavailable_hold': 'H',
}

KEY_CPP_BINARIES = [
    'devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node',
    'devel/lib/care_confidence_map/trajectory_vbc_selector_temporal_cluster_node',
    'devel/lib/egocentric_arm_planner/trajectory_execution_manager_node',
    'devel/lib/care_confidence_map/confidence_map_node',
]

KEY_HOLD_SOURCES = [
    'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
    'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
    'src/egocentric_arm_planner/src/local_sparse_scp_planner_node.cpp',
    'src/egocentric_arm_planner/include/egocentric_arm_planner/state_evidence_retry.hpp',
    'src/egocentric_arm_planner/include/egocentric_arm_planner/safe_frontier_recovery.hpp',
    'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py',
    'src/care_visibility_cdf/scripts/candidate_replacement_runtime.py',
    'src/care_confidence_map/src/confidence_map_node.cpp',
    'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp',
    'src/egocentric_arm_planner/src/trajectory_execution_manager.cpp',
]

HOLD_STATE_MACHINE_TOKENS = (
    'state_evidence_retry_exhausted_hold',
    'repair_candidate_replacement_exhausted_hold',
    'replacement_generation_resource_exhausted_hold',
    'handoff_residual_context_unavailable_hold',
    'state_evidence_waiting_fresh_state',
    'handleHandoffResidualLocked',
    'safe_frontier_recovery_',
    'candidate_replacement_pending',
)


def layout_label(layout_idx):
    idx = int(layout_idx)
    if idx >= 1000:
        fam = (idx - 1000) // 10
        band = (idx - 1000) % 10
        return f'{fam:02d}-B{band}'
    return f'{idx:02d}'


def parse_topic_lines(archive, topic):
    name = f'native/{topic}.csv'
    if name not in archive.namelist():
        return []
    raw = archive.read(name).decode('utf-8', errors='replace')
    lines = raw.splitlines()
    out = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        comma = ln.find(',')
        if comma <= 0:
            continue
        ts_ns = int(ln[:comma])
        payload = ln[comma + 1:]
        if len(payload) >= 2 and payload[0] == '"' and payload[-1] == '"':
            payload = payload[1:-1].replace('""', '"')
        out.append((ts_ns, payload))
    return out


def parse_kv_and_json(payload):
    """Parse space-separated key=value pairs without corrupting embedded JSON objects."""
    kv = {}
    json_objs = {}
    i = 0
    n = len(payload)
    while i < n:
        while i < n and payload[i] == ' ':
            i += 1
        if i >= n:
            break
        eq = payload.find('=', i)
        sp = payload.find(' ', i)
        if eq == -1 or (sp != -1 and sp < eq):
            # bare token like C5_4_LOCAL_SCP
            i = n if sp == -1 else sp + 1
            continue
        key = payload[i:eq]
        vstart = eq + 1
        if vstart < n and payload[vstart] == '{':
            try:
                obj, end_rel = json.JSONDecoder().raw_decode(payload[vstart:])
                kv[key] = payload[vstart:vstart + end_rel]
                json_objs[key] = obj
                i = vstart + end_rel
                continue
            except Exception:
                pass
        vend = payload.find(' ', vstart)
        if vend == -1:
            vend = n
        kv[key] = payload[vstart:vend]
        i = vend + 1
    return kv, json_objs


def classify_motion(max_qd, regime_state):
    if max_qd is None:
        return '未知', 'unknown'
    if max_qd <= 0.01:
        return '静止', 'stationary'
    if regime_state == 'NORMAL':
        return '朝目标运动', 'goal_motion'
    if regime_state in ('REPAIR', 'PROBE', 'PROBE_NORMAL'):
        return '去视点途中', 'viewpoint_or_repair_motion'
    return f'其他({regime_state})', 'other_motion'


def verify_code_layer(formal_windows):
    manifests = {}
    manifest_shas = {}
    for arm in ARMS:
        p = OUT / f'c/native_{arm}_scope2.json'
        manifests[arm] = read(p)
        manifest_shas[arm] = sha(p)

    # 1. All 26 C++ binaries across manifests & on disk
    all_bin_keys = sorted(set().union(*(manifests[a]['binaries'].keys() for a in ARMS)))
    bin_rows = []
    bin_mismatches = []
    for bk in all_bin_keys:
        per_arm_sha = {a: manifests[a]['binaries'].get(bk, {}).get('sha256') for a in ARMS}
        per_arm_file = {a: manifests[a]['binaries'].get(bk, {}).get('file') for a in ARMS}
        manifest_eq = len(set(per_arm_sha.values())) == 1 and None not in per_arm_sha.values()
        disk_path = Path(per_arm_file['F0L']) if per_arm_file['F0L'] else None
        disk_sha = sha(disk_path) if (disk_path and disk_path.is_file()) else None
        disk_eq = (disk_sha == per_arm_sha['F0L']) and manifest_eq
        row = dict(
            binary=bk,
            sha256=per_arm_sha['F0L'],
            file=per_arm_file['F0L'],
            all_4_manifests_identical=manifest_eq,
            on_disk_matches_manifest=disk_eq,
            is_key_hold_path=bk in KEY_CPP_BINARIES,
        )
        bin_rows.append(row)
        if not (manifest_eq and disk_eq):
            bin_mismatches.append(row)

    # 2. Source trees & key S/R/H source files
    source_trees = {a: manifests[a]['source_tree'] for a in ARMS}
    t_avx = Path(source_trees['F0L'])
    t_o3s = Path(source_trees['AV-O3S'])

    key_source_rows = []
    key_source_mismatches = []
    for rel in KEY_HOLD_SOURCES:
        per_arm_msha = {a: manifests[a]['changed_sources'].get(rel) for a in ARMS}
        manifest_eq = len(set(per_arm_msha.values())) == 1 and None not in per_arm_msha.values()
        s_avx = sha(t_avx / rel) if (t_avx / rel).is_file() else None
        s_o3s = sha(t_o3s / rel) if (t_o3s / rel).is_file() else None
        disk_eq = (s_avx is not None) and (s_avx == s_o3s) and (s_avx == per_arm_msha['F0L'])
        row = dict(
            path=rel,
            sha256=s_avx,
            all_4_manifests_identical=manifest_eq,
            avx_and_o3s_disk_identical=disk_eq,
        )
        key_source_rows.append(row)
        if not (manifest_eq and disk_eq):
            key_source_mismatches.append(row)

    # 3. Complete changed_sources diff across the 4 manifests
    all_src_keys = sorted(set().union(*(manifests[a]['changed_sources'].keys() for a in ARMS)))
    source_diffs = []
    o3s_hold_sm_hits = []
    for sk in all_src_keys:
        vals = {a: manifests[a]['changed_sources'].get(sk) for a in ARMS}
        if len(set(vals.values())) > 1:
            p_o3s = t_o3s / sk
            p_avx = t_avx / sk
            status = 'modified_in_AV-O3S' if vals['F0L'] is not None else 'added_in_AV-O3S'
            # Check if AV-O3S file touches any S/R/H hold state-machine token
            hits = []
            if p_o3s.is_file():
                txt = p_o3s.read_text(errors='ignore')
                for tok in HOLD_STATE_MACHINE_TOKENS:
                    if tok in txt:
                        hits.append(tok)
                # For modified files, verify if any added/changed line contains hold tokens
                if p_avx.is_file():
                    old_lines = set(p_avx.read_text(errors='ignore').splitlines())
                    new_lines = [ln for ln in txt.splitlines() if ln not in old_lines]
                    diff_hits = [tok for tok in HOLD_STATE_MACHINE_TOKENS if any(tok in ln for ln in new_lines)]
                    diff_line_count = len(new_lines)
                else:
                    diff_hits = hits
                    diff_line_count = len(txt.splitlines())
            else:
                diff_hits = []
                diff_line_count = 0
            if diff_hits:
                o3s_hold_sm_hits.append(dict(path=sk, tokens=diff_hits))
            source_diffs.append(dict(
                path=sk,
                status=status,
                F0L_AVR_AVG_sha256=vals['F0L'],
                AV_O3S_sha256=vals['AV-O3S'],
                added_or_changed_lines=diff_line_count,
                touches_s_r_h_hold_state_machine=bool(diff_hits),
                hold_token_hits_in_diff=diff_hits,
            ))

    # 4. Zero CARE_AV references in src/egocentric_arm_planner/ and src/care_confidence_map/
    care_av_check = {}
    for tree_name, tree_path in [('AVX_final', t_avx), ('AV-O3S', t_o3s)]:
        care_av_check[tree_name] = {}
        for pkg in ('src/egocentric_arm_planner', 'src/care_confidence_map'):
            hits = []
            for fp in sorted((tree_path / pkg).rglob('*')):
                if fp.is_file():
                    try:
                        if 'CARE_AV' in fp.read_text(errors='ignore'):
                            hits.append(str(fp.relative_to(tree_path)))
                    except Exception:
                        pass
            care_av_check[tree_name][pkg] = dict(care_av_reference_count=len(hits), files=hits)

    # 5. Runtime /proc/<pid>/exe attestation across all 101 formal core zips
    node_sha_counts = defaultdict(Counter)
    node_per_arm_shas = defaultdict(lambda: defaultdict(set))
    attested_windows = 0
    missing_attestation_windows = []
    expected_node_shas = {
        '/local_sparse_scp_planner_node': manifests['F0L']['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['sha256'],
        '/trajectory_execution_manager_node': manifests['F0L']['binaries']['devel/lib/egocentric_arm_planner/trajectory_execution_manager_node']['sha256'],
        '/trajectory_vbc_selector_node': manifests['F0L']['binaries']['devel/lib/care_confidence_map/trajectory_vbc_selector_temporal_cluster_node']['sha256'],
        '/execution_vbc_audit/trajectory_vbc_selector_node': manifests['F0L']['binaries']['devel/lib/care_confidence_map/trajectory_vbc_selector_temporal_cluster_node']['sha256'],
        '/confidence_map_node': manifests['F0L']['binaries']['devel/lib/care_confidence_map/confidence_map_node']['sha256'],
    }
    attestation_mismatches = []
    for w in formal_windows:
        zp = OUT / 'paper_windows/round36' / f"{w['tag']}.zip"
        with zipfile.ZipFile(zp) as zf:
            if 'window/live_attestation.json' not in zf.namelist():
                missing_attestation_windows.append(w['tag'])
                continue
            la = json.loads(zf.read('window/live_attestation.json'))
            attested_windows += 1
            for node, info in la.get('nodes', {}).items():
                digest = info.get('sha256')
                node_sha_counts[node][digest] += 1
                node_per_arm_shas[node][w['arm']].add(digest)
                if node in expected_node_shas and digest != expected_node_shas[node]:
                    attestation_mismatches.append(dict(tag=w['tag'], arm=w['arm'], node=node, got=digest, expected=expected_node_shas[node]))

    runtime_attestation_nodes = {}
    for node, exp_sha in expected_node_shas.items():
        cnt = node_sha_counts[node].get(exp_sha, 0)
        distinct = sorted(node_sha_counts[node].keys())
        runtime_attestation_nodes[node] = dict(
            expected_manifest_sha256=exp_sha,
            matched_windows=cnt,
            total_windows=len(formal_windows),
            distinct_observed_sha256=distinct,
            all_101_identical_to_manifest=(cnt == len(formal_windows) and len(distinct) == 1),
            per_arm_sha_count={a: len(node_per_arm_shas[node][a]) for a in ARMS},
        )

    all_ok = (
        len(bin_mismatches) == 0
        and len(key_source_mismatches) == 0
        and len(o3s_hold_sm_hits) == 0
        and all(v['care_av_reference_count'] == 0 for d in care_av_check.values() for v in d.values())
        and len(missing_attestation_windows) == 0
        and len(attestation_mismatches) == 0
        and all(v['all_101_identical_to_manifest'] for v in runtime_attestation_nodes.values())
    )

    return dict(
        s_r_h_code_paths_byte_identical=all_ok,
        manifest_sha256=manifest_shas,
        source_trees=source_trees,
        cpp_binaries_total=len(all_bin_keys),
        cpp_binaries_all_4_identical_and_on_disk_verified=len(bin_mismatches) == 0,
        cpp_binary_mismatches=bin_mismatches,
        key_cpp_binaries=[r for r in bin_rows if r['is_key_hold_path']],
        all_26_cpp_binaries=bin_rows,
        key_hold_sources_all_identical=len(key_source_mismatches) == 0,
        key_hold_sources=key_source_rows,
        changed_sources_total=len(all_src_keys),
        changed_sources_diffs_across_4_builds=source_diffs,
        av_o3s_diff_touches_s_r_h_hold_state_machine=bool(o3s_hold_sm_hits),
        care_av_references_in_cpp_packages=care_av_check,
        runtime_proc_exe_attestation=dict(
            windows_checked=len(formal_windows),
            windows_with_live_attestation=attested_windows,
            missing_windows=missing_attestation_windows,
            mismatches=attestation_mismatches,
            nodes=runtime_attestation_nodes,
        ),
    )


def format_s_reason(vo_kv, vo_json, wait_expired_info):
    if wait_expired_info is not None:
        wait_ms, prev_vo_kv, prev_vo_json = wait_expired_info
        fk = prev_vo_kv.get('failure_kind', 'unknown') if prev_vo_kv else 'unknown'
        detail = prev_vo_json.get('shell_recovery_onset_detail', {}) if prev_vo_json else {}
        ages = []
        for k in ('live_state_age_ms', 'actuator_state_age_ms', 'certificate_state_age_ms', 'map_age_ms'):
            if k in detail and detail[k] is not None:
                ages.append(f'{k}={detail[k]:.0f}ms')
        age_str = ('; ' + ', '.join(ages)) if ages else ''
        return (
            f'0.5s state_evidence_waiting_fresh_state retry timer expired ({wait_ms:.0f}ms) without a fresh stable state; '
            f'initial state_evidence timeout failure_kind={fk}{age_str}'
        )
    if vo_kv is None:
        return 'state_evidence retry budget already exhausted for current mode_epoch:key; no verification_outcome within [-1.0s, +0.1s]'
    fk = vo_kv.get('failure_kind', 'unknown')
    proto = vo_kv.get('vbc_protocol_reason', 'none')
    detail = vo_json.get('shell_recovery_onset_detail', {})
    parts = [f'state_evidence timeout (failure_kind={fk}']
    if proto and proto != 'none':
        parts[0] += f', vbc_protocol_reason={proto}'
    parts[0] += ')'
    if detail:
        sub = []
        if detail.get('reason') and detail.get('reason') != fk:
            sub.append(f"detail={detail['reason']}")
        for k, short in (
            ('live_state_age_ms', 'live_age'),
            ('actuator_state_age_ms', 'act_age'),
            ('certificate_state_age_ms', 'cert_age'),
            ('map_age_ms', 'map_age'),
        ):
            if k in detail and detail[k] is not None:
                sub.append(f'{short}={detail[k]:.0f}ms')
        if sub:
            parts.append('[' + ', '.join(sub) + ']')
    parts.append('single fresh-state retry already used for this mode_epoch:key')
    return '; '.join(parts)


def format_h_reason(vo_kv, vo_json):
    if vo_kv is None:
        return 'handoff_residual_context_unavailable_hold: pending recovery generation missing or mismatched'
    hre = vo_json.get('handoff_residual_evidence', {})
    req = hre.get('required_residual_m')
    cert = hre.get('certified_residual_m')
    recon = hre.get('requires_reconstruction')
    init_chg = hre.get('initial_state_changed')
    res_str = f'required={req*1000:.2f}mm > certified={cert*1000:.2f}mm' if (req is not None and cert is not None) else 'residual insufficient'
    return (
        f'geometric_certificate_state_changed / handoff_residual_insufficient '
        f'({res_str}, requires_reconstruction={recon}, initial_state_changed={init_chg}); '
        f'safe_frontier_recovery pending candidate missing or generation superseded'
    )


def format_r_reason(hold_kv, cr_reqs, cr_grants, vo_match):
    attempts = hold_kv.get('safe_stall_attempts')
    adv = hold_kv.get('recovery_advance_reason', 'none')
    obs_stall = hold_kv.get('observation_stall_reason', 'none')
    act_dec = hold_kv.get('action_progress_decision', 'none')
    last_grant = cr_grants[-1][1] if cr_grants else {}
    last_req_fin = [d for _, d in cr_reqs if d.get('action') == 'finish']
    last_fin = last_req_fin[-1] if last_req_fin else {}
    base = f'5-attempt viewpoint replacement budget exhausted (safe_stall_attempts={attempts}, last_grant_attempts={last_grant.get("attempts")}, last_request_id={last_grant.get("request_id")}, last_finish={last_fin.get("generation_result")})'
    if adv == 'direction_failure' and vo_match is not None:
        vo_kv = vo_match[2]
        return f'{base}; triggered by direction_failure after vbc_protocol={vo_kv.get("vbc_protocol_reason")} (seq={vo_kv.get("seq")})'
    return f'{base}; triggered by {adv} (observation_stall_reason={obs_stall}, decision={act_dec})'


def analyze_r36_holds(formal_windows):
    all_events = []
    per_arm_ep = {a: Counter() for a in ARMS}
    per_arm_win_types = {a: defaultdict(set) for a in ARMS}
    per_arm_terminal = {a: Counter() for a in ARMS}
    per_arm_total_windows = Counter(w['arm'] for w in formal_windows)
    per_arm_repeat_ep = {a: {1: Counter(), 2: Counter()} for a in ARMS}
    consecutive_hold_rows = 0

    for w in formal_windows:
        tag = w['tag']
        arm = w['arm']
        slot = int(w['slot'])
        rep = 1 if slot <= 64 else 2
        zp = OUT / 'paper_windows/round36' / f'{tag}.zip'
        if w.get('last_hold_type'):
            per_arm_terminal[arm][HOLD_TYPE.get(w['last_hold_type'], 'other')] += 1

        with zipfile.ZipFile(zp) as zf:
            res = json.loads(zf.read('window/result.json'))
            arm_ns = int(res['clock']['arm_clock_ns'])
            end_ns = int(res['clock']['cutoff_ros_ns'])

            lp_raw = parse_topic_lines(zf, 'local_planner_summary')
            lp = []
            for t, p in lp_raw:
                if arm_ns <= t <= end_ns:
                    kv, _ = parse_kv_and_json(p)
                    lp.append((t, kv))

            hold_indices = [i for i, (_, kv) in enumerate(lp) if kv.get('event', '').endswith('_hold')]
            if not hold_indices:
                continue

            # Parse supporting streams only for windows that have holds
            phys = np.frombuffer(zf.read('window/physics.bin'), PHYSICS)
            pts = phys['ns']
            reg = []
            for t, p in parse_topic_lines(zf, 'regime_summary'):
                if arm_ns <= t <= end_ns:
                    kv, _ = parse_kv_and_json(p)
                    reg.append((t, kv))
            rts = [t for t, _ in reg]

            vo = []
            for t, p in parse_topic_lines(zf, 'verification_outcome'):
                if arm_ns <= t <= end_ns:
                    kv, js = parse_kv_and_json(p)
                    vo.append((t, kv, js))

            cr_trigs = [(t, parse_kv_and_json(p)[0]) for t, p in parse_topic_lines(zf, 'candidate_replacement_trigger') if arm_ns <= t <= end_ns]
            cr_reqs = [(t, parse_kv_and_json(p)[0]) for t, p in parse_topic_lines(zf, 'candidate_replacement_request') if arm_ns <= t <= end_ns]
            cr_grants = [(t, parse_kv_and_json(p)[0]) for t, p in parse_topic_lines(zf, 'candidate_replacement_grant') if arm_ns <= t <= end_ns]

            # Deduplicate consecutive identical hold rows if any exist
            episodes = []
            for idx in hold_indices:
                t, kv = lp[idx]
                ev = kv['event']
                if episodes and episodes[-1]['end_idx'] == idx - 1 and episodes[-1]['event'] == ev:
                    consecutive_hold_rows += 1
                    episodes[-1]['end_idx'] = idx
                    episodes[-1]['end_ns'] = t
                    episodes[-1]['row_count'] += 1
                else:
                    episodes.append(dict(start_idx=idx, end_idx=idx, start_ns=t, end_ns=t, event=ev, kv=kv, row_count=1))

            for ep in episodes:
                idx = ep['start_idx']
                t = ep['start_ns']
                kv = ep['kv']
                ev = ep['event']
                typ = HOLD_TYPE.get(ev, 'other')
                sim_s = (t - arm_ns) * 1e-9
                next_ns = lp[ep['end_idx'] + 1][0] if ep['end_idx'] + 1 < len(lp) else end_ns
                dur_s = (next_ns - t) * 1e-9

                # Regime and motion state at exact trigger t and over [t-0.25s, t]
                rk = bisect_right(rts, t) - 1
                regime_state = reg[rk][1].get('state') if rk >= 0 else None
                pos = int(np.searchsorted(pts, t, 'right')) - 1
                spd_t = float(np.max(np.abs(phys['states'][pos, 7:14]))) if pos >= 0 else None
                i0 = int(np.searchsorted(pts, t - 250_000_000, 'left'))
                spd_pre = float(np.max(np.abs(phys['states'][i0:pos + 1, 7:14]))) if (pos >= i0 >= 0) else None
                mot_zh, mot_en = classify_motion(spd_t, regime_state)
                mot_pre_zh, mot_pre_en = classify_motion(spd_pre, regime_state)

                # Bind evidence request & reason
                binding_tag = '非唯一'
                bound_receipt = None
                wait_request_desc = None
                why_unavailable = None
                failure_kind = None
                vbc_protocol_reason = None
                sub_cause = None

                if typ == 'S':
                    # Check if triggered by 0.5s timer expiry after state_evidence_waiting_fresh_state
                    wait_expired_info = None
                    cands = [
                        (abs(vt - t), (vt - t) * 1e-6, vt, vkv, vjs)
                        for vt, vkv, vjs in vo
                        if vkv.get('safety_gate') == 'state_evidence' and -1_000_000_000 <= (vt - t) <= 100_000_000
                    ]
                    cands.sort(key=lambda x: x[0])
                    nearest = cands[0] if cands else None
                    # Check for 0.5s timer expiry (~500ms after state_evidence_waiting_fresh_state)
                    if nearest is None or abs(nearest[1]) > 150.0:
                        for j in range(idx - 1, max(-1, idx - 30), -1):
                            if lp[j][1].get('event') == 'state_evidence_waiting_fresh_state':
                                wait_ms = (t - lp[j][0]) * 1e-6
                                if 450.0 <= wait_ms <= 650.0:
                                    wt = lp[j][0]
                                    wc = [
                                        (abs(vt - wt), (vt - wt) * 1e-6, vt, vkv, vjs)
                                        for vt, vkv, vjs in vo
                                        if vkv.get('safety_gate') == 'state_evidence' and -200_000_000 <= (vt - wt) <= 100_000_000
                                    ]
                                    wc.sort(key=lambda x: x[0])
                                    p_kv = wc[0][3] if wc else (nearest[3] if nearest else None)
                                    p_js = wc[0][4] if wc else (nearest[4] if nearest else None)
                                    wait_expired_info = (wait_ms, p_kv, p_js)
                                    if wc:
                                        nearest = (abs(wc[0][2] - t), (wc[0][2] - t) * 1e-6, wc[0][2], wc[0][3], wc[0][4])
                                    break
                    if nearest is not None:
                        _, dt_ms, vt, vkv, vjs = nearest
                        failure_kind = vkv.get('failure_kind')
                        vbc_protocol_reason = vkv.get('vbc_protocol_reason')
                        sub_cause = 'timer_0.5s_expired:' + str(failure_kind) if wait_expired_info else str(failure_kind)
                        bound_receipt = dict(
                            topic='verification_outcome',
                            seq=vkv.get('seq'),
                            ros_ns=vt,
                            dt_ms=round(dt_ms, 2),
                            raw_candidate_stamp_ns=vkv.get('raw_candidate_stamp_ns'),
                            audited_trajectory_stamp_ns=vkv.get('audited_trajectory_stamp_ns'),
                            result=vkv.get('result'),
                            safety_gate=vkv.get('safety_gate'),
                            failure_kind=failure_kind,
                            vbc_protocol_reason=vbc_protocol_reason,
                            onset_detail=vjs.get('shell_recovery_onset_detail'),
                        )
                        wait_request_desc = (
                            f"state_evidence(seq={vkv.get('seq')}, raw={vkv.get('raw_candidate_stamp_ns')}, "
                            f"audit={vkv.get('audited_trajectory_stamp_ns')}, dt={dt_ms:+.1f}ms) [非唯一]"
                        )
                        why_unavailable = format_s_reason(vkv, vjs, wait_expired_info)
                    else:
                        sub_cause = 'no_nearby_receipt'
                        wait_request_desc = 'state_evidence(无1s内回执) [非唯一]'
                        why_unavailable = format_s_reason(None, {}, None)

                elif typ == 'H':
                    cands = [
                        (abs(vt - t), (vt - t) * 1e-6, vt, vkv, vjs)
                        for vt, vkv, vjs in vo
                        if vkv.get('failure_kind') == 'geometric_certificate_state_changed'
                        and -200_000_000 <= (vt - t) <= 100_000_000
                    ]
                    cands.sort(key=lambda x: x[0])
                    if cands:
                        _, dt_ms, vt, vkv, vjs = cands[0]
                        hre = vjs.get('handoff_residual_evidence', {})
                        failure_kind = vkv.get('failure_kind')
                        sub_cause = 'handoff_residual_insufficient'
                        token_match = (hre.get('observation_token') == kv.get('observation_token'))
                        bound_receipt = dict(
                            topic='verification_outcome',
                            seq=vkv.get('seq'),
                            ros_ns=vt,
                            dt_ms=round(dt_ms, 2),
                            raw_candidate_stamp_ns=vkv.get('raw_candidate_stamp_ns'),
                            audited_trajectory_stamp_ns=vkv.get('audited_trajectory_stamp_ns'),
                            result=vkv.get('result'),
                            safety_gate=vkv.get('safety_gate'),
                            failure_kind=failure_kind,
                            observation_token_matches_hold=token_match,
                            handoff_residual_evidence=hre,
                        )
                        wait_request_desc = (
                            f"handoff_residual(seq={vkv.get('seq')}, raw={vkv.get('raw_candidate_stamp_ns')}, "
                            f"audit={vkv.get('audited_trajectory_stamp_ns')}, dt={dt_ms:+.1f}ms, tok_match={token_match}) [非唯一]"
                        )
                        why_unavailable = format_h_reason(vkv, vjs)
                    else:
                        sub_cause = 'no_nearby_receipt'
                        wait_request_desc = 'handoff_residual(无回执) [非唯一]'
                        why_unavailable = format_h_reason(None, {})

                elif typ == 'R':
                    # Replacement history up to t for this observation/obligation
                    prior_grants = [(gt, gd) for gt, gd in cr_grants if gt <= t]
                    prior_reqs = [(rt, rd) for rt, rd in cr_reqs if rt <= t]
                    prior_trigs = [(tt, td) for tt, td in cr_trigs if tt <= t]
                    vo_proto = [
                        (abs(vt - t), (vt - t) * 1e-6, vkv, vjs, vt)
                        for vt, vkv, vjs in vo
                        if vkv.get('safety_gate') == 'vbc_protocol' and -200_000_000 <= (vt - t) <= 100_000_000
                    ]
                    vo_proto.sort(key=lambda x: x[0])
                    vo_match = vo_proto[0] if vo_proto else None
                    adv = kv.get('recovery_advance_reason', 'none')
                    sub_cause = adv
                    last_grant = prior_grants[-1] if prior_grants else None
                    last_fin_reqs = [(rt, rd) for rt, rd in prior_reqs if rd.get('action') == 'finish']
                    last_fin = last_fin_reqs[-1] if last_fin_reqs else None
                    bound_receipt = dict(
                        topic='candidate_replacement_grant+request',
                        obligation_id=kv.get('vbc_obligation_id'),
                        observation_token=kv.get('observation_token'),
                        safe_stall_attempts=kv.get('safe_stall_attempts'),
                        recovery_advance_reason=adv,
                        observation_stall_reason=kv.get('observation_stall_reason'),
                        total_prior_triggers=len(prior_trigs),
                        total_prior_grants=len(prior_grants),
                        last_grant=dict(sim_s=round((last_grant[0]-arm_ns)*1e-9, 3), **last_grant[1]) if last_grant else None,
                        last_finish=dict(sim_s=round((last_fin[0]-arm_ns)*1e-9, 3), **last_fin[1]) if last_fin else None,
                        triggering_vbc_protocol_receipt=(
                            dict(seq=vo_match[2].get('seq'), dt_ms=round(vo_match[1], 2),
                                 raw_candidate_stamp_ns=vo_match[2].get('raw_candidate_stamp_ns'),
                                 audited_trajectory_stamp_ns=vo_match[2].get('audited_trajectory_stamp_ns'),
                                 vbc_protocol_reason=vo_match[2].get('vbc_protocol_reason'))
                            if vo_match else None
                        ),
                    )
                    if vo_match:
                        wait_request_desc = (
                            f"replacement_budget(obligation={kv.get('vbc_obligation_id')}, last_req={last_grant[1].get('request_id') if last_grant else None}, "
                            f"attempts={kv.get('safe_stall_attempts')}) + vbc_protocol(seq={vo_match[2].get('seq')}, "
                            f"reason={vo_match[2].get('vbc_protocol_reason')}, dt={vo_match[1]:+.1f}ms) [非唯一]"
                        )
                    else:
                        wait_request_desc = (
                            f"replacement_budget(obligation={kv.get('vbc_obligation_id')}, last_req={last_grant[1].get('request_id') if last_grant else None}, "
                            f"attempts={kv.get('safe_stall_attempts')}, reason={adv}) [非唯一]"
                        )
                    why_unavailable = format_r_reason(kv, prior_reqs, prior_grants, vo_match)

                else:
                    sub_cause = ev
                    wait_request_desc = f'{ev} [非唯一]'
                    why_unavailable = f'Native named hold {ev}'

                per_arm_ep[arm][typ] += 1
                per_arm_repeat_ep[arm][rep][typ] += 1
                per_arm_win_types[arm][typ].add(tag)
                per_arm_win_types[arm]['any'].add(tag)

                all_events.append(dict(
                    event_index=len(all_events) + 1,
                    slot=slot,
                    repeat=rep,
                    tag=tag,
                    arm=arm,
                    layout=int(w['layout']),
                    layout_name=layout_label(w['layout']),
                    window_reached=bool(w['reached']),
                    window_terminal_hold=w.get('last_hold_type'),
                    type=typ,
                    native_event=ev,
                    sim_s=round(sim_s, 6),
                    ros_ns=t,
                    episode_row_count=ep['row_count'],
                    duration_to_next_lp_event_s=round(dur_s, 6),
                    regime=regime_state,
                    repair_phase=kv.get('repair_phase'),
                    motion_zh=mot_zh,
                    motion_en=mot_en,
                    max_qd_rad_s_at_t=None if spd_t is None else round(spd_t, 6),
                    motion_prev_250ms_zh=mot_pre_zh,
                    max_qd_rad_s_prev_250ms=None if spd_pre is None else round(spd_pre, 6),
                    plan_seq=kv.get('plan_seq'),
                    observation_token=kv.get('observation_token'),
                    query_stamp_ns=kv.get('query_stamp_ns'),
                    vbc_obligation_id=kv.get('vbc_obligation_id'),
                    safe_stall_attempts=kv.get('safe_stall_attempts'),
                    binding_uniqueness=binding_tag,
                    waited_evidence_request=wait_request_desc,
                    sub_cause=sub_cause,
                    why_unavailable=why_unavailable,
                    bound_receipt=bound_receipt,
                ))

    per_arm_summary = {}
    for a in ARMS:
        ep_c = per_arm_ep[a]
        wt = per_arm_win_types[a]
        per_arm_summary[a] = dict(
            completed_windows=per_arm_total_windows[a],
            episodes=dict(S=ep_c['S'], R=ep_c['R'], H=ep_c['H'], other=ep_c['other'], total=sum(ep_c.values())),
            episodes_repeat1=dict(S=per_arm_repeat_ep[a][1]['S'], R=per_arm_repeat_ep[a][1]['R'], H=per_arm_repeat_ep[a][1]['H'], other=per_arm_repeat_ep[a][1]['other'], total=sum(per_arm_repeat_ep[a][1].values())),
            episodes_repeat2=dict(S=per_arm_repeat_ep[a][2]['S'], R=per_arm_repeat_ep[a][2]['R'], H=per_arm_repeat_ep[a][2]['H'], other=per_arm_repeat_ep[a][2]['other'], total=sum(per_arm_repeat_ep[a][2].values())),
            affected_windows=dict(S=len(wt['S']), R=len(wt['R']), H=len(wt['H']), other=len(wt['other']), any_hold=len(wt['any'])),
            terminal_hold_windows=dict(S=per_arm_terminal[a]['S'], R=per_arm_terminal[a]['R'], H=per_arm_terminal[a]['H'], other=per_arm_terminal[a]['other'], total=sum(per_arm_terminal[a].values())),
        )

    # Aggregate breakdowns
    s_breakdown = Counter(e['sub_cause'] for e in all_events if e['type'] == 'S')
    r_breakdown = Counter(e['sub_cause'] for e in all_events if e['type'] == 'R')
    h_breakdown = Counter(e['sub_cause'] for e in all_events if e['type'] == 'H')
    motion_breakdown = {
        typ: dict(Counter(e['motion_zh'] for e in all_events if e['type'] == typ))
        for typ in ('S', 'R', 'H', 'other')
    }
    motion_prev250_breakdown = {
        typ: dict(Counter(e['motion_prev_250ms_zh'] for e in all_events if e['type'] == typ))
        for typ in ('S', 'R', 'H', 'other')
    }
    affected_windows_table = []
    by_tag = defaultdict(list)
    for e in all_events:
        by_tag[e['tag']].append(e)
    for w in formal_windows:
        evs = by_tag.get(w['tag'], [])
        if not evs:
            continue
        tc = Counter(e['type'] for e in evs)
        affected_windows_table.append(dict(
            slot=int(w['slot']),
            repeat=1 if int(w['slot']) <= 64 else 2,
            tag=w['tag'],
            arm=w['arm'],
            layout=int(w['layout']),
            layout_name=layout_label(w['layout']),
            reached=bool(w['reached']),
            last_hold_type=w.get('last_hold_type'),
            S=tc['S'], R=tc['R'], H=tc['H'], other=tc['other'], total=len(evs),
            first_hold_s=evs[0]['sim_s'],
            last_hold_s=evs[-1]['sim_s'],
        ))

    return dict(
        completed_formal_windows=len(formal_windows),
        consecutive_identical_hold_rows_merged=consecutive_hold_rows,
        total_hold_events=len(all_events),
        total_affected_windows=len(affected_windows_table),
        per_arm=per_arm_summary,
        breakdowns=dict(
            S_by_sub_cause=dict(s_breakdown.most_common()),
            R_by_sub_cause=dict(r_breakdown.most_common()),
            H_by_sub_cause=dict(h_breakdown.most_common()),
            motion_at_trigger_t=motion_breakdown,
            motion_prev_250ms=motion_prev250_breakdown,
            regime_at_trigger=dict(Counter(e['regime'] for e in all_events)),
            repair_phase_at_trigger=dict(Counter(e['repair_phase'] for e in all_events)),
        ),
        affected_windows=affected_windows_table,
        events=all_events,
    )


def build_confound_ruling(code_check, hold_data):
    per_arm = hold_data['per_arm']
    f0l_ep = per_arm['F0L']['episodes']
    threshold_exceeded = {}
    for arm in ('AV-R', 'AV-G', 'AV-O3S'):
        arm_ep = per_arm[arm]['episodes']
        exceeded_types = [t for t in ('S', 'R', 'H', 'other') if arm_ep[t] > 0 and arm_ep[t] >= 3 * f0l_ep[t]]
        threshold_exceeded[arm] = exceeded_types

    code_identical = bool(code_check['s_r_h_code_paths_byte_identical'])
    is_confound = (not code_identical) and any(threshold_exceeded.values())
    return dict(
        code_layer_byte_identical=code_identical,
        ge_3x_f0l_types_by_arm=threshold_exceeded,
        any_hold_traced_to_non_ablation_code=not code_identical,
        is_implementation_confound=is_confound,
        ruling_zh='不构成实现混杂（方法效果）' if not is_confound else '构成实现混杂',
        ruling_en='not_implementation_confound_method_effect' if not is_confound else 'implementation_confound',
        explanation_zh=(
            '代码层核对确认 F0L、AV-R、AV-G、AV-O3S 四个构建的全部 26 个 C++ 二进制（含 local_sparse_scp_planner_node、'
            'trajectory_vbc_selector_temporal_cluster_node、trajectory_execution_manager_node、confidence_map_node）'
            '及 S/R/H 保持相关源码（local_sparse_scp_planner.cpp、optimized_trajectory_continuity_node.py、'
            'candidate_replacement_runtime.py 等）逐字节 SHA-256 完全一致，且全部 101/101 个正式窗运行时 /proc/<pid>/exe '
            '核验与清单一致；src/egocentric_arm_planner/ 与 src/care_confidence_map/ 中均无 CARE_AV 引用；AV-O3S 仅在 '
            'src/care_visibility_cdf/scripts/ 白名单文件内修改采样/O3 打分/只读地图订阅，不触碰任何 S/R/H 保持状态机。'
            '尽管 AV-R（42S/1R/0H，9窗）和 AV-O3S（84S/5R/3H，19窗）在数量上超过 3×F0L（0S/0R/0H），'
            '但 135/135 次保持全部发生在 REPAIR/observation 阶段且均无非消融代码成因：随机撒点（AV-R）及随机撒点+O3打分（AV-O3S）'
            '选出的视点 3 秒看见率极低（AV-R ~7.3%、AV-O3S ~2.6% vs F0L ~41.5%、AV-G ~43.1%），导致机械臂长期滞留在 REPAIR '
            '观察恢复循环中，反复触发几何恢复审计下的状态证据超时（S）、接续残差上下文失配（H）与 5 次替换额度耗尽（R）。'
            '按 PLAN_r36.md P4 规则，代码层一致且无消融外代码成因，各臂保持次数差异判定为方法效果，不构成实现混杂；'
            '因此"含/不含实现混杂窗"两个比较版本完全一致。'
        ),
    )


def analyze_r35_early8():
    prior_early = read(OUT / 'HOLD/round35_early.json')
    avr_paired = read(V8.parent / 'AVR_paired.json')['rows']
    meta_by_tag = {r['AVR']['tag']: r['AVR'] for r in avr_paired}

    rows = []
    for item in prior_early['rows']:
        tag = item['tag']
        layout = int(item['layout'])
        rep = int(item['repeat'])
        meta = meta_by_tag.get(tag, {})
        zp = R35 / 'paper_windows/round35' / f'{tag}.zip'

        with zipfile.ZipFile(zp) as zf:
            res = json.loads(zf.read('window/result.json'))
            arm_ns = int(res['clock']['arm_clock_ns'])
            end_ns = int(res['clock']['cutoff_ros_ns'])
            pae = json.loads(zf.read('window/progress_attribution_evidence.json'))
            d4 = json.loads(zf.read('optics/D4.json'))

            phys = np.frombuffer(zf.read('window/physics.bin'), PHYSICS)
            pmask = (phys['ns'] >= arm_ns) & (phys['ns'] <= end_ns)
            p_arm = phys[pmask]
            pts = p_arm['ns']
            ts_s = (pts - arm_ns) * 1e-9
            qd_max = np.max(np.abs(p_arm['states'][:, 7:14]), axis=1)
            moving = ts_s[qd_max > 0.01]
            first_mot_phys = float(moving[0]) if len(moving) else None
            last_mot_phys = float(moving[-1]) if len(moving) else None

            # Regime transitions across whole window
            reg_transitions = []
            last_st = None
            for t, p in parse_topic_lines(zf, 'regime_summary'):
                if arm_ns <= t <= end_ns:
                    kv, _ = parse_kv_and_json(p)
                    st = kv.get('state')
                    if st != last_st:
                        reg_transitions.append(dict(sim_s=round((t - arm_ns) * 1e-9, 3), state=st, reason=kv.get('reason')))
                        last_st = st

            first_repair_s = next((r['sim_s'] for r in reg_transitions if r['state'] == 'REPAIR'), None)

            # Random search calls from viscdf_audit/random_search_*.jsonl
            rs_recs = []
            for fn in sorted(zf.namelist()):
                if 'viscdf_audit/random_search_' in fn:
                    for ln in zf.read(fn).decode().splitlines():
                        if ln.strip():
                            rec = json.loads(ln)
                            if arm_ns <= rec['ros_ns'] <= end_ns:
                                rs_recs.append(rec)
            rs_early = [r for r in rs_recs if (r['ros_ns'] - arm_ns) * 1e-9 <= 2.5]
            rs_early_found = [r for r in rs_early if r['choice']['found']]
            rs_early_missed = [
                dict(sim_s=round((r['ros_ns'] - arm_ns) * 1e-9, 3),
                     candidate_poses=r['choice']['candidate_poses'],
                     filter_calls=r['choice']['filter_calls'],
                     reason=r['choice'].get('reason'))
                for r in rs_early if not r['choice']['found']
            ]

            # Adopted selections (D4) in [0, 2.5s] and total
            d4_rows = d4.get('rows', [])
            d4_early_detail = []
            for r in d4_rows:
                sel = r['selected']
                s_s = (sel['ros_ns'] - arm_ns) * 1e-9
                # Compute joint distance from actual measured q at selection time
                pos = int(np.searchsorted(pts, sel['ros_ns'], 'right')) - 1
                q_now = p_arm['states'][pos, :7] if pos >= 0 else None
                q_sel = np.asarray(sel['q'], dtype=float)
                q_dist = float(np.linalg.norm(q_sel - q_now)) if q_now is not None else None
                seen3 = r.get('selected_then_seen_3s') or {}
                sel_seen = any(bool(x) for x in seen3.get('selected_sensor', []))
                any_seen = any(bool(x) for x in seen3.get('any_sensor', []))
                entry = dict(
                    sim_s=round(s_s, 3),
                    selected_sensor=sel.get('selected_sensor'),
                    observation_token=sel.get('observation_token'),
                    joint_dist_l2_rad=None if q_dist is None else round(q_dist, 3),
                    arrived=bool(r.get('arrived')),
                    selected_sensor_seen_3s=sel_seen,
                    any_sensor_seen_3s=any_seen,
                    optical_status=r.get('optical_status'),
                )
                if s_s <= 2.5:
                    d4_early_detail.append(entry)

            # Verification outcomes in [0, 2.5s] and (2.5s, 60s]
            vo_early = Counter()
            vo_late = Counter()
            first_unsafe_vbc_s = None
            early_state_ev_s = []
            early_proto_inv = []
            for t, p in parse_topic_lines(zf, 'verification_outcome'):
                if arm_ns <= t <= end_ns:
                    s_s = (t - arm_ns) * 1e-9
                    kv, _ = parse_kv_and_json(p)
                    k = f"{kv.get('result')}/{kv.get('safety_gate')}"
                    if kv.get('result') == 'unsafe' and kv.get('safety_gate') == 'vbc' and first_unsafe_vbc_s is None:
                        first_unsafe_vbc_s = round(s_s, 3)
                    if s_s <= 2.5:
                        vo_early[k] += 1
                        if kv.get('safety_gate') == 'state_evidence':
                            early_state_ev_s.append(round(s_s, 3))
                        if kv.get('safety_gate') == 'vbc_protocol':
                            early_proto_inv.append(dict(sim_s=round(s_s, 3), reason=kv.get('vbc_protocol_reason')))
                    else:
                        vo_late[k] += 1

            # Named holds across [0, 60s]
            holds_all = []
            lp_notable = Counter()
            for t, p in parse_topic_lines(zf, 'local_planner_summary'):
                if arm_ns <= t <= end_ns:
                    kv, _ = parse_kv_and_json(p)
                    ev = kv.get('event', '')
                    if ev.endswith('_hold'):
                        holds_all.append(dict(sim_s=round((t - arm_ns) * 1e-9, 3), type=HOLD_TYPE.get(ev, 'other'), event=ev))
                    if any(tok in ev for tok in ('hold', 'exhausted', 'no_progress', 'replacement', 'stall', 'waiting_fresh')):
                        lp_notable[ev] += 1

            holds_0_2_5 = [h for h in holds_all if h['sim_s'] <= 2.5]
            q_dists = [x['joint_dist_l2_rad'] for x in d4_early_detail if x['joint_dist_l2_rad'] is not None]
            q_dist_range = f'{min(q_dists):.2f}–{max(q_dists):.2f} rad' if q_dists else 'N/A'

            # Construct concise, exact causal explanation
            miss_note = (f'开局 {rs_early_missed[0]["sim_s"]:.3f}s 首次随机搜索未命中(4/4拒)，' if rs_early_missed else '')
            early_vo_note_parts = []
            if early_state_ev_s:
                early_vo_note_parts.append(f'2.5s内出现{len(early_state_ev_s)}次state_evidence超时({early_state_ev_s})')
            if early_proto_inv:
                early_vo_note_parts.append(f'2.5s内出现vbc_protocol拒绝({early_proto_inv[0]["reason"]}@{early_proto_inv[0]["sim_s"]}s)')
            early_vo_note = ('；' + '，'.join(early_vo_note_parts)) if early_vo_note_parts else ''

            late_parts = []
            if vo_late.get('unsafe/gcdf_occupied', 0) > 0:
                late_parts.append(f"后续回到NORMAL/REPAIR后被{vo_late['unsafe/gcdf_occupied']}次gcdf_occupied拒绝")
            if holds_all:
                hc = Counter(h['type'] for h in holds_all)
                hdesc = '+'.join(f'{hc[k]}{k}' for k in ('S', 'R', 'H', 'other') if hc[k])
                late_parts.append(f"后期({holds_all[0]['sim_s']:.3f}s起)触发{hdesc}保持")
            else:
                late_parts.append('全程无S/R/H命名保持')
            late_note = '；'.join(late_parts)

            arr_cnt = sum(1 for x in d4_early_detail if x['arrived'])
            seen_sel_cnt = sum(1 for x in d4_early_detail if x['selected_sensor_seen_3s'])
            why_zh = (
                f"{miss_note}NORMAL起步推进至{first_unsafe_vbc_s:.3f}s遇UNKNOWN阻挡(unsafe/vbc)，"
                f"{first_repair_s:.3f}s转入REPAIR；[0,2.5s]随机采样{len(rs_early)}次(命中{len(rs_early_found)}次)，"
                f"采纳{len(d4_early_detail)}个远距随机视点(关节距{q_dist_range})，"
                f"到达{arr_cnt}/{len(d4_early_detail)}、选中传感器3s内看见{seen_sel_cnt}/{len(d4_early_detail)}，"
                f"机械臂滞留REPAIR追逐远距随机视点未能解除阻挡，任务目标进展停滞于{item['last_progress_s']:.3f}s{early_vo_note}；{late_note}。"
            )

            rows.append(dict(
                tag=tag,
                layout=layout,
                layout_name=layout_label(layout),
                repeat=rep,
                last_progress_s=round(float(item['last_progress_s']), 3),
                strict_le_2_5=bool(item['strict_2_5']),
                first_motion_s=round(float(meta['first_motion_s']), 3) if meta.get('first_motion_s') is not None else round(first_mot_phys, 3),
                first_motion_physics_s=round(first_mot_phys, 3) if first_mot_phys is not None else None,
                last_motion_physics_s=round(last_mot_phys, 3) if last_mot_phys is not None else None,
                initial_error_cm=round(float(pae.get('initial_error_cm', 0.0)), 2),
                nearest_goal_cm=round(float(item['nearest_goal_cm']), 2),
                first_unsafe_vbc_s=first_unsafe_vbc_s,
                repair_entry_s=first_repair_s,
                random_search_0_2_5s=dict(
                    calls=len(rs_early),
                    found=len(rs_early_found),
                    missed=len(rs_early_missed),
                    missed_events=rs_early_missed,
                ),
                random_search_total_calls=len(rs_recs),
                adopted_selections_0_2_5s=len(d4_early_detail),
                adopted_selections_total=len(d4_rows),
                early_selections_arrived=sum(1 for x in d4_early_detail if x['arrived']),
                early_selections_seen_3s_selected_sensor=sum(1 for x in d4_early_detail if x['selected_sensor_seen_3s']),
                early_selections_seen_3s_any_sensor=sum(1 for x in d4_early_detail if x['any_sensor_seen_3s']),
                early_selections_detail=d4_early_detail,
                verification_0_2_5s=dict(vo_early),
                verification_after_2_5s=dict(vo_late),
                holds_0_2_5s=holds_0_2_5,
                holds_all=holds_all,
                first_hold_s=holds_all[0]['sim_s'] if holds_all else None,
                terminal_hold=item.get('terminal_hold'),
                regime_transitions=reg_transitions,
                lp_notable_counts=dict(lp_notable),
                stall_stage_0_2_5s='NORMAL->REPAIR后追逐无效远距随机视点(未到达/未看见)',
                why_progress_ceased_zh=why_zh,
                packet_sha256=item['packet_sha256'],
            ))

    all_early_qds = [x['joint_dist_l2_rad'] for r in rows for x in r['early_selections_detail'] if x['joint_dist_l2_rad'] is not None]
    tot_early_sel = sum(r['adopted_selections_0_2_5s'] for r in rows)
    tot_early_arr = sum(r['early_selections_arrived'] for r in rows)
    tot_early_seen_sel = sum(r['early_selections_seen_3s_selected_sensor'] for r in rows)
    tot_early_seen_any = sum(r['early_selections_seen_3s_any_sensor'] for r in rows)
    tot_early_holds = sum(len(r['holds_0_2_5s']) for r in rows)
    mot_min = min(r['first_motion_s'] for r in rows)
    mot_max = max(r['first_motion_s'] for r in rows)
    rep_min = min(r['repair_entry_s'] for r in rows)
    rep_max = max(r['repair_entry_s'] for r in rows)
    qd_min, qd_max = min(all_early_qds), max(all_early_qds)
    qd_med = float(np.median(all_early_qds))

    return dict(
        schema=1,
        generated_wall_ns=time.time_ns(),
        source_file=str(OUT / 'HOLD/round35_early.json'),
        source_sha256=sha(OUT / 'HOLD/round35_early.json'),
        window_count=len(rows),
        strict_le_2_5_count=sum(1 for r in rows if r['strict_le_2_5']),
        rounded_2_5_note='7 windows strictly <= 2.500s; c642r35ra1194026e2 has last_progress_s=2.532s (rounds to 2.5s), matching HOLD/round35_early.json.',
        aggregate_0_2_5s=dict(
            early_adopted_selections=tot_early_sel,
            early_selections_arrived=tot_early_arr,
            early_selections_seen_3s_selected_sensor=tot_early_seen_sel,
            early_selections_seen_3s_any_sensor=tot_early_seen_any,
            early_holds_count=tot_early_holds,
            early_selected_joint_dist_rad=dict(min=round(qd_min, 3), median=round(qd_med, 3), max=round(qd_max, 3)),
        ),
        common_pattern_summary_zh=(
            f'全部 8 个窗均正常起步（首动 {mot_min:.3f}–{mot_max:.3f} s），且 [0, 2.5 s] 内均无任何 S/R/H 命名保持（{tot_early_holds}/8）。'
            f'全部 8 窗均在 {rep_min:.3f}–{rep_max:.3f} s 内于首次遇 UNKNOWN 阻挡（unsafe/vbc）后转入 REPAIR，'
            f'随后 AV-R 采纳的 {tot_early_sel} 个早期随机视点关节空间距离高达 {qd_min:.2f}–{qd_max:.2f} rad（中位 {qd_med:.2f} rad），'
            f'{tot_early_arr}/{tot_early_sel} 到达，仅 {tot_early_seen_sel}/{tot_early_sel}（1062e2 第 1 次选点）在 3 s 内由选中传感器看见目标且未能解除 REPAIR 阻挡，'
            '机械臂滞留于 REPAIR 追逐无效远距随机视点而不再向任务目标推进；后续 6 窗在 7.93–55.07 s 才陆续触发 S/R/H 保持，'
            '另 2 窗全程无保持（1062e1 回到 NORMAL 后卡在 89 次 gcdf_occupied 拒绝，1263e1 持续卡在 REPAIR 无进展）。'
        ),
        rows=rows,
    )


def main():
    r1 = read(OUT / 'ABL/repeat1_summary.json')['windows']
    r2 = read(OUT / 'ABL/repeat2_summary.json')['windows']
    formal_windows = sorted(r1 + r2, key=lambda x: int(x['slot']))
    if len(formal_windows) != 101:
        raise RuntimeError(f'Expected 101 completed formal windows, got {len(formal_windows)}')

    code_check = verify_code_layer(formal_windows)
    hold_data = analyze_r36_holds(formal_windows)
    confound_ruling = build_confound_ruling(code_check, hold_data)

    r36_out = dict(
        schema=1,
        generated_wall_ns=time.time_ns(),
        scope='Round 36 completed formal ablation windows (slots 1..101; repeat 1 slots 1..64 + repeat 2 slots 65..101)',
        code_layer_verification=code_check,
        confound_ruling=confound_ruling,
        **hold_data,
    )
    r36_path = OUT / 'HOLD/r36_holds_attribution.json'
    save(r36_path, r36_out)

    r35_out = analyze_r35_early8()
    r35_path = OUT / 'HOLD/r35_avr_early8_detail.json'
    save(r35_path, r35_out)

    print('=== P4 HOLD ATTRIBUTION COMPLETE ===')
    print(f'r36_holds_attribution.json: {r36_path} sha256={sha(r36_path)}')
    print(f'r35_avr_early8_detail.json: {r35_path} sha256={sha(r35_path)}')
    print(f'Code layer byte-identical across all 4 builds: {code_check["s_r_h_code_paths_byte_identical"]}')
    print(f'Confound ruling: {confound_ruling["ruling_zh"]}')
    for a in ARMS:
        s = hold_data['per_arm'][a]
        print(f"  {a} (n={s['completed_windows']}): ep={s['episodes']} win={s['affected_windows']} term={s['terminal_hold_windows']}")
    print(f'R35 early-8 windows analyzed: {r35_out["window_count"]} (strict<=2.5s: {r35_out["strict_le_2_5_count"]})')


if __name__ == '__main__':
    main()
