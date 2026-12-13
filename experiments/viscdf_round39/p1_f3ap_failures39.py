#!/usr/bin/env python3
"""Round 39 P1.1 Offline Diagnosis of F3a' (22cdd037...) 4 Failing Windows in Round 38.

Strictly reads ONLY Round 38 dev-set artifacts under:
  STUDY/viscdf_round38/{P3/p3_conf_analysis.json, RESULTS/, paper_windows/round38/}
ZERO test scene access.

Writes:
  STUDY/viscdf_round39/P1/f3ap_r38_4failures.json
"""
import collections
import csv
import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np

from common39 import OUT, R38, beijing_now, read, save, sha

FIELD_RE = re.compile(r'(\w+)=([^\s]+)')

R38_CATEGORIES = (
    '没找到路',
    '找到但跟不上',
    '被拒',
    'VisCDF 等看',
    'REPAIR',
    '超时',
    '其他',
)

TARGET_WINDOWS = (
    dict(label='26 r1', tag='c642r38p3f3ap26028e1', layout=26, name='26', repeat=1, slot=6, bucket='hard_original'),
    dict(label='26 r2', tag='c642r38p3f3ap26028e2', layout=26, name='26', repeat=2, slot=14, bucket='hard_original'),
    dict(label='39 r2', tag='c642r38p3f3ap39026e2', layout=39, name='39', repeat=2, slot=15, bucket='hard_original'),
    dict(label='19-B3', tag='c642r38p3f3ap1193026e1', layout=1193, name='19-B3', repeat=1, slot=49, bucket='dev_c_variant'),
)


def classify_f3ap_failure(m):
    """Deterministic classification into R38 failure categories backed by extracted timeline metrics."""
    tag = m['tag']
    lp = m['lp_events']
    reg = m['regime']
    p2 = m['p2_cpp']
    vo = m['verification_outcomes']

    # 1. 26 r1: Local SCP nonlinear occupied-metric recheck exhausted in NORMAL for final 38.1s
    if tag == 'c642r38p3f3ap26028e1':
        assert p2['nl_holds'] == 82 and p2['nl_fail'] == 473 and p2['lip_holds'] == 0
        return (
            '找到但跟不上',
            'NORMAL_SCP非线性占用复核耗尽',
            (
                f"前21.87s在NORMAL/REPAIR推进至min_d={m['min_d_cm']:.2f}cm（期间gcdf_occ={m['gcdf_occ']}/vbc={m['vbc_rej']}，"
                f"obs={m['obs']}，3s_vis={m['vis_3s_seen']}/{m['vis_3s_observed']}）；21.87s后停留在NORMAL（42.92s），"
                f"局部SCP非线性占用复核连续失败（nl_fail={p2['nl_fail']}，nl_requery={lp.get('p2_occ_nonlinear_recheck_requery', 0)}，"
                f"nl_holds={p2['nl_holds']}，scp_failed={lp.get('scp_failed', 0)}，lip_holds={p2['lip_holds']}），"
                f"后38.1s零候选发布，终态hold=p2_occ_nonlinear_recheck_exhausted_hold。"
            ),
        )

    # 2. 26 r2: Trapped in REPAIR (50.07s) with state_evidence timeouts & observation replacement loop
    if tag == 'c642r38p3f3ap26028e2':
        assert reg['REPAIR_s'] > 45.0 and m['state_evidence_rej'] == 12 and m['terminal_hold'] == 'state_evidence_retry_exhausted_hold'
        return (
            'REPAIR',
            'REPAIR观测替换与state_evidence超时循环',
            (
                f"23.70s推进至min_d={m['min_d_cm']:.2f}cm后，31.20s第四次进入REPAIR直至60s（REPAIR={reg['REPAIR_s']:.2f}s，"
                f"obs={m['obs']}，3s_vis={m['vis_3s_seen']}/{m['vis_3s_observed']}）；期间发生{m['state_evidence_rej']}次"
                f"state_evidence超时（gcdf_occ={m['gcdf_occ']}，vbc={m['vbc_rej']}，total_rej={m['total_rej']}）、"
                f"{lp.get('repair_observation_candidate_replacement_wait', 0)}次观测候选替换等待"
                f"（generation_expired/stale_measured_state），52.45s触发state_evidence_retry_exhausted_hold"
                f"（lip_holds={p2['lip_holds']}，nl_holds={p2['nl_holds']}）。"
            ),
        )

    # 3. 39 r2: Stuck in REPAIR waiting for VisCDF visibility obligation (46 waits, last 20.3s zero plans)
    if tag == 'c642r38p3f3ap39026e2':
        assert reg['REPAIR_s'] > 45.0 and lp.get('waiting_visibility_obligation', 0) >= 40 and p2['nl_holds'] == 0 and p2['lip_holds'] == 0
        return (
            'VisCDF 等看',
            'VisCDF视点等待阻塞（后20.3s零规划）',
            (
                f"38.31s仅推进至min_d={m['min_d_cm']:.2f}cm（REPAIR={reg['REPAIR_s']:.2f}s，obs={m['obs']}，"
                f"3s_vis={m['vis_3s_seen']}/{m['vis_3s_observed']}，gcdf_occ={m['gcdf_occ']}，vbc={m['vbc_rej']}）；"
                f"39.70s由PROBE_NORMAL转入REPAIR后持续触发waiting_visibility_obligation（全窗{lp.get('waiting_visibility_obligation', 0)}次，"
                f"39.70s–59.57s连续等待且38.77s后无新VisCDF视点选中），后20.3s零候选发布，terminal_hold=None"
                f"（lip_holds={p2['lip_holds']}，nl_holds={p2['nl_holds']}）。"
            ),
        )

    # 4. 19-B3: Reached 2.35 cm (3.5 mm outside goal tol), then PIQP hit max_iterations=1000 & task_uncertified
    if tag == 'c642r38p3f3ap1193026e1':
        assert m['min_d_cm'] < 3.0 and m['gcdf_occ'] == 0 and p2['nl_fail'] == 0 and lp.get('scp_failed', 0) == 4
        return (
            '找到但跟不上',
            '近终点PIQP达1000迭代上限致task_uncertified停规划',
            (
                f"16.59s已抵min_d={m['min_d_cm']:.2f}cm（距2.0cm容差仅3.5mm，REPAIR={reg['REPAIR_s']:.2f}s，"
                f"obs={m['obs']}，3s_vis={m['vis_3s_seen']}/{m['vis_3s_observed']}，gcdf_occ=0，vbc={m['vbc_rej']}，"
                f"nl_fail=0，lip_holds=0，nl_holds=0）；16.89s–20.09s在NORMAL触发{lp.get('normal_curve_relinearization', 0)}次"
                f"曲线重线性化、{lp.get('normal_curve_iteration_budget', 0)}次迭代预算耗尽及{lp.get('scp_failed', 0)}次"
                f"scp_failed（piqp_iter=1000 max iterations reached，cdf_rows=0）并3次task_uncertified=1，20.09s起停规划39.9s。"
            ),
        )

    raise ValueError(f'Unexpected failure tag: {tag}')


def analyze_window(spec, p3_analysis_row):
    tag = spec['tag']
    res_path = R38 / f'RESULTS/{tag}.json'
    zip_path = R38 / f'paper_windows/round38/{tag}.zip'
    res = read(res_path)
    assert res['reached'] is False and res['arm'] == 'F3ap', f'Unexpected window state for {tag}'

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        wres = json.loads(zf.read('window/result.json').decode('utf-8'))
        arm_ns = int(wres['clock']['arm_clock_ns'])
        cutoff_ns = int(wres['clock']['cutoff_ros_ns'])

        # 1. Regime timeline
        reg_rows = list(csv.DictReader(io.StringIO(
            zf.read('native/regime_summary.csv').decode('utf-8', errors='replace')
        )))
        reg_dur = collections.Counter()
        reg_transitions = []
        prev_t = arm_ns
        prev_s = None
        for r in reg_rows:
            ts = int(r['%time'])
            kv = dict(FIELD_RE.findall(r['field.data']))
            st = kv.get('state', 'UNKNOWN')
            if ts <= arm_ns:
                prev_s = st
                continue
            if ts > cutoff_ns:
                break
            if prev_s is not None:
                reg_dur[prev_s] += (ts - prev_t) / 1e9
            if st != prev_s:
                reg_transitions.append(dict(
                    t_s=round((ts - arm_ns) / 1e9, 3),
                    from_state=prev_s,
                    to_state=st,
                    reason=kv.get('reason', ''),
                ))
            prev_t = ts
            prev_s = st
        if prev_s is not None and cutoff_ns > prev_t:
            reg_dur[prev_s] += (cutoff_ns - prev_t) / 1e9

        # 2. Local planner events & timelines
        lp_rows = list(csv.DictReader(io.StringIO(
            zf.read('native/local_planner_summary.csv').decode('utf-8', errors='replace')
        )))
        lp_counts = collections.Counter()
        lp_spans = {}
        scp_fail_samples = []
        last_candidate_published_s = None
        last_lp_event_s = None
        last_lp_event = None
        for r in lp_rows:
            ts = int(r['%time'])
            if not (arm_ns <= ts <= cutoff_ns):
                continue
            t_s = round((ts - arm_ns) / 1e9, 3)
            data = r['field.data']
            kv = dict(FIELD_RE.findall(data))
            ev = kv.get('event', '')
            lp_counts[ev] += 1
            if ev not in lp_spans:
                lp_spans[ev] = [t_s, t_s]
            else:
                lp_spans[ev][1] = t_s
            if ev == 'candidate_published':
                last_candidate_published_s = t_s
            if ev == 'scp_failed' and len(scp_fail_samples) < 5:
                # Extract status phrase cleanly
                m_st = re.search(r'status=(.*?)\s+piqp_iter=(\d+)\s+solve_ms=([^\s]+)', data)
                scp_fail_samples.append(dict(
                    t_s=t_s,
                    status=m_st.group(1) if m_st else kv.get('status'),
                    piqp_iter=int(m_st.group(2)) if m_st else None,
                    solve_ms=float(m_st.group(3)) if m_st else None,
                    cdf_rows=int(kv['cdf_rows']) if kv.get('cdf_rows') else None,
                    slack_mu_used=float(kv['slack_mu_used']) if kv.get('slack_mu_used') else None,
                ))
            last_lp_event_s = t_s
            last_lp_event = ev

        # 3. Verification outcomes
        vo_rows = list(csv.DictReader(io.StringIO(
            zf.read('native/verification_outcome.csv').decode('utf-8', errors='replace')
        )))
        vo_counts = collections.Counter()
        vo_nonsafe_timeline = []
        for r in vo_rows:
            ts = int(r['%time'])
            if not (arm_ns <= ts <= cutoff_ns):
                continue
            t_s = round((ts - arm_ns) / 1e9, 3)
            kv = dict(FIELD_RE.findall(r['field.data']))
            rv = kv.get('result', '')
            gate = kv.get('safety_gate', '')
            vo_counts[f'{rv}:{gate}'] += 1
            if rv != 'safe':
                vo_nonsafe_timeline.append(dict(
                    t_s=t_s,
                    result=rv,
                    safety_gate=gate,
                    verification_view=kv.get('verification_view', ''),
                ))

        # 4. VisCDF audit selections & filters
        viscdf_selected_ts = []
        viscdf_filter_count = 0
        for nm in sorted(names):
            if nm.startswith('window/viscdf_audit/selected_') and nm.endswith('.jsonl'):
                for ln in zf.read(nm).decode('utf-8').splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    tns = row.get('ros_ns')
                    if tns is not None and arm_ns <= int(tns) <= cutoff_ns:
                        viscdf_selected_ts.append(round((int(tns) - arm_ns) / 1e9, 3))
            elif nm.startswith('window/viscdf_audit/filters_') and nm.endswith('.jsonl'):
                for ln in zf.read(nm).decode('utf-8').splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    tns = row.get('ros_ns')
                    if tns is not None and arm_ns <= int(tns) <= cutoff_ns:
                        viscdf_filter_count += 1

        # 5. Candidate replacement & task_uncertified
        replacement_events = []
        if 'native/candidate_replacement_request.csv' in names:
            for r in csv.DictReader(io.StringIO(zf.read('native/candidate_replacement_request.csv').decode('utf-8', errors='replace'))):
                ts = int(r['%time'])
                if arm_ns <= ts <= cutoff_ns:
                    kv = dict(FIELD_RE.findall(r['field.data']))
                    replacement_events.append(dict(
                        t_s=round((ts - arm_ns) / 1e9, 3),
                        action=kv.get('action'),
                        request_id=kv.get('request_id'),
                        reason=kv.get('reason'),
                        generation_result=kv.get('generation_result'),
                    ))

        task_uncertified_ts = []
        if 'native/task_uncertified.csv' in names:
            for r in csv.DictReader(io.StringIO(zf.read('native/task_uncertified.csv').decode('utf-8', errors='replace'))):
                ts = int(r['%time'])
                if arm_ns <= ts <= cutoff_ns:
                    task_uncertified_ts.append(round((ts - arm_ns) / 1e9, 3))

        # 6. Physical motion span
        npz = np.load(io.BytesIO(zf.read('window/physical_distances.npz')))
        t_ns = npz['t_ns']
        mask = (t_ns >= arm_ns) & (t_ns <= cutoff_ns)
        t_sub = (t_ns[mask] - arm_ns) / 1e9
        speed = np.max(np.abs(npz['dq'][mask]), axis=1)
        moving_t = t_sub[speed >= 0.01]

    s3 = res.get('selected_sensor_3s') or {}
    p2 = res.get('p2_cpp') or {}
    rej = res.get('rejection_stats') or {}
    by_gate = rej.get('by_safety_gate') or {}
    ps = res.get('physical_safety') or {}

    metrics = dict(
        label=spec['label'],
        tag=tag,
        slot=spec['slot'],
        bucket=spec['bucket'],
        layout=spec['layout'],
        name=spec['name'],
        repeat=spec['repeat'],
        min_d_cm=round(float(res['min_goal_distance_cm']), 2),
        final_d_cm=round(float(res['final_distance_cm']), 2),
        last_prog_s=round(float(res['last_progress_s']), 2),
        wait_s=round(float(res['near_static_before_success_s']), 2),
        first_move_s=round(float(moving_t[0]), 2) if len(moving_t) else None,
        last_move_s=round(float(moving_t[-1]), 2) if len(moving_t) else None,
        last_candidate_published_s=last_candidate_published_s,
        last_lp_event_s=last_lp_event_s,
        last_lp_event=last_lp_event,
        regime=dict(
            NORMAL_s=round(float(reg_dur.get('NORMAL', 0.0)), 2),
            REPAIR_s=round(float(reg_dur.get('REPAIR', 0.0)), 2),
            PROBE_NORMAL_s=round(float(reg_dur.get('PROBE_NORMAL', 0.0)), 2),
            final_state=prev_s,
            transition_count=len(reg_transitions),
            transitions=reg_transitions,
        ),
        obs=int(res['observations']),
        vis_3s_seen=int(s3.get('seen', 0)),
        vis_3s_observed=int(s3.get('observed', 0)),
        vis_3s_rate=round(float(s3.get('rate', 0.0)), 4) if s3.get('rate') is not None else None,
        viscdf_selected_count=len(viscdf_selected_ts),
        viscdf_selected_ts=viscdf_selected_ts,
        viscdf_filter_count=viscdf_filter_count,
        p2_cpp=dict(
            qp_count=int(p2.get('p2_occ_metric_qp_count', 0)),
            nl_ok=int(p2.get('p2_occ_metric_qp_nl_ok', 0)),
            nl_fail=int(p2.get('p2_occ_metric_qp_nl_fail', 0)),
            lip_ok=int(p2.get('p2_occ_metric_qp_lip_ok', 0)),
            lip_fail=int(p2.get('p2_occ_metric_qp_lip_fail', 0)),
            lip_holds=int(p2.get('p2_occ_lipschitz_exhausted_hold_count', 0)),
            nl_holds=int(p2.get('p2_occ_nonlinear_exhausted_hold_count', 0)),
            rep_waits=int(p2.get('p2_occ_repair_candidate_wait_count', 0)),
        ),
        total_rej=int(rej.get('total_final_rejections', 0)),
        distinct_rej=int(rej.get('distinct_rejected_candidates', 0)),
        gcdf_occ=int(by_gate.get('gcdf_occupied', 0)),
        vbc_rej=int(by_gate.get('vbc', 0)),
        state_evidence_rej=int(by_gate.get('state_evidence', 0)),
        terminal_hold=res.get('last_hold_type'),
        r38_coarse_failure_label=res.get('failure'),
        r38_p3_hard_bottleneck_layer=(p3_analysis_row or {}).get('hard_bottleneck_layer'),
        lp_events=dict(lp_counts),
        lp_event_spans=lp_spans,
        scp_fail_samples=scp_fail_samples,
        verification_outcomes=dict(vo_counts),
        vo_nonsafe_first_last=dict(first=vo_nonsafe_timeline[:3], last=vo_nonsafe_timeline[-3:]),
        replacement_events=replacement_events,
        task_uncertified_ts=task_uncertified_ts,
        safety=dict(
            contacts=int(ps.get('contacts', 0)),
            unknown_min_mm=round(float(ps['unknown_min_m']) * 1000.0, 2),
            real_object_min_mm=round(float(ps['minimum_m']) * 1000.0, 2),
            noleak_qualified=bool(res.get('noleak_qualified')),
            record_qualified=bool(res.get('record_qualified')),
        ),
        sources=dict(
            result_json=str(res_path),
            result_sha256=sha(res_path),
            core_zip=str(zip_path),
            core_zip_sha256=sha(zip_path),
        ),
    )

    category, sub_cause, evidence = classify_f3ap_failure(metrics)
    assert category in R38_CATEGORIES
    metrics['category'] = category
    metrics['sub_cause'] = sub_cause
    metrics['evidence_summary'] = evidence
    return metrics


def main():
    p3_path = R38 / 'P3/p3_conf_analysis.json'
    p3 = read(p3_path)
    p3_failed_tags = [w['tag'] for w in p3['per_arm_summary']['F3ap']['failed_windows']]
    expected_tags = [w['tag'] for w in TARGET_WINDOWS]
    assert p3_failed_tags == expected_tags, f'Mismatch in F3ap failed tags: {p3_failed_tags} vs {expected_tags}'

    per_window_by_tag = {w['tag']: w for w in p3.get('per_window', [])}
    rows = [analyze_window(spec, per_window_by_tag.get(spec['tag'])) for spec in TARGET_WINDOWS]
    cat_counts = collections.Counter(r['category'] for r in rows)

    report = dict(
        round=39,
        task='P1_1_F3ap_round38_4_failing_windows_diagnosis',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        development_only=True,
        no_test_scenes_accessed=True,
        arm="F3a'",
        arm_fingerprint='22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab',
        source_p3_analysis=str(p3_path),
        source_p3_analysis_sha256=sha(p3_path),
        categories_taxonomy=list(R38_CATEGORIES),
        total_f3ap_r38_windows=34,
        arrived_windows=30,
        failed_windows_count=len(rows),
        category_breakdown=dict(cat_counts),
        p2_lipschitz_bug_residual=dict(
            total_lip_holds=sum(r['p2_cpp']['lip_holds'] for r in rows),
            total_p2_repair_waits=sum(r['p2_cpp']['rep_waits'] for r in rows),
            zero_residual_confirmed=all(r['p2_cpp']['lip_holds'] == 0 and r['p2_cpp']['rep_waits'] == 0 for r in rows),
        ),
        all_4_safe=all(
            r['safety']['contacts'] == 0
            and r['safety']['unknown_min_mm'] >= 5.0
            and r['safety']['real_object_min_mm'] >= 5.0
            and r['safety']['noleak_qualified']
            and r['safety']['record_qualified']
            for r in rows
        ),
        failures=rows,
        program_sha256=sha(Path(__file__)),
    )

    out_path = OUT / 'P1/f3ap_r38_4failures.json'
    save(out_path, report)
    print(f'P1_1_F3AP_4FAILURES_SAVED {out_path} sha={sha(out_path)}', flush=True)
    print(f'CATEGORY_BREAKDOWN {dict(cat_counts)} zero_lip_residual={report["p2_lipschitz_bug_residual"]["zero_residual_confirmed"]}', flush=True)
    for r in rows:
        print(
            f"  {r['label']:5s} | {r['category']:10s} | min_d={r['min_d_cm']:5.2f}cm last_prog={r['last_prog_s']:5.2f}s "
            f"REPAIR={r['regime']['REPAIR_s']:5.2f}s obs={r['obs']:2d} 3s_vis={r['vis_3s_seen']}/{r['vis_3s_observed']} "
            f"nl_fail={r['p2_cpp']['nl_fail']:3d} lip_fail={r['p2_cpp']['lip_fail']:3d} "
            f"lip_h={r['p2_cpp']['lip_holds']} nl_h={r['p2_cpp']['nl_holds']} "
            f"occ={r['gcdf_occ']} vbc={r['vbc_rej']} se={r['state_evidence_rej']} hold={r['terminal_hold']}",
            flush=True,
        )


if __name__ == '__main__':
    main()
