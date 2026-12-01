"""Collect measured Round 14 facts without converting diagnostic data into release passes."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math
import numpy as np
from round12_holds import qp_attempts
from run_round8_regression import STUDY, load, save


def collect(root):
    out = root / STUDY / '612_round14'
    windows = []
    ledgers = defaultdict(list)
    routes = defaultdict(Counter)
    for stage in ('c', 'g', 'h'):
        for source in sorted((out / stage / 'metrics').glob('*/metrics.json')):
            m = load(source)
            tag = m['tag']
            group = m['registered']['group']
            ledger = load(out / 'ledger' / tag / 'summary.json')
            evidence = load(out / 'evidence' / tag / 'summary.json')
            strict = load(out / 'strict' / tag / (tag + '_summary.json'))
            native = qp_attempts(root / '.runtime_tmp' / tag / 'baseline/fixed/runtime', tag)
            arm = m['clock']['arm_clock_ns']
            qp = Counter(x['status'] for x in native.values() if arm <= x['ros_ns'] < arm + 60_000_000_000)
            timeline=load(source.parent/'window_scores'/(tag+'.json'))['timeline']['trajectories']
            slack=[]
            for t in timeline:
                keys=('tracker_accept_wall_s','tracker_accept_ros_s','brake_ros_s','next_tracker_accept_wall_s')
                if t.get('next_in_window') and arm <= t['exec_ns'] < arm+60_000_000_000 and all(t.get(k) is not None for k in keys):
                    # At RTF=1, the prefix's ROS duration is its available wall budget.
                    slack.append(t['tracker_accept_wall_s']+t['brake_ros_s']-t['tracker_accept_ros_s']-t['next_tracker_accept_wall_s'])
            ledgers[group].append(ledger)
            for x in evidence['route_return_reasons']:
                routes[group][(x['generator'], x['method'], x['reason'])] += x['count']
            d = m['S2_measured']['d_min_m'] * 1000
            row = dict(tag=tag, group=group, stage=stage,
                rtf=m['clock']['rtf'], strict_arrival=m['M0_native_strict_inside_60sim'],
                final_cm=m['M11_position_m']*100, r1_commands=m['R1_actual_published'],
                near_static_s=ledger['near_static_s'], ledger=ledger['exclusive_s'],
                ledger_top3=sorted(ledger['exclusive_s'].items(), key=lambda x:-x[1])[:3],
                unattributed_s=ledger['unattributed_s'], ledger_formal_pass=ledger['complete_semantics'],
                d_min_mm=d, penetration_bound_mm=max(0.,25-d/math.sqrt(3)),
                strict_summary=strict, contacts=m['S3_native']['moving_contact_frames'],
                physics_ticks=m['S3_native']['actual_ticks'],
                execution_negatives=m['S3_native']['execution_audit_report']['unsafe'],
                stops=len(m['S5_native_stop_replay'].get('events',[])),
                false_stops=m['S5_native_stop_replay']['operational_false_stops'],
                stop_counts=m['S5_native_stop_replay']['counts'], qp_status_counts=dict(qp),
                free_cells={k:v['free_cells'] if v else None for k,v in evidence['free_samples'].items()},
                prior_cells=evidence['native_initial_free_cells'], exact_prior=evidence['exact_registered_prior_matches'],
                m1=m['M0_M11_original_definitions']['M1_on_time_fraction'],
                m2_components=m['simulation_time_metrics']['durations_ros_s'],
                l1_confirmed_wall_s=m['L1_L2']['L1_confirmed_s'], l2=m['L2_simulation'],
                z3=m['Z3'], z5={k:v for k,v in m['Z5'].items() if k not in ('rows','events')},
                s7=m['S7']['global_coverage'], pipeline=evidence['pipeline_wall_ms'],
                r1_prime=dict(map_per_frame_wall_p99='incomplete: adapter passive timestamps absent from task runtime',
                    planning_and_start_budget='not fully established', every_wall_handoff_positive=bool(slack and min(slack)>0),
                    wall_budget_handoff=dict(n=len(slack),nonpositive=sum(v<=0 for v in slack),minimum_s=min(slack) if slack else None,
                        definition='current acceptance wall + ROS time to brake - next acceptance wall; RTF=1 budget')),
                timing_release=False)
            windows.append(row)
    means = {}
    for group, rows in ledgers.items():
        sums=Counter(); subs=defaultdict(Counter)
        for item in rows:
            sums.update(item['exclusive_s'])
            for x in item['subconditions']:
                detail=x['detail']
                if detail.startswith('active_calculation/'): detail='active_calculation'
                elif detail.startswith('gcdf_review/'): detail='gcdf_review'
                elif detail.startswith('vbc_review/'): detail='vbc_review'
                subs[x['cause']][detail]+=x['seconds']
        means[group]=dict(n=len(rows), mean_seconds={k:v/len(rows) for k,v in sums.items()},
            top_subconditions={k:[dict(detail=d,mean_seconds=v/len(rows)) for d,v in c.most_common(3)] for k,c in subs.items()},
            route_results=[dict(generator=a,method=b,reason=c,count=n) for (a,b,c),n in routes[group].most_common()])
    qp=load(out/'e3_replay.json')
    timings={mode:{'p50_ms':float(np.percentile([x['native_qp'][mode]['setup_solve_wall_ms'] for x in qp],50)),
                   'p99_ms':float(np.percentile([x['native_qp'][mode]['setup_solve_wall_ms'] for x in qp],99))} for mode in ('off','on')}
    result=dict(windows=windows, ledger_group_means=means, qp_setup_solve=timings,
        p1=load(out/'p1/dependency_summary.json'), p2=load(out/'p2/initial_gate.json'),
        p2_variants=load(out/'p2/variants.json'), static=load(out/'d/static_comparison.json'),
        release=dict(near_plane=False, routes_and_recovery=False, kinematic_bounds=False,
            reason='G gate, formal ledger semantics, liveness, execution-negative and timing requirements remain unmet'),
        scope='Nine complete 60-s simulation empty-scene windows; no obstacle mainline windows after failed G gate.')
    save(out/'results.json', result)
    print('windows',len(windows),'strict arrivals',sum(x['strict_arrival'] for x in windows),flush=True)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path)
    collect(p.parse_args().workspace)
