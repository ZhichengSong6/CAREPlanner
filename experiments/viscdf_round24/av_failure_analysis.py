"""Read-only first-valid AV failure evidence, clipped to the actual window.

The primary cause is observed planning liveness/computation, not an assertion
that a geometric route or observation pose is impossible. No result is rerun.
"""
import csv,json,re
from collections import Counter
from round24_common import *

def run():
    rows=[]
    coverage=json.loads((OUT/'checks/observation_process_window_coverage.json').read_text())
    if coverage.get('all_passed')is not True:raise RuntimeError('Observation process coverage unresolved')
    for file in sorted((OUT/'windows').glob('c634av*/result.json')):
        r=json.loads(file.read_text());lo=r['clock']['arm_clock_ns'];hi=r['clock']['cutoff_ros_ns']
        if not r['valid']or not r['safety_pass']or r['reached']:raise RuntimeError('This fixed evidence analysis expects the actual18 safe failures')
        raw=Path(r['raw_run_directory']);rt=raw.parents[3]
        log=rt/'logs/c5_5_vbc_gcdf_regime'/raw.parent.name/'run/waypoint_generator.log'
        solve=[]
        for line in log.open(errors='replace'):
            stamp=re.search(r'\[\w+\] \[[^,]+, ([0-9.]+)\]',line)
            if not stamp or not lo<=round(float(stamp[1])*1e9)<=hi:continue
            value=re.search(r'qvis_ms=([0-9.]+)',line)
            if value:solve.append(dict(completion_sim_s=float(stamp[1]),wall_ms=float(value[1])))
        candidates=[]
        with (raw/'candidate_vbc_summary.csv').open()as stream:
            for record in csv.DictReader(stream):
                if not lo<=int(record['%time'])<=hi:continue
                text=','.join([record.get('field.data','')]+record.get(None,[]))
                reason=re.search(r'(?:^| )reason=([^ ]+)',text)
                candidates.append(dict(receipt_ns=int(record['%time']),violation='has_violation=1'in text,reason=None if reason is None else reason[1]))
        no_view=r['stack']=='AV-N'
        if no_view and(r['observation_count']!=0 or solve):raise RuntimeError('AV-N emitted an observation solve/target')
        if not no_view and not solve:raise RuntimeError('Missing actual analytic solve evidence')
        rows.append(dict(tag=r['tag'],case=r['case'],scene=r['scene'],stack=r['stack'],primary_cause=5,
            primary_label='planning_stagnation_or_liveness',
            detail='Active observation is deliberately disabled; after initial progress the planner remains nearly stationary without creating an observation target.'if no_view else'Analytic replacement takes substantial wall time in the unchanged observation search; no selected observation posture strictly arrives before cutoff. This supports a computation/liveness diagnosis, not geometric infeasibility.',
            wait_s=r['near_static_before_success_s'],longest_stall_s=r['longest_stagnation_before_success_s'],final_distance_cm=r['final_distance_cm'],
            observation_targets=r['observation_count'],strict_observation_arrivals=r['observation_arrivals'],
            observation_solves=solve,native_candidate_receipts=len(candidates),native_candidate_violation_receipts=sum(x['violation']for x in candidates),native_candidate_reasons=dict(Counter(x['reason']for x in candidates)),
            TB2_S1_disabled=True,TB2_monitor_brakes=r['monitor_brakes'],execution_negative_receipts=r['execution_negative_receipts'],
            result_sha256=sha(file),waypoint_log_sha256=sha(log),candidate_csv_sha256=sha(raw/'candidate_vbc_summary.csv'),
            evidence_scope='Actual records whose receipt/completion clocks lie inside the window. A long wall-time solve can span a shorter simulation-time interval; the clocks are not interchangeable.'))
    if len(rows)!=18:raise RuntimeError('Missing fixed AV cohort result')
    save(OUT/'diagnostics/AV_failure_causes.json',dict(rows=rows,other_count=0,facility_failures=0,first_valid_results_unchanged=True,
         process_coverage_sha256=sha(OUT/'checks/observation_process_window_coverage.json'),
         scientific_limit='No observation-arrival evidence supports calling these visibility false positives. AV-A values are analytic margins, not V1 predictions. No claim that all analytic implementations have this cost or that nine learned heads are necessary.'))
    print('AV first-valid failure evidence',len(rows),'planning liveness; other0',flush=True)

if __name__=='__main__':run()
