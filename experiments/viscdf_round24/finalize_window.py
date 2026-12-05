"""Completed round24 window evidence; never launches/repeats any task."""
import json,sys
from round24_common import *
from exclusive_compute import allocation

def run(tag):
    folder=OUT/'windows'/tag
    with allocation('offline window review'):
        from window_score import score
        from online_viscdf_audit import run as optical
        from rehearsal_qualification import map_receipts,cycles,coverage
        from window_storage import maintain
        from qualify_records import qualify
        score(tag);optical(tag);joined=map_receipts(tag)
        result=json.loads((folder/'result.json').read_text());d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text())
        prepared=json.loads((folder/'prepared.json').read_text());registry=json.loads(Path(prepared['environment']['CARE_ROUND24_REGISTRATION_FILE']).read_text());row=registry['rows'][prepared['index']];mode=row['report_stack']
        controls=json.loads((folder/'effective_controls.json').read_text())
        selected3=[r['selected_then_seen_3s'] for r in d4['rows']]
        def count(key):return sum(v is True for r in selected3 for v in (r[key] or []))
        def censored(key):return sum(v is None for r in selected3 for v in (r[key] or []))
        result.update(observation_count=d4['selections'],observation_arrivals=d4['arrivals'],
            observation_hits=sum(r.get('pose_hit') is True for r in d4['rows']),selected_then_seen_any=count('any_sensor'),selected_then_seen_sensor=count('selected_sensor'),
            selected_then_seen_any_censored=censored('any_sensor'),selected_then_seen_sensor_censored=censored('selected_sensor'),
            map_receipts_pass=joined['passed'],D4_all_arrivals_complete=d4['all_arrivals_have_O2_O3_O4'])
        if mode in ('F0L','AV-N','AV-A'):
            if any(controls.get(k)!='false' for k in ('CARE_BRAKE_AWARE_SIGNOFF','CARE_BRAKE_AWARE_MONITOR')):raise RuntimeError('Unexpected safety mode')
            result.update(S1_rejections=0,monitor_brakes=0,monitor_mean_recovery_s=0.,monitor_recovery_scope='Monitor explicitly disabled; no events',signoff_timing_scope='Native F0 evaluator, not TB2-S')
        else:
            from p3_window_evidence import apply
            apply(folder,result,controls)
        save(folder/'result.json',result)
        from cf_current_window import run as counterfactual
        counterfactual(tag)
        result=json.loads((folder/'result.json').read_text())
        maintain(tag)
        record=qualify(tag)
        if not result['valid'] or not result['safety_pass'] or (OUT/'online_stop.json').exists():raise RuntimeError('Safety/validity blocks task starts')
        if not record['qualified']:raise RuntimeError('LOG qualification failed: '+str(record['errors']))
        if row.get('rehearsal'):
            classification=json.loads((folder/'launch_classification.json').read_text());cost=cycles(tag);disk=coverage(tag)
            qualified=classification['arm_count']==1 and result['valid'] and result['safety_pass'] and record['qualified'] and disk['passed']
            save(OUT/'qualification'/('RH_'+mode+'.json'),dict(qualified=qualified,tag=tag,kind=row['rehearsal'],LOG_sha256=sha(folder/'record_qualification.json'),cycles_sha256=sha(OUT/'RH'/f'{tag}_cycles.json'),disk_coverage=disk['passed'],formal_arrival_rate_eligible=False))
            if not qualified:raise RuntimeError('Rehearsal did not meet all evidence requirements')
        print(tag,'finalized',mode,'reached',result['reached'],'time',result['arrival_sim_s'],'safe',result['safety_pass'],'LOG',record['qualified'],flush=True)
    return result

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    run(sys.argv[1])
