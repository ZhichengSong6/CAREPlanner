"""F1 closed-window review; identical native scoring, separate scientific label and RH receipt."""
import json,sys
from runtime_common import *
from exclusive_compute import allocation

def rehearsal_motion_required(row):
    diagnostic=(row.get('report_group')=='DIAG'and row.get('user_stack')=='F0L-diag'and row.get('rehearsal')in('DIAG','DIAG_EQ'))
    return not diagnostic and row.get('rehearsal')!='R-EtP'

def finish_qualification(tag,verify_retained_inputs=False):
    """Resume derived LOG/RH review without executing or rescoring a task."""
    folder=OUT/'windows'/tag
    result=json.loads((folder/'result.json').read_text());prepared=json.loads((folder/'prepared.json').read_text())
    registry=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text());row=registry['rows'][prepared['index']];mode=row['report_stack']
    if verify_retained_inputs:
        manifest=OUT/'c'/row['native_record']
        if sha(manifest)!=prepared['native_manifest_sha256']:raise RuntimeError('Original build identity changed')
        for r in json.loads((folder/'minimum_raw_manifest.json').read_text())['files']:
            if sha(r['file'])!=r['sha256']:raise RuntimeError('Retained input changed '+r['file'])
    from qualify_records import qualify
    from rehearsal_qualification import cycles,coverage
    record=qualify(tag)
    if not result['valid']or not result['safety_pass']or(OUT/'online_stop.json').exists():raise RuntimeError('Safety/validity blocks task starts')
    if not record['qualified']:raise RuntimeError('LOG qualification failed: '+str(record['errors']))
    if row.get('rehearsal'):
        classification=json.loads((folder/'launch_classification.json').read_text());cycles(tag);disk=coverage(tag)
        motion_required=rehearsal_motion_required(row)
        motion_ok=not motion_required or classification['planner_motion_commands_after_arm']>0
        qualified=classification['arm_count']==1 and motion_ok and result['valid']and result['safety_pass']and record['qualified']and disk['passed']
        key=('DIAG_RECORD_'+tag)if row.get('report_group')=='DIAG'else'RH_'+row.get('user_stack',mode)
        receipt=dict(qualified=qualified,tag=tag,kind=row['rehearsal'],native_manifest_sha256=prepared['native_manifest_sha256'],LOG_sha256=sha(folder/'record_qualification.json'),cycles_sha256=sha(OUT/'RH'/f'{tag}_cycles.json'),disk_coverage=disk['passed'],formal_arrival_rate_eligible=False,motion_required=motion_required)
        if row['rehearsal']=='R-GEN':
            if row.get('generated_scene_index')!=4:raise RuntimeError('R-GEN must use the fixed development scene04')
            key='RH_GEN';receipt.update(generated_scene_index=4,generated_manifest_sha256=row['generated_manifest_sha256'],result_sha256=sha(folder/'result.json'))
        save(OUT/'qualification'/(key+'.json'),receipt)
        if not qualified:raise RuntimeError('Rehearsal did not meet all evidence requirements')
    print(tag,'finalized',mode,'reached',result['reached'],'time',result['arrival_sim_s'],'safe',result['safety_pass'],'LOG',record['qualified'],flush=True)
    return result

def run(tag,closed_review=False):
    folder=OUT/'windows'/tag
    if closed_review:
        if not json.loads((folder/'host_census_ended.json').read_text()).get('ended'):raise RuntimeError('Closed review requires an ended host census')
        prepared=json.loads((folder/'prepared.json').read_text());native=json.loads((Path(prepared['folder'])/'baseline/runs'/(tag+'.json')).read_text())
        if native.get('status')!='COMPLETE'or native['result']['cleanup']['remaining']:raise RuntimeError('Closed review requires a complete cleaned-up native window')
    with allocation('offline window review'):
        from window_score import score
        from online_viscdf_audit import run as optical
        from rehearsal_qualification import map_receipts,cycles,coverage
        from window_storage import maintain
        from qualify_records import qualify
        score(tag);optical(tag);joined=map_receipts(tag)
        result=json.loads((folder/'result.json').read_text());d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text())
        prepared=json.loads((folder/'prepared.json').read_text());registry=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text());row=registry['rows'][prepared['index']];mode=row['report_stack']
        controls=json.loads((folder/'effective_controls.json').read_text())
        selected3=[r['selected_then_seen_3s'] for r in d4['rows']]
        def count(key):return sum(v is True for r in selected3 for v in (r[key] or []))
        def censored(key):return sum(v is None for r in selected3 for v in (r[key] or []))
        result.update(observation_count=d4['selections'],observation_arrivals=d4['arrivals'],
            observation_hits=sum(r.get('pose_hit') is True for r in d4['rows']),selected_then_seen_any=count('any_sensor'),selected_then_seen_sensor=count('selected_sensor'),
            selected_then_seen_any_censored=censored('any_sensor'),selected_then_seen_sensor_censored=censored('selected_sensor'),
            map_receipts_pass=joined['passed'],D4_all_arrivals_complete=d4['all_arrivals_have_O2_O3_O4'])
        if mode in ('F0L','AV-R','AV-G','AV-RG','EtP'):
            if any(controls.get(k)!='false' for k in ('CARE_BRAKE_AWARE_SIGNOFF','CARE_BRAKE_AWARE_MONITOR','CARE_STOP_OUTPUT_LATCH','CARE_REALTIME_GLOBAL_STOP')):raise RuntimeError('Unexpected safety mode')
            result.update(S1_rejections=0,monitor_brakes=0,monitor_mean_recovery_s=0.,monitor_recovery_scope='Monitor explicitly disabled; no events',signoff_timing_scope='Native F0 evaluator, not TB2-S')
        else:raise RuntimeError('Only independent F0L/AV ablations are allowed after TB3 CV failure')
        result.pop('brake_categories',None);result.pop('brake_category_scope',None)
        result['new_safety_layer_events']=[]
        result['new_safety_layer_scope']='S1/S2/S3/S4 all disabled; original native safety events retained separately.'
        filters=[json.loads(l)for f in(folder/'viscdf_audit').glob('filters_*.jsonl')for l in f.open()if l.strip()]
        lo=result['clock']['arm_clock_ns'];hi=result['clock']['cutoff_ros_ns']
        result['filter_calls']=sum(r.get('contract')is None and r.get('ros_ns')is not None and lo<=r['ros_ns']<=hi for r in filters)
        result['filter_call_scope']='Original full _candidate_geometry calls inside the window; derived AV-R any-target receipts excluded. Cheap frustum prechecks are separate in random_search logs.'
        if controls.get('CARE_AV_SCOPE_VERSION')=='2':
            from query_role_counts import counts as query_counts
            result.update(query_counts(folder,lo,hi))
        result.update(brake_scope='excluded_from_first_paper',user_stack=row.get('user_stack',mode),scientific_build_sha256=prepared['native_manifest_sha256'])
        from host_metrics import rtf_from_csv
        from host_monitor import summarize
        host=summarize(folder,require_live=not closed_review)
        timing=OUT/'windows/timing'/tag
        rtf=rtf_from_csv((timing/'clock_pairs.csv').read_text(),json.loads((timing/'task_clock.json').read_text()))
        if host['background_compute_present']or host['max_census_gap_s']>4:
            raise RuntimeError('HOST evidence failed; preserve complete raw')
        result.update(RTF_median=rtf['median'],RTF_min=rtf['minimum'],RTF_complete_bins=rtf['complete_bins'],
            background_compute_present=False,HOST=host)
        if row.get('generated_scene_index')is not None:
            result.update(generated_scene_index=row['generated_scene_index'],generated_category=row['generated_category'],generated_version=row['generated_version'])
        save(folder/'result.json',result)
        from decision_export29 import run as export_decisions
        export_decisions(tag)
        maintain(tag)
        finish_qualification(tag)
    return result

if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('f1_finalize31',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    if '--resume-qualification'in sys.argv:
        with allocation('offline resumed immutable-input qualification'):finish_qualification(sys.argv[1],True)
    else:run(sys.argv[1],closed_review='--closed-review'in sys.argv)
