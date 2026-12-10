"""One-command v4 rebuild from retained evidence; unavailable results stay absent.

Original36 are recomputed by their original implementations into an isolated
writer tree. New tables aggregate retained observations, not new experiments.
Only category counts from sealed test geometry can enter these outputs.
"""
import argparse,collections
from common31 import *
HERE=Path(__file__).resolve().parent

def run(rebuild=True,final=False):
    if final:
        joined_path=OUT/'P9/jobs_joined.json'
        if not joined_path.exists():raise RuntimeError('Final mode blocked: registered Round31 research/postprocessing jobs are not joined')
        joined=json.loads(joined_path.read_text())
        assert joined['all_upstream_research_and_postprocessing_joined']
        assert json.loads((OUT/'DEVB/postprocessing.json').read_text())['status']=='complete'
    if rebuild:
        from rebuild36_31 import run as old
        old()
    folder=OUT/'PKG/v4';folder.mkdir(parents=True,exist_ok=True);inputs={};outputs=[]
    def source(path):
        p=Path(path);inputs[str(p)]=dict(file=str(p),sha256=sha(p));return p
    def read(path):return json.loads(source(path).read_text())
    def table(name,value):
        p=folder/(name+'.json');save(p,value);outputs.append(dict(name=name,file=str(p),sha256=sha(p)))
    legacy=read(OUT/'PKG/recomputed_legacy36/manifest.json');assert legacy['qualified']and len(legacy['rows'])==36
    original=read(R30/'PKG/v3/manifest.json')
    for item in original['inputs']+original['outputs']:
        p=Path(item['file']);p=p if p.is_absolute()else WORKTREE/p;assert sha(source(p))==item['sha256']
    for item in legacy['rows']:
        p=source(item['file']);assert sha(p)==item['original_sha256'];table('legacy36/'+item['name'],json.loads(p.read_text()))
    table('guard_layer_comparison',read(OUT/'P1/guard_comparison.json'))
    development=read(OUT/'P1/search/actual_guard_development.json');rows=[]
    for r in development['rows']:
        accepted=[v for v in r['records']if v['qualified']]
        rows.append(dict(index=r['index'],category=r['category'],status=r['status'],accepted_witnesses=len(accepted),records=[dict(file=v['file'],sha256=v['sha256'],qualified=v['qualified'],result=v['result'])for v in r['records']]))
    table('full_guard_development',dict(rows=rows,online_path_input_forbidden=True,neural_knots_only_not_continuous_certificate=True))
    test=read(OUT/'P1/search/actual_guard_test_counts.json');source(OUT/'P1/search/actual_guard_test_sealed.zip');table('test_geometry_category_counts',test)
    table('V25',dict(status='用户取消，本轮未接入',model='V1',steering=read(OUT/'DR/user_steering.json'),offline_accuracy_table=None,bridge_windows=[],no_V25_results_invented=True))
    summaries=[];counts=collections.Counter()
    for p in sorted((OUT/'P3/rejection_truth').glob('*.json')):
        if p.name in('completed.json','rules.json'):continue
        value=read(p)
        if 'summary'not in value:continue
        summaries.append(value['summary']);counts.update(value['summary']['counts'])
        for r in value['rows']:
            assert r['classification']in('start_rejected','true_collision','voxel_inflation','learned_false_rejection','other')
    table('exact_rejection_attribution',dict(rows=summaries,counts=dict(counts),total=sum(counts.values()),priority_rules=read(OUT/'P3/rejection_truth/rules.json'),candidate_collisions_are_not_actual_contacts=True))
    table('causal_liveness',read(OUT/'P3/D3_D4_summary.json'));table('old19_motion_chronology',read(OUT/'P3/D3_motion_origin.json'))
    diagnostics=[]
    for p in sorted((OUT/'P3/closed_reviews').glob('*.json')):
        proof=read(p);tag=p.stem;r=read(OUT/'windows'/tag/'result.json');record=read(OUT/'windows'/tag/'record_qualification.json')
        assert proof['qualified']and record['qualified'];diagnostics.append(dict(tag=tag,result=r,qualification=record))
        packed=read(OUT/'compression29'/(tag+'.json'));source(packed['core']);source(Path(packed['core']).with_suffix('.replay.json'))
    table('diagnostic_windows',dict(rows=diagnostics,excluded_from_all_arrival_rates=True,equivalence=read(OUT/'P3/equivalence.json'),strict_equivalence_scope_review=read(OUT/'DR/P3_equivalence_scope_review.json')))
    table('F1_interventions',dict(registration=read(OUT/'DR/F1_interventions_preregistered.json'),clarification=read(OUT/'DR/F1_preregistered_geometry_clarification.json'),scientific_identity=read(OUT/'F1/scientific_identity.json'),native_metric_replay=read(OUT/'F1/checks/native_metric.json')))
    active=read(OUT/'F1/active_build.json');native=read(active['manifest'])
    for rel,h in native['changed_sources'].items():assert sha(source(Path(native['source_tree'])/rel))==h
    for r in native['binaries'].values():assert sha(source(r['file']))==r['sha256']
    read(OUT/'F1/compiled.json')
    for p in sorted((OUT/'F1/checks').glob('*.json')):source(p)
    releases=[]
    for p in sorted((OUT/'F1/release_runs').glob('*/completed.json')):
        releases.append(dict(release_id=p.parent.name,completion=read(p)))
    stop=OUT/'F1/deployment_line_stop.json'
    table('F1_deployment',dict(completed_selfcheck_blocks=releases,current_stop=read(stop)if stop.exists()else None,
        approval=read(OUT/'DR/F1_user_reopen.json'),
        latest_auxiliary_repair=read(OUT/'DR/F1_missing_trace_receipt_repair.json')if(OUT/'DR/F1_missing_trace_receipt_repair.json').exists()else None,
        selfchecks_are_not_arrival_or_NOLEAK_evidence=True))
    from report_facts31 import run as facts_run
    facts=facts_run(source)
    table('F1_validation',dict(groups=facts['groups'],acceptances=facts['acceptances'],rehearsals_excluded=facts['rehearsals_excluded'],total_formal=facts['total_formal'],no_versions_or_rehearsals_pooled=True))
    table('F1_recording_limits',dict(function_time_scope='Function entry to return/error only; excludes pre-entry queueing and output-log write',full_native_trigger_to_result_latency_available=False,query_to_exact_consumed_map_binding_complete=False,known_snapshot_branch_binding_retained=True,original_branch_trajectory_identity_is_not_a_map_identity=True,b_successful_constraint_call_count_available=False,diagnostic_live_callback_sequence_equivalence_proven=False))
    # Recompute every sufficient-input field through the original core reader,
    # redirecting only derived receipts; original protected receipts stay put.
    from paper_bundle import replay as replay_core
    import paper_bundle
    old_save=paper_bundle.save;replays=[]
    try:
        for group in facts['groups'].values():
            for row in group['rows']:
                tag=row['tag'];target=folder/'replayed31'/(tag+'.json')
                def redirected(path,value,target=target):save(target,value)
                paper_bundle.save=redirected
                value=replay_core(31,tag);source(value['package'])
                original_receipt=Path(value['package']).with_suffix('.replay.json');original=read(original_receipt)
                assert value['actual_recomputed_fields']==original['actual_recomputed_fields']and value['target_denominators']==original['target_denominators']
                replays.append(dict(tag=tag,passed=True,numerical_fields=len(value['actual_recomputed_fields']),original_receipt_unchanged=True,original_receipt_sha256=sha(original_receipt),new_receipt_file=str(target),new_receipt_sha256=sha(target)))
    finally:paper_bundle.save=old_save
    table('formal_retained_replay',dict(rows=replays,total=len(replays),all_numerical_fields_equal=True,original_receipts_not_overwritten=True))
    from devb_summary31 import run as devb_run
    devb=devb_run(source);table('devB',devb)
    table('P0_maintenance_cap',read(OUT/'DR/P0_maintenance_recovery_cap.json'))
    table('closed_window_storage',dict(mean_core_bytes=facts['packet_mean_core_bytes'],mean_actual_audit_bytes=facts['packet_mean_actual_audit_bytes'],all_registered_packet_caps_pass=facts['all_packet_caps_pass'],additional_private_mirror_bytes_not_in_packet_sizes=True))
    table('retained_runtime_storage_snapshot',read(OUT/'P9/storage_snapshot.json'))
    if(OUT/'P9/resource_snapshot.json').exists():
        resources=read(OUT/'P9/resource_snapshot.json');source(resources['sample_archive']);table('round31_disk_snapshot',resources)
    table('model_bridge',dict(status='按用户决定取消',formal_windows=0,selected_model='V1'))
    from draft31 import run as draft
    draft();table('test_amendment_draft',read(OUT/'P9/test_amendment_draft.json'))
    missing=[]
    if stop.exists():missing.append('F1 deployment line stopped; this does not discard completed qualified windows')
    if(OUT/'P0/line_stop.json').exists():missing.append('P0 maintenance exhausted3 recovery attempts; no further starts. Offline legacy-schema fix is not a deployment qualification')
    missing.append('Both F1 and F1prime fail dev-A/old9 gates; no further planner iteration this round')
    for key,expected in [('controls','P7/controls_qualification.json'),('EtP1','P7/EtP1_credibility.json')]:
        p=OUT/expected
        if not p.exists():missing.append(key+' not qualified or not executed')
    if devb['status']=='generator_or_registered_postprocessor_pending':missing.append('dev-B final joined/qualified corpus pending')
    missing.extend(['dev-B online evaluation not executed because of P0 maintenance stage cap','Full native trigger-to-result wall latency, complete query/consumed-map binding, and successful occupied-QP application counts unavailable','Live diagnostic callback-sequence equivalence not established; logging-only source audit and identical-input guard replay retained'])
    missing.extend(['V25 and19-window bridge cancelled by user; all retained model evidence isV1','No test windows this round; amendment remains a draft requiring user approval'])
    table('completion',dict(status='Upstream input producers joined; paper reconstruction finished for this invocation. Root final response must wait for collector exit.'if final else'Evidence snapshot; no unfinished experiment declared complete',final_report_mode=final,missing=missing,all_original36_SHA_unchanged=True,no_test_windows=True))
    if final:table('research_jobs_joined',read(OUT/'P9/jobs_joined.json'))
    for p in sorted(HERE.glob('*.py')):source(p)
    for p in(HERE/'F1_source').rglob('*'):
        if p.is_file()and'__pycache__'not in p.parts:source(p)
    result=dict(version='v4',one_command='python3 experiments/viscdf_round31/package31.py --final',tables_recomputed=True,original36_table_SHA_matches=36,formal31_core_replays_equal=len(replays),inputs=list(inputs.values()),outputs=outputs,missing=missing,source_sha256=sha(__file__),wall_ns=time.time_ns(),new_path_searches_or_live_windows_started_by_package=False,test_geometry_details_not_released=True,legacy_numeric_recompute_in_this_invocation=rebuild,final_report_mode=final)
    save(folder/'manifest.json',result);print('PAPER_V4',len(outputs),'tables',len(inputs),'inputs',sha(folder/'manifest.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reuse-verified-legacy',action='store_true',help='Intermediate evidence snapshot only; final qualification requires default full recomputation');p.add_argument('--final',action='store_true');a=p.parse_args();assert not(a.final and a.reuse_verified_legacy);run(not a.reuse_verified_legacy,a.final)
