"""Strict per-window LOG qualification. Missing values never become zero hits."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
from runtime_common import *
from direct_identity import bind,fields

def read(path):return [json.loads(s) for s in Path(path).open() if s.strip()]
def numeric_array(value,shape):
    a=np.asarray(value)
    return bool(a.shape==shape and np.issubdtype(a.dtype,np.number) and np.isfinite(a).all())

def brake_column(result,folder):
    values=result.get('brake_categories',{})
    if set(values)!={str(i)for i in range(1,8)}:return False,None
    if all(type(v)is int for v in values.values()):return True,None
    decision=OUT/'authorization_updates/20261206_user_decisions.json';raw=Path(folder)/'TB2_brake_raw_causes.json'
    if result.get('stack')not in('F+M','F+')or not all(v is None for v in values.values())or not decision.exists()or not raw.exists():return False,None
    authorization=json.loads(decision.read_text()).get('brake_categories',{})
    if authorization.get('action')!='record_missing_definitions_preserve_raw_triggers_without_inventing_categories':return False,None
    if result.get('TB2_brake_raw_causes_sha256')!=sha(raw):return False,None
    evidence=json.loads(raw.read_text());events=evidence.get('episodes',[])
    required={'pid','seq','begin','end','sim','owner','stage','kind'}
    if evidence.get('episode_count')!=result.get('monitor_brakes')or len(events)!=result.get('monitor_brakes')or not events:return False,None
    seen=set()
    for event in events:
        records=event.get('predicate_records',[])
        if not records or event.get('callbacks')!=len(records)or any(set(r)!=required or any(type(v)is not int for v in r.values())for r in records):return False,None
        for record in records:
            key=(record['pid'],record['seq'])
            if key in seen or min(key)<=0 or record['stage']!=9 or record['kind']!=4:return False,None
            seen.add(key)
    return 'user_accepted_unavailable',dict(column='brake_categories',reason='Definitions1–7 lost; user requested recording the issue and preserving raw triggers.',authorization_sha256=sha(decision),raw_predicate_evidence_sha256=sha(raw))

def qualify(tag):
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text());prepared=json.loads((folder/'prepared.json').read_text())
    registry=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text());mode=registry['rows'][prepared['index']]['report_stack']
    clock=result['clock'];lo=int(clock['arm_clock_ns']);hi=lo+60_000_000_000
    errors=[];columns={};expected={
        'reached':bool,'final_distance_cm':float,'near_static_before_success_s':float,'waiting_count':int,
        'longest_stagnation_before_success_s':float,'d_min_m':float,'penetration_upper_mm':float,
        'moving_contact_frames':int,'original_continuations':int,'observation_count':int,'observation_arrivals':int,
        'observation_hits':int,'prior_dependency_cells':int,'S6_passed':bool,
        'S1_rejections':int,'monitor_brakes':int,'monitor_mean_recovery_s':float,
        'selected_then_seen_any':int,'selected_then_seen_sensor':int,
        'selected_then_seen_any_censored':int,'selected_then_seen_sensor_censored':int,
        'RTF_median':float,'RTF_min':float,'RTF_complete_bins':int,'background_compute_present':bool}
    for name,typ in expected.items():
        value=result.get(name);good=type(value) is typ and (typ is not float or math.isfinite(value))
        if name=='monitor_mean_recovery_s'and value is None:
            good=result.get('monitor_brakes',0)>0 and result.get('monitor_recovered_episodes')==0 and result.get('monitor_unrecovered_episodes')==result['monitor_brakes']
        columns[name]=good
        if not good:errors.append('missing/type-invalid result column '+name)
    if result.get('reached'):
        columns['arrival_sim_s']=type(result.get('arrival_sim_s')) in (int,float) and math.isfinite(result['arrival_sim_s'])
        if not columns['arrival_sim_s']:errors.append('missing reached arrival time')
    else:columns['arrival_sim_s']='explicit not_reached'
    brake_waiver=None
    columns['new_safety_layer_events']=result.get('new_safety_layer_events')==[] and result.get('monitor_brakes')==0
    if not columns['new_safety_layer_events']:errors.append('Unexpected new safety-layer event without qualified TB3')
    if result.get('background_compute_present')is not False:errors.append('Background calculation overlapped the window')
    columns['brake_scope']=result.get('brake_scope')=='excluded_from_first_paper'
    if not columns['brake_scope']:errors.append('Round26 must exclude the brake research layer')
    columns['filter_calls']=type(result.get('filter_calls'))is int
    if not columns['filter_calls']:errors.append('Missing original filter-call count')
    query_rows={};query_count=0;planner_pairs=0;query_sources={};query_files=[]
    for path in sorted((folder/'viscdf_audit').glob('queries_*.jsonl')):
        query_files.append(str(path));previous=0
        for row in read(path):
            if type(row.get('sequence'))is not int or row['sequence']!=previous+1:errors.append('query sequence gap '+path.name)
            previous=row['sequence'];pid=row.get('pid');key=(pid,row['sequence'])
            if key in query_rows:errors.append('duplicate actual query identity')
            x=np.asarray(row.get('inputs_p_then_q'));heads=row.get('head_ids',[])
            good=x.ndim==2 and x.shape[1]==10 and len(x)>0 and np.isfinite(x).all() and len(heads)>0 and len(set(heads))==len(heads) and all(type(h)is int and 0<=h<=8 for h in heads)
            try:y=np.asarray(row['outputs']).reshape(len(x),len(heads));good=bool(good and np.isfinite(y).all())
            except (ValueError,KeyError):good=False
            if not good:errors.append('incomplete query payload '+str(key))
            query_rows[key]=row
            if row.get('ros_ns')is not None and lo<=row['ros_ns']<=hi:
                query_count+=1;query_sources[row.get('source','missing')]=query_sources.get(row.get('source','missing'),0)+1
                if row.get('role')!='selected_pose_measurement':planner_pairs+=len(x)
    if not query_files:errors.append('model query logger was never enrolled')
    filters={};filter_count=0
    for path in sorted((folder/'viscdf_audit').glob('filters_*.jsonl')):
        previous=0
        for r in read(path):
            key=(r.get('pid'),r.get('sequence'))
            if r.get('sequence')!=previous+1 or key in filters:errors.append('non-unique native filter '+str(key))
            previous=r['sequence'];filters[key]=r;filter_count+=1
            if not all(type(r.get(k))is bool for k in ('fov_pass','los_pass','final_pass')):errors.append('native FOV/LOS/final filter fields missing')
    from native_filter_lineage import SelectedLineage
    lineage=SelectedLineage(filters)
    from native_filter_any_lineage29 import AnyTargetLineage
    any_lineage=AnyTargetLineage(filters)if mode in('AV-R','AV-RG','AV-O3S','Cand-AV-R','Cand-AV-O3S')else None
    selected=[];selection_ids=set();measurement_ids=set();recovered_covers=[];actual_subset_scopes=[];recovered_lineages=[];joint_head_scopes=[];actual_filter_histories=[]
    for path in sorted((folder/'viscdf_audit').glob('selected_*.jsonl')):
        for r in read(path):
            lineage_proof=lineage.observe(r)
            any_proof=any_lineage.observe(r)if any_lineage is not None else None
            if r.get('ros_ns')is None or not lo<=r['ros_ns']<=hi:continue
            selected.append(r);sid=r.get('selection_event');measurement=(r.get('pid'),r.get('measurement_query_sequence'))
            if type(sid)is not str or sid in selection_ids:errors.append('unbound or duplicate selected event')
            selection_ids.add(sid)
            if measurement in measurement_ids:errors.append('multiple selections claim one measurement query')
            measurement_ids.add(measurement);query=query_rows.get(measurement)
            q=np.asarray(r.get('q'));p=np.asarray(r.get('points'));n=len(p) if p.ndim==2 else 0
            if not numeric_array(r.get('q'),(7,)) or not numeric_array(r.get('points'),(n,3)) or not n or not numeric_array(r.get('heads'),(n,9)):errors.append('invalid D4 q/point/nine-head fields')
            if query is None or query.get('role')!='selected_pose_measurement' or not np.array_equal(np.asarray(query.get('outputs')),np.asarray(r.get('heads'))):errors.append('D4 measurement is not uniquely bound to its actual query')
            receipt=r.get('analytical_filters');binding=r.get('filter_binding',{})
            if not isinstance(receipt,dict) or not binding.get('valid'):
                from native_filter_cover import recover_uncarried
                original_queries=recover_uncarried(r,filters)
                if original_queries is not None:
                    actual_filter_histories.append(original_queries);continue
                from native_filter_cover import recover
                recovered=recover(r,filters)
                if recovered is None and lineage_proof is not None:
                    recovered_lineages.append(dict(selection_event=sid,original_binding=binding,recovered=lineage_proof))
                    recovered=lineage_proof
                if recovered is None and any_proof is not None:
                    recovered_lineages.append(dict(selection_event=sid,original_binding=binding,recovered=any_proof))
                    recovered=any_proof
                if recovered is None:
                    from native_filter_subset import describe
                    actual_scope=describe(r,filters)
                    if actual_scope is None:
                        from native_union_scope31 import describe as describe_union
                        actual_union=describe_union(r,query_rows)
                        if actual_union is not None:
                            joint_head_scopes.append(actual_union);continue
                        from native_filter_subset import actual_history
                        history=actual_history(r,filters)
                        if history is not None:
                            actual_filter_histories.append(history);continue
                        errors.append('D4 lacks exact native filter receipt '+str(sid));continue
                    actual_subset_scopes.append(dict(selection_event=sid,original_binding=binding,actual_query_scope=actual_scope))
                elif recovered.get('kind')not in('actual_persistent_selected_state_lineage','actual_persistent_ANY_target_scope_lineage'):
                    recovered_covers.append(dict(selection_event=sid,original_binding=binding,recovered=recovered))
            key=(receipt.get('pid'),receipt.get('sequence'))
            if filters.get(key)!=receipt:errors.append('D4 carried filter differs from native producer receipt')
            if not np.array_equal(receipt.get('q'),r.get('q'))or receipt.get('sensor_id')!=r.get('selected_sensor')or receipt.get('monotonic_ns',2**64)>r.get('monotonic_ns',0):
                errors.append('D4 native candidate pose/head/causality mismatch '+str(sid))
    emissions=[];enrolled=False
    for path in (folder/'viscdf_audit').glob('target_emissions_*.jsonl'):
        for r in read(path):
            if r.get('kind')=='enrolled':enrolled=True;continue
            if r.get('ros_ns')is not None and lo<=r['ros_ns']<=hi:
                emissions.append(r)
                if r.get('selection_event') not in selection_ids:errors.append('target emission lacks direct selected event')
    if not enrolled:errors.append('observation emission logger not enrolled')
    if any(not any(e.get('selection_event')==r.get('selection_event') for e in emissions) for r in selected):errors.append('selection has no completed native target publication')
    controls=json.loads((folder/'effective_controls.json').read_text())
    roles=None
    if controls.get('CARE_AV_SCOPE_VERSION')=='2':
        from query_role_counts import counts as query_counts
        roles=query_counts(folder,lo,hi)
        if roles['unclassified_VisCDF_queries']:errors.append('Unclassified V1 consumer')
        for key,value in roles.items():
            columns[key]=type(result.get(key))is int and result[key]==value
            if not columns[key]:errors.append('V1 role counter mismatch '+key)
        if mode in('AV-R','AV-RG','AV-O3S','EtP','Cand-AV-R','Cand-AV-O3S')and roles['selection_VisCDF_queries']!=0:errors.append('Non-neural selection queried V1')
        if mode in('AV-G','AV-RG','EtP','Cand-AV-G')and roles['guidance_VisCDF_queries']!=0:errors.append('Geometry guidance queried V1')
        if controls.get('CARE_AV_RANDOM_VIEW')!=str(mode in('AV-R','AV-RG','AV-O3S','EtP','Cand-AV-R','Cand-AV-O3S')).lower():errors.append('Native compatibility flag differs from registered mode')
        if controls.get('CARE_AV_GEOMETRIC_GUIDANCE')!=str(mode in('AV-G','AV-RG','EtP','Cand-AV-G')).lower():errors.append('Geometry guidance flag differs from registered mode')
        if registry['rows'][prepared['index']].get('rehearsal'):
            if mode in('AV-R','AV-O3S','Cand-AV-R','Cand-AV-O3S')and roles['guidance_VisCDF_queries']==0:errors.append(mode+' rehearsal did not exercise original V1 guidance')
            if mode in('AV-G','Cand-AV-G')and roles['selection_VisCDF_queries']==0:errors.append(mode+' rehearsal did not exercise original V1 selection')
            if mode in('AV-G','AV-RG','Cand-AV-G'):
                forced=[r for p in(folder/'viscdf_audit').glob('guidance_scope_*.jsonl')for r in read(p)if r.get('kind')=='legacy_frontier'and r.get('ros_ns')is not None and lo<=r['ros_ns']<=hi]
                if not forced:errors.append('Geometry rehearsal did not exercise original legacy frontier path')
    if mode=='AV-N':
        if emissions:errors.append('AV-N emitted an observation target')
        if controls.get('CARE_AV_NO_VIEW_SEARCH')!='true':errors.append('AV-N switch was not active')
    if mode=='EtP':
        if controls.get('CARE_ETP_BASELINE')!='true':errors.append('EtP switch not active')
        from etp_records import qualify as etp_qualify
        etp=etp_qualify(folder,lo,hi)
        if not etp['qualified']:errors+=etp['errors']
    if mode=='AV-A':
        backend=read(folder/'viscdf_audit/backend.jsonl')
        if not backend or any(r.get('neural_loads',0) or r.get('neural_forwards',0) for r in backend):errors.append('AV-A used a neural scoring backend')
        if controls.get('CARE_AV_ANALYTIC_SCORE')!='true':errors.append('AV-A switch was not active')
        if any(r.get('kind')=='AVA_score' and r.get('source')!='analytic_fov_los' for r in backend):errors.append('AV-A score source not analytical')
        if registry['rows'][prepared['index']].get('rehearsal') and not any(r.get('kind')=='AVA_score' for r in backend):errors.append('AV-A rehearsal produced no actual analytical scoring evidence')
    if mode in('AV-R','AV-RG','AV-O3S','Cand-AV-R','Cand-AV-O3S'):
        if controls.get('CARE_AV_SCOPE_VERSION')!='2':
            backend=read(folder/'viscdf_audit/backend.jsonl')
            if not backend or any(r.get('neural_loads',0)or r.get('neural_forwards',0)for r in backend):errors.append('Legacy AV-R loaded/queried a neural visibility model')
            if any(r.get('source')=='viscdf'for r in query_rows.values()):errors.append('Legacy AV-R has a VisCDF query')
        if controls.get('CARE_AV_RANDOM_VIEW')!='true':errors.append(mode+' switch not active')
        random=[r for p in(folder/'viscdf_audit').glob('random_search_*.jsonl')for r in read(p)]
        if not random:errors.append(mode+' has no actual random-search evidence')
        if mode in('AV-O3S','Cand-AV-O3S'):
            if controls.get('CARE_AV_O3S_ENABLED')!='true':errors.append(mode+' switch not active')
            try:k_limit=int(controls['CARE_AV_O3S_K'])
            except (KeyError,ValueError,TypeError):k_limit=0;errors.append(mode+' missing valid CARE_AV_O3S_K')
            if mode=='Cand-AV-O3S' and k_limit!=4:errors.append('Cand-AV-O3S CARE_AV_O3S_K must equal 4')
            if mode=='Cand-AV-O3S' and controls.get('OMP_NUM_THREADS')!='1':errors.append('Cand-AV-O3S requires OMP_NUM_THREADS=1')
            pose_cap=max(k_limit,8*k_limit)
            if k_limit>0 and any(r['choice']['filter_calls']>k_limit or r['choice']['candidate_poses']>pose_cap or r['VisCDF_queries']!=0 for r in random):errors.append(mode+' budget/query contract violated')
        else:
            if any(r['choice']['candidate_poses']>4 or r['choice']['filter_calls']>4 or r['VisCDF_queries']!=0 for r in random):errors.append(mode+' budget/query contract violated')
        for receipt in filters.values():
            c=receipt.get('contract')
            if c is None:continue
            identity=c.get('native_all_points_filter_identity')or{};native=filters.get((identity.get('pid'),identity.get('sequence')))
            if c.get('kind')!='AVR_any_target'or not any(c.get('point_passes',[]))or native is None or native['q']!=receipt['q']or native['points']!=receipt['points']or native['sensor_id']!=receipt['sensor_id']or native['final_pass']!=c.get('native_all_points_accepted'):
                errors.append(mode+' any-target receipt lacks its exact original native filter identity')
        if registry['rows'][prepared['index']].get('rehearsal'):
            if not any(r['choice']['candidate_poses']>0 for r in random):errors.append(mode+' rehearsal never generated an actual random pose')
            if mode in('AV-O3S','Cand-AV-O3S'):
                if not any(r['choice'].get('o3_calls',0)>0 for r in random):errors.append(mode+' rehearsal never invoked O3 scoring')
                if not any(r['choice'].get('map_msgs_received',0)>0 for r in random):errors.append(mode+' rehearsal received no read-only map messages')
    if mode in('Cand-AV-R','Cand-AV-G') and controls.get('CARE_AV_O3S_ENABLED','false')!='false':
        errors.append(mode+' must keep CARE_AV_O3S_ENABLED disabled')
    if mode in('F3b','F3ab','F3abp'):
        if controls.get('CARE_F3B_GUIDANCE_ENABLED')!='true':errors.append(mode+' guidance switch not active')
    if mode in('F3a','F3ap','Cand-AV-R','Cand-AV-O3S','Cand-AV-G'):
        if controls.get('CARE_F3B_GUIDANCE_ENABLED')!='false':errors.append(mode+' must keep F3b guidance disabled')
    if mode in('F3a','F3ab','F3ap','F3abp','Cand-AV-R','Cand-AV-O3S','Cand-AV-G'):
        if controls.get('CARE_P2_OCCUPIED_METRIC_QP')!='true':errors.append(mode+' P2 occupied metric QP switch not active')
    if mode=='F3b':
        if controls.get('CARE_P2_OCCUPIED_METRIC_QP')!='false':errors.append('F3b must keep P2 occupied metric QP disabled')
    d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text())
    from sensor_write_results import load as sensor_writes
    sensor_rows,sensor_receipts=sensor_writes(folder)
    if not d4.get('sensor_write_receipts'):errors.append('Missing accepted-FREE provenance receipts')
    if d4['selections']!=len(selected):errors.append('D4 offline rows do not cover every selected event')
    if not d4['all_arrivals_have_O2_O3_O4']:errors.append('arrived D4 lacks complete O2/O3/O4')
    joined=json.loads((folder/'map_receipt_join.json').read_text());links=[];summaries=[]
    for path in (folder/'map_use_audit').glob('evaluation_links_*.events'):links+=read(path)
    raw=Path(result['raw_run_directory'])
    for node,name in [('/trajectory_vbc_selector_node','candidate_vbc_summary.csv'),('/execution_vbc_audit/trajectory_vbc_selector_node','execution_vbc_summary.csv')]:
        with (raw/name).open() as f:
            for row in csv.DictReader(f):
                if not lo<=int(row['%time'])<=hi:continue
                value=fields(','.join([row.get('field.data','')]+row.get(None,[])))
                # Protocol/absent-input diagnostics are not completed signoffs.
                if 'trajectory_stamp_ns' not in value:continue
                summaries.append(dict(node=node,fields=value))
    direct=bind(summaries,links,joined['rows']);save(folder/'signoff_snapshot_join.json',direct)
    if not joined['passed'] or not direct['passed']:errors+=['DR: '+e for e in direct['errors']];errors+=[] if joined['passed'] else ['server/client snapshot receipt binding failed']
    if not summaries:errors.append('no completed verifier summaries recorded')
    result=dict(tag=tag,qualified=not errors,mode=mode,columns=columns,errors=errors,query_files=query_files,
        user_accepted_unavailable_columns=[]if brake_waiver is None else[brake_waiver],
        D3_actual_query_records=sum(r.get('source')=='viscdf'and r.get('ros_ns')is not None and lo<=r['ros_ns']<=hi for r in query_rows.values()),
        D3_all_recorded_model_queries=query_count,D3_planner_pairs=planner_pairs,query_sources=query_sources,VisCDF_roles=roles,
        native_filter_candidates=filter_count,nonempty_filter_fields=filter_count,
        D4_selections=len(selected),target_publications=len(emissions),direct_DR_unbound=direct['ambiguous_or_unbound'],
        recovered_native_filter_covers=recovered_covers,
        recovered_native_filter_lineages=recovered_lineages,
        native_joint_head_fallback_scopes=joint_head_scopes,
        actual_native_filter_histories=actual_filter_histories,
        actual_candidate_subset_filter_scopes=actual_subset_scopes,
        filter_scope_rule='The three Boolean fields describe original actual candidate-query inputs. Additional retained targets never rechecked at that pose are explicitly not_rechecked, never declared accepted. Raw rows and first task results remain unchanged.',
        interpretation='Zero selected rows/targets in AV-N is an explicitly observed empty dataset, not missing data. Unarrived D4 optical outcomes are typed not_arrived, never guessed true/false.')
    save(folder/'record_qualification.json',result);print('LOG',tag,result['qualified'],'D4',len(selected),'DR errors',result['direct_DR_unbound'],flush=True)
    return result

if __name__=='__main__':
    result=qualify(sys.argv[1]);raise SystemExit(0 if result['qualified'] else 2)
