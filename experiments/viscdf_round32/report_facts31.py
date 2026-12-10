"""Derive formal, version-separated Round31 evidence from immutable cores only.

No deployment, planner/model query, new experiment, or test-detail read occurs.
Rehearsals stay separate; incomplete function calls remain explicitly censored.
"""
import collections,csv,io,re,zipfile
import numpy as np
from common31 import *
DEV=[4,6,16,17,19,20,25,26,36,39]

def quantiles(values):
    return dict(n=len(values),p50=float(np.quantile(values,.5))if values else None,
        p99=float(np.quantile(values,.99))if values else None,max=max(values)if values else None)

def run(register=None):
    inputs={}
    def source(path):
        p=Path(path);inputs[str(p)]=dict(file=str(p),sha256=sha(p))
        if register:register(p)
        return p
    def read(path):return json.loads(source(path).read_text())
    manifests={'F1':OUT/'c/native_F1_pyfix_scope2.json','F1prime':OUT/'c/native_F1prime_scope2.json'}
    version_by_sha={sha(source(p)):name for name,p in manifests.items()}
    for path in manifests.values():
        native=read(path)
        for relative,digest in native['changed_sources'].items():assert sha(source(Path(native['source_tree'])/relative))==digest
        for item in native['binaries'].values():assert sha(source(item['file']))==item['sha256']
    baseline=read(R30/'PKG/v3/v2/GEN_development.json');reference={r['scene']:r for r in baseline['rows']}
    rows=[];rehearsals=[];latencies=collections.defaultdict(list);censored=collections.Counter()
    for closure in sorted((OUT/'F1/closed_reviews').glob('*.json')):
        closed=read(closure);tag=closed['tag'];assert closed['qualified']
        compressed=read(OUT/'compression29'/(tag+'.json'));packet=source(compressed['core']);assert sha(packet)==compressed['core_sha256']
        with zipfile.ZipFile(packet)as z:
            def saved(name):
                key='window/'+name
                if key in z.namelist():return json.loads(z.read(key))
                return read(OUT/'windows'/tag/name)
            result=saved('result.json');prepared=saved('prepared.json')
            registration=read(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']);plan=registration['rows'][prepared['index']]
            classification=saved('launch_classification.json');qualification=saved('record_qualification.json')
            assert result['valid']and result['safety_pass']and qualification['qualified']
            version=version_by_sha[prepared['native_manifest_sha256']]
            assert closed['native_manifest_sha256']==prepared['native_manifest_sha256']==result['scientific_build_sha256']
            if plan.get('rehearsal'):
                rehearsals.append(dict(tag=tag,version=version,kind=plan['rehearsal'],reached=result['reached'],arrival_sim_s=result['arrival_sim_s'],d_min_mm=result['d_min_m']*1000,formal_arrival_rate_eligible=False));continue
            assert classification['category']=='formal'and classification['arm_count']==1 and classification['planner_motion_commands_after_arm']>0
            scene=plan.get('generated_scene_index');family='dev-A'if scene in DEV else'old9'
            clock=json.loads(z.read('timing/task_clock.json'));wall=saved('WALL.json')
            lo_wall=clock['arm_wall_ns'];hi_wall=int(clock['cutoff_bracket'][-1][2])
            if result['reached']:hi_wall=lo_wall+int(wall['arm_to_arrival_wall_s']*1e9)
            events=[]
            for name in z.namelist():
                if name.startswith('window/viscdf_audit/f1_decisions_')and name.endswith('.jsonl'):
                    events.extend(json.loads(line)for line in z.read(name).decode().splitlines())
            requests={r['search_id']:r for r in events if r['kind']=='selection_request'and lo_wall<=r['wall_ns']<=hi_wall}
            ended={};errors=[];late=0
            for event in events:
                if event['kind']not in('selection_result','selection_failure')or event.get('search_id')not in requests:continue
                identity=event['search_id'];assert identity not in ended;ended[identity]=event
                if event['wall_ns']>hi_wall:late+=1;continue
                if event['kind']=='selection_result':latencies[version].append(event['elapsed_ns']/1e9)
                else:errors.append(dict(search_id=identity,error=event.get('error'),elapsed_s=event['elapsed_ns']/1e9))
            duration=[r['elapsed_ns']/1e9 for r in ended.values()if r['kind']=='selection_result'and r['wall_ns']<=hi_wall]
            unfinished=len(set(requests)-set(ended));censored[version]+=unfinished+late
            active=[r for r in events if lo_wall<=r['wall_ns']<=hi_wall]
            kinds=collections.Counter(r['kind']for r in active)
            processed=[r for r in active if r['kind']=='known_advisory_processed']
            native=collections.Counter();failure_status=collections.Counter();lo_sim=result['clock']['arm_clock_ns'];hi_sim=lo_sim+int((result['arrival_sim_s']if result['reached']else 60.)*1e9)
            for r in csv.DictReader(io.StringIO(z.read('native/local_planner_summary.csv').decode())):
                if not lo_sim<=int(r['%time'])<=hi_sim:continue
                message=','.join([r.get('field.data','')]+r.get(None,[]));fields=dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',message))
                native[fields.get('event','missing')]+=1
                if fields.get('event')=='scp_failed':
                    status=re.search(r'(?:^|\s)status=(.*?)(?=\s[A-Za-z0-9_]+=|$)',message)
                    failure_status[status.group(1)if status else'not_published']+=1
            cause_file=OUT/'failure_causes'/(tag+'.json');cause=read(cause_file)if cause_file.exists()else None
            if not result['reached']:assert cause and cause['checked']
            attachments=OUT/'decision_audit'/tag;attachment_bytes=0
            for p in attachments.rglob('*'):
                if p.is_file():source(p);attachment_bytes+=p.stat().st_size
            task=plan['case']+('D'if plan['scene']=='detour_box'else'N'if plan['scene']=='nonblocking_box'else'')
            row=dict(tag=tag,version=version,family=family,index=prepared['index'],scene=scene,task=task,category=plan.get('generated_category','legacy_task'),
                reached=result['reached'],arrival_sim_s=result['arrival_sim_s'],final_distance_cm=result['final_distance_cm'],
                d_min_mm=result['d_min_m']*1000,penetration_upper_mm=result['penetration_upper_mm'],contacts=result['moving_contact_frames'],continuations=result['original_continuations'],
                waiting_s=result['near_static_before_success_s'],waiting_count=result['waiting_count'],longest_stagnation_s=result['longest_stagnation_before_success_s'],
                RTF_min=result['RTF_min'],RTF_median=result['RTF_median'],background_compute=result['background_compute_present'],
                startup_to_cleanup_wall_s=wall['startup_to_cleanup_wall_s'],arm_to_arrival_wall_s=wall['arm_to_arrival_wall_s'],
                observations=result['observation_count'],observation_arrivals=result['observation_arrivals'],prior_cells=result['sensor_prior_cells'],prior_dependencies=result['prior_dependency_cells'],
                core_bytes=packet.stat().st_size,audit_attachment_bytes=attachment_bytes,core_within50MB=packet.stat().st_size<=50000000,audit_within50MB=attachment_bytes<=50000000,
                native_manifest_sha256=prepared['native_manifest_sha256'],core_sha256=sha(packet),S6=result['S6_passed'],LOG=qualification['qualified'],
                function_timing=dict(requests=len(requests),completed_returns=len(duration),latency_s=quantiles(duration),failures=errors,unfinished_at_end=unfinished,completed_after_cutoff=late,
                    scope='Recorded _generate_repair_payload function entry through return/error, within retained task-clock/arrival wall boundary; excludes pre-entry queueing and output-log write. This is not the full native trigger-to-result latency.'),
                map_binding=dict(coherent_snapshot_requests=sum(r.get('map_binding_kind')=='coherent_UNKNOWN_snapshot'and r.get('map')is not None for r in requests.values()),trajectory_identity_only_requests=sum(r.get('map_binding_kind')=='original_VBC_source_trajectory_identity'for r in requests.values()),not_a_claim_of_complete_query_to_consumed_map_binding=True),
                feature_counts=dict(a_start_escape='not_implemented',b_successful_constraint_applications=None,b_count_scope='Not published; failure events cannot establish all successful constraint applications',c_advisories_processed=len(processed),c_with_UNKNOWN_targets=sum(r['unknown_count']>0 for r in processed),c_deferred=kinds['known_advisory_deferred'],c_snapshot_failures=kinds['known_advisory_snapshot_failed'],d_exact_recheck='not_implemented',e_matching_exhaustion_callbacks=kinds['replacement_exhaustion_recovery'],f_request_logs=len(requests),f_candidate_pool_logs=kinds['candidate_pool']),
                native_events=dict(native),native_SCP_failure_status=dict(failure_status),attribution=cause,reference_F0L=reference.get(scene))
            rows.append(row)
    groups={};acceptances={}
    p1={r['index']:r['status']for r in read(OUT/'P1/search/actual_guard_development.json')['rows']}
    devb=OUT/'DEVB/evaluation_manifest.json';corpus=read(devb)if devb.exists()else None
    for version in manifests:
        selected=sorted((r for r in rows if r['version']==version),key=lambda r:r['index']);dev=[r for r in selected if r['family']=='dev-A'];old=[r for r in selected if r['family']=='old9']
        assert len(dev)==10 and{r['scene']for r in dev}==set(DEV)and len(old)==9
        hard=[r for r in dev if r['scene']in(6,19,26,39)and p1[r['scene']]=='有路']
        safe=all(r['contacts']==0 and r['continuations']==0 and r['d_min_mm']>=5 for r in selected)
        dev_pass=sum(r['reached']for r in dev)>=8;old_pass=sum(r['reached']for r in old)>=8
        hard_pass=sum(r['reached']for r in hard)>=int(np.ceil(.75*len(hard)))if len(hard)>=2 else None
        devb_label='generation_pending'if corpus is None else'insufficient_fewer_than4'if corpus['total']<4 else'not_evaluated_P0_stage_cap'
        gate=dict(version=version,native_manifest_sha256=sha(manifests[version]),dev_A=dict(reached=sum(r['reached']for r in dev),total=10,threshold=8,passed=dev_pass),hard_dev_A=dict(reached=sum(r['reached']for r in hard),total=len(hard),only_P1_proven_routes=True,passed=hard_pass),old9=dict(reached=sum(r['reached']for r in old),total=9,threshold=8,passed=old_pass),devB=dict(status=devb_label,certified_corpus_size=None if corpus is None else corpus['total'],evaluated_windows=0,threshold_requires_at_least4=True),safety_passed=safe,overall_passed=False,reason='dev-A, hard-dev-A and old9 gates failed; no further planner iteration or P7 controls authorized by the plan',no_devB_or_test_used_for_tuning=True)
        assert not(dev_pass and old_pass and hard_pass),'Reassess overall gate if actual results ever change'
        acceptances[version]=gate;groups[version]=dict(rows=selected,reached=sum(r['reached']for r in selected),total=len(selected),function_latency_s=quantiles(latencies[version]),function_calls_censored=censored[version])
    result=dict(groups=groups,acceptances=acceptances,rehearsals_excluded=rehearsals,total_formal=len(rows),minimum_d_min_mm=min(r['d_min_mm']for r in rows),contacts=sum(r['contacts']for r in rows),continuations=sum(r['continuations']for r in rows),packet_mean_core_bytes=float(np.mean([r['core_bytes']for r in rows])),packet_mean_actual_audit_bytes=float(np.mean([r['audit_attachment_bytes']for r in rows])),all_packet_caps_pass=all(r['core_within50MB']and r['audit_within50MB']for r in rows),P7_skipped=True,P7_reason='Both allowed versions failed development gates',devB_online_not_evaluated_due_P0_maintenance_cap=True,no_new_model_or_simulation_queries=True,inputs=list(inputs.values()))
    save(OUT/'P6/formal_facts.json',result)
    for version,target in(('F1',OUT/'F1/acceptance.json'),('F1prime',OUT/'F1prime/acceptance.json')):save(target,acceptances[version])
    print('ROUND31_FORMAL_FACTS',len(rows),{k:(v['dev_A']['reached'],v['old9']['reached'])for k,v in acceptances.items()},flush=True)
    return result
if __name__=='__main__':run()
