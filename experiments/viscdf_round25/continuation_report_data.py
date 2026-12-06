"""Read-only compact report inputs; never turns missing evidence into a pass."""
import statistics,subprocess
from round25_common import *
from launch_evidence import counts

FIELDS=('reached','arrival_sim_s','final_distance_cm','near_static_before_success_s',
        'waiting_count','longest_stagnation_before_success_s','monitor_brakes',
        'monitor_mean_recovery_s','new_safety_layer_events','d_min_m',
        'penetration_upper_mm','moving_contact_frames','original_continuations',
        'observation_count','observation_arrivals','selected_then_seen_any',
        'selected_then_seen_sensor','selected_then_seen_any_censored',
        'selected_then_seen_sensor_censored','filter_calls','prior_dependency_cells',
        'selection_VisCDF_queries','guidance_VisCDF_queries','S6_passed')
BASELINES=('c633lsan002e1retry3','c633lsan015n1','c633lho025e1','c633lho022e1',
           'c633lho019e1','c633lho005d1','c633lho005n1','c633lho007n1','c633lho015d1')

def load(path):return json.loads(Path(path).read_text())

def retained_size(tag,result):
    roots=[OUT/'windows'/tag,OUT/'current_retention'/tag,OUT/'VisCDF_online'/tag,
           OUT/'CF'/tag,OUT/'contacts'/tag,OUT/'windows/timing'/tag,Path(result['raw_run_directory'])]
    summary=Path(result['native_summary_path']);roots.append(summary)
    runtime=Path(result['raw_run_directory']).parents[3]
    roots.extend((runtime/'outputs/cdf_model_ab').glob('*'+tag+'*'))
    seen=set();logical=allocated=files=0
    for root in roots:
        for p in ([root]if root.is_file()else root.rglob('*')):
            if p.is_symlink()or not p.is_file():continue
            s=p.stat();key=(s.st_dev,s.st_ino)
            if key in seen:continue
            seen.add(key);logical+=s.st_size;allocated+=s.st_blocks*512;files+=1
    return dict(logical_bytes=logical,allocated_bytes=allocated,unique_files=files,
        scope='Distinct current files/inodes in window,retention packet,D3/D4,causal CF,contacts,timing,native run text,case summary and matching cdf_model_ab outputs. Shared production binaries/weights excluded. Original pre-compression manifest bytes are not substituted for current retained sizes.')

def run():
    ledger=counts();formal=[];rehearsals=[]
    for start in ledger['rows']:
        folder=OUT/'windows'/start['tag'];file=folder/'result.json'
        if not file.exists():continue
        result=load(file);prepared=load(folder/'prepared.json')
        plan=load(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE'])['rows'][prepared['index']]
        row=dict(tag=start['tag'],case=plan['case'],scene=plan['scene'],stack=plan['report_stack'],
                 generated_scene_index=result.get('generated_scene_index'),
                 result_sha256=sha(file),**{k:result.get(k)for k in FIELDS})
        row['retained_size']=retained_size(start['tag'],result)
        qualification=folder/'record_qualification.json'
        row['LOG']=None if not qualification.exists()else load(qualification)['qualified']
        row['LOG_errors']=[]if not qualification.exists()else load(qualification)['errors']
        if start['category']=='formal':formal.append(row)
        elif start.get('rehearsal'):rehearsals.append(row)
    baselines=[]
    for tag in BASELINES:
        result=load(R23/'windows'/tag/'result.json')
        baselines.append(dict(tag=tag,reached=result['reached'],arrival_sim_s=result['arrival_sim_s']))
    comparisons=[]
    for mode in ('AV-R','AV-G','AV-RG'):
        rows=[r for r in formal if r['stack']==mode];bycase={(r['case'],r['scene']):r for r in rows}
        registry=load(OUT/'windows/preregistration_AVR_A.json')['rows'][:9]
        pairs=[(base,bycase[(plan['case'],plan['scene'])])for plan,base in zip(registry,baselines)
               if (plan['case'],plan['scene'])in bycase]
        common=[(a['arrival_sim_s'],b['arrival_sim_s'])for a,b in pairs if a['reached']and b['reached']]
        a=statistics.median([x for x,y in common])if common else None
        b=statistics.median([y for x,y in common])if common else None
        complete=len(rows)==9
        comparisons.append(dict(stack=mode,formal_windows=len(rows),reached=sum(r['reached']for r in rows),
            complete=complete,common_reached_tasks=len(common),matched_F0L_median_s=a,
            matched_ablation_median_s=b,matched_median_ratio=None if a is None else b/a,
            worse=None if not complete else(sum(r['reached']for r in rows)<9 or b/a>=1.3),
            rule='Fewer arrivals or ratio of matched arrival-time medians >=1.3; not median of per-task ratios.'))
    vq=load(OUT/'VQ2/results.json')
    vq_rows=[{k:r[k]for k in ('tag','selection','point','cell','selected_sensor',
              'classification','first_write_interval_ns','sensors_certain','sensors_possible',
              'selected_q_distance_rad_interval')}for r in vq['rows']]
    protocol=load(OUT/'protocol.json');began=protocol['started_wall_ns'];peak=0;gap=0.;age=0.;samples=0
    missing_disk_fields={k:0 for k in ('project_upper_bytes','record_gap_s','whole_scan_age_s')}
    for line in (DISK/'every_2s.jsonl').open():
        r=json.loads(line)
        if r['wall_ns']<began:continue
        samples+=1
        for key in missing_disk_fields:
            if r.get(key)is None:missing_disk_fields[key]+=1
        if r.get('project_upper_bytes')is not None:peak=max(peak,r['project_upper_bytes'])
        if r.get('record_gap_s')is not None:gap=max(gap,r['record_gap_s'])
        if r.get('whole_scan_age_s')is not None:age=max(age,r['whole_scan_age_s'])
    gen=OUT/'GEN_versions/v1_native50';recerts=[load(p)for p in (gen/'recertification').glob('*.json')]
    accepted=[load(p)for p in (gen/'accepted/GEN').glob('*/result.json')]
    final=OUT/'GEN/final_manifest.json'
    loading=OUT/'GEN/loading.json';loaded=False
    if final.exists()and loading.exists():
        from verify_gen import loading_matches
        loaded=loading_matches(load(final),load(loading))
    data=dict(generated_wall_ns=time.time_ns(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=WORKTREE,text=True).strip(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip(),
        counts={k:v for k,v in ledger.items()if k!='rows'},starts=ledger['rows'],formal=formal,rehearsals=rehearsals,
        baselines=baselines,comparisons=comparisons,VQ2=dict(rows=vq_rows,counts=vq['classification_counts'],source_sha256=sha(OUT/'VQ2/results.json')),
        GEN=dict(native50_recertification=len(recerts),native50_recertified=sum(r['feasible']for r in recerts),
                 accepted=len(accepted),manifest_fixed=final.exists(),loaded=loaded),
        TB_D2=dict(completed_trial_summaries=len(list((OUT/'TB_D2/filled/trials').glob('*.json'))),
                   required=2424,all_error_tables_complete=(OUT/'TB_D2/filled/error_tables.json').exists(),
                   original_TB3_qualified=False,new_physical_trials=0),
        pending_D4_scope=load(OUT/'pending_D4_filter_scope.json'),
        disk=dict(start_bytes=protocol['start_disk']['project_upper_bytes'],round_peak_upper_bytes=peak,
                  max_heartbeat_gap_s=gap,max_whole_scan_age_s=age,period_samples=samples,
                  missing_fields_per_sample=missing_disk_fields,current=load(DISK/'live.json')))
    save(OUT/'continuation_report_data.json',data)
    print('Report evidence snapshot:',len(formal),'formal windows;',data['GEN'],';',data['TB_D2'])

if __name__=='__main__':run()
