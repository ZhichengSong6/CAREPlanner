"""Machine-readable closeout facts; the required human report is inline chat.

Never rewrites an issued gate receipt to make a past launch look different.
"""
import datetime
import json
from pathlib import Path
import subprocess
import numpy as np
from round23_common import ROOT,OUT,STUDY,WORKTREE,save,sha


def run():
    lc=json.loads((OUT/'LC/current.json').read_text());tags=[r['tag'] for r in lc['rows'] if r['category']=='formal']
    windows=[];d3counts={};d4rows=[];latencies=[];dr=[]
    for tag in tags:
        r=json.loads((OUT/'windows'/tag/'result.json').read_text());d3=json.loads((OUT/'VisCDF_online'/tag/'D3.json').read_text());d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text());clock=r['clock'];lo=clock['arm_clock_ns']
        raw=json.loads((OUT/'windows'/tag/'minimum_raw_manifest.json').read_text());join=json.loads((OUT/'windows'/tag/'signoff_snapshot_join.json').read_text())
        cf=json.loads((OUT/'CF'/tag/'result.json').read_text());minimum=json.loads((OUT/'CF'/tag/'numerical_minimum.json').read_text())
        windows.append(dict(tag=tag,result=r,minimum_raw_logical_bytes=raw['logical_bytes'],D3_calls=d3['calls'],D3_pairs=d3['pairs'],CF=cf['modes'],CF_minimum=minimum['modes']))
        dr.append(dict(tag=tag,passed=join['passed'],counts=join['counts']))
        for row in d3['rows']:
            key=(row['head'],row['oracle']);d3counts.setdefault(key,np.zeros(4,np.int64))
            d3counts[key]+=np.array([row[k] for k in ('n','tp','fp','fn')])
        for file in d3['raw']:
            for line in Path(file['file']).open():
                row=json.loads(line)
                if row.get('role')!='selected_pose_measurement' and row.get('ros_ns') is not None and lo<=row['ros_ns']<=lo+60_000_000_000:latencies.append(row['model_ns']/1e6)
        d4rows.extend(dict(tag=tag,number=i+1,**row) for i,row in enumerate(d4['rows']))
    from online_viscdf_audit import summarize
    d3=dict(calls=sum(r['D3_calls'] for r in windows),pairs=sum(r['D3_pairs'] for r in windows),rows=summarize(d3counts),
        latency_p50_p99_ms=np.percentile(latencies,[50,99]).tolist())
    d4=dict(selections=len(d4rows),points=sum(len(r['selected']['points']) for r in d4rows),arrivals=sum(r['arrived'] for r in d4rows),
        missing_native_analytical_filter_records=sum(r['selected'].get('analytical_filters') is None for r in d4rows),rows=d4rows)
    # Correct the reporting status, preserving the original readiness receipt.
    rb=json.loads((OUT/'RH/RB.json').read_text());rb_d4=json.loads((OUT/'VisCDF_online'/rb['tag']/'D4.json').read_text())
    rh_review=dict(original_gate_receipt_sha256=sha(OUT/'RH/RB.json'),original_gate_qualified=rb['qualified'],reporting_status='partial',
        missing_native_filter_records=sum(r['selected'].get('analytical_filters') is None for r in rb_d4['rows']),
        historical_OFF_full_tracker_limiter_cycle_available=rb['historical_full_cycle_off_available'],
        correction='Original R-B checker verified D4 arrival optical/write outcomes but omitted the analytical-filter field. Native selected records contain null because the obligation did not retain per_sensor_hybrid. Do not replace this with a reconstructed acceptance decision. Formal physical results remain reported; this recording requirement did not fully pass.')
    save(OUT/'RH/closeout_review.json',rh_review)
    beats=[json.loads(line) for line in (OUT/'disk_v2/every_2s.jsonl').open()];scans=[json.loads(line) for line in (OUT/'disk_v2/whole_scans.jsonl').open()]
    formal_gates=[json.loads((OUT/'windows'/t/'prearm_disk.json').read_text())['disk'] for t in tags]
    disk=dict(start_first_completed_scan_bytes=scans[0]['project_bytes'],first_formal_upper_bytes=formal_gates[0]['project_upper_bytes'],
        peak_upper_bytes=max(r['peak_upper_bytes'] for r in beats),end_latest_completed_scan_bytes=scans[-1]['project_bytes'],
        maximum_heartbeat_gap_s=max(r['max_record_gap_s'] for r in beats),maximum_whole_scan_duration_s=max(r['duration_s'] for r in scans),
        maximum_whole_scan_age_s=max(r['whole_scan_age_s'] for r in beats if r['whole_scan_age_s'] is not None),
        maximum_whole_scan_age_at_formal_gate_s=max(r['whole_scan_age_s'] for r in formal_gates),
        scope='Allocated decimalGB, project plus configured external ROS/Gazebo logs, hardlink-aware baseline plus quick-growth upper estimate.')
    markers=[]
    for file in [STUDY/'612_round21/online_stop.json',*(OUT/'ST/archived').rglob('*.original.json')]:
        markers.append(dict(path=str(file),mtime=datetime.datetime.fromtimestamp(file.stat().st_mtime).astimezone().isoformat(),sha256=sha(file),reason=json.loads(file.read_text()).get('reason'),
            classification='safety, untouched' if file.parent.name=='612_round21' else 'diagnostic, archived without byte changes'))
    bench=[dict(path=str(f),sha256=sha(f),mtime_ns=f.stat().st_mtime_ns) for f in (OUT/'TB1').rglob('*.latch')]
    save(OUT/'ST/closeout_inventory.json',dict(operational_markers=markers,TB1_trial_latches=bench,
        scope='Operational global/diagnostic stops listed separately from intentionally latched per-trial calibration state. No per-trial latch was reset or released.'))
    pg_folder=OUT/'PGb_TB1_all_links'
    pg=json.loads((pg_folder/'result.json').read_text());greedy=json.loads((pg_folder/'greedy.json').read_text())
    if len(greedy)!=2:raise RuntimeError('Both P2 reduction orders must finish before closeout')
    tb=json.loads((OUT/'qualification/TB1.json').read_text())
    if tb['qualified']:raise RuntimeError('This closeout branch is specifically the twice-failed TB1 route')
    result=dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=WORKTREE,text=True).strip(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip(),
        stages=dict(prerequisite='Rehearsal runtime/physical checks complete; recording limitations declared',P1='Nine formal F0L windows complete, safety and arrival targets met; DR and native analytical-filter record incomplete',
            P2='Completed: both independent batches failed100percent gate',P3='Skipped as required, zero F+ windows/qualification benches',P4='Offline candidate CF and PGb complete, TB1 unqualified'),
        startup_counts={k:lc[k] for k in ('formal','non_motion','rehearsals','pending')},windows=windows,D3=d3,D4=d4,DR=dr,
        RH_closeout_review=rh_review,disk=disk,TB1=tb,PGb=pg,
        component_released=False,V2_trained=False,protected612_stop_sha256=sha(STUDY/'612_round21/online_stop.json'))
    save(OUT/'closeout_facts.json',result)
    print(json.dumps(dict(stages=result['stages'],counts=result['startup_counts'],disk=disk,D3_calls=d3['calls'],D4={k:v for k,v in d4.items() if k!='rows'}),indent=2))


if __name__=='__main__':run()
