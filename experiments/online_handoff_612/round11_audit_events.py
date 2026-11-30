"""Retain every unsafe execution-audit entry and its exact native execution identity."""
import csv
import json
from pathlib import Path

from round11_host import save


def messages(path):
    with path.open() as f:
        rows=csv.reader(f);next(rows)
        for line,row in enumerate(rows,2):
            if len(row)<2 or not row[0].isdigit():continue
            data=','.join(row[1:])
            yield line,int(row[0]),dict(t.split('=',1) for t in data.split() if '=' in t),data


def audit(window_root,tag):
    study=window_root/'.runtime_tmp'/tag
    suite=json.loads((study/'baseline/runs'/(tag+'.json')).read_text())
    if suite.get('status')!='COMPLETE':return None
    s=suite['result']; benchmark=s['benchmark_window']
    folder=next((study/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime').glob('*/run'))
    identity={}
    for _,ns,fields,_ in messages(folder/'execution_audit_identity.csv'):
        key=int(fields['audit_trajectory_stamp_ns'])
        identity.setdefault(key,set()).add(int(fields['execution_stamp_ns']))
    verification={}
    for _,ns,fields,_ in messages(folder/'verification_outcome.csv'):
        if fields.get('committed')=='1':
            verification.setdefault(int(fields['execution_stamp_ns']),[]).append(fields)
    tracker=list(messages(folder/'tracker_summary.csv'))
    start=benchmark['start_ros_ns']
    end=benchmark['end_ros_ns']
    # Completed terminal observations may extend the strict reviewer beyond the task interval.
    observation=json.loads((folder/'goal_stop_status.json').read_text()).get('terminal_stop_observation') or {}
    end=observation.get('hold_end_ros_ns') or end
    rows=[]
    for line,stamp,fields,payload in messages(folder/'execution_vbc_summary.csv'):
        if not start<=stamp<=end or (fields.get('has_violation')=='0' and fields.get('success')=='1'):
            continue
        alias=int(fields['trajectory_stamp_ns'])
        found=sorted(identity.get(alias,set()))
        matching=[item for item in tracker if item[2].get('sample_ros_ns')==str(alias) and item[2].get('execution_stamp_ns') in set(map(str,found))]
        verified=verification.get(found[0],[]) if len(found)==1 else []
        rows.append(dict(tag=tag,recorder_ros_ns=stamp,elapsed_ros_s=(stamp-start)*1e-9,
            candidate_or_trajectory_stamp_ns=alias,execution_owners=found,exact_committed_identity=verified,
            matched_tracker=[dict(ros_ns=t[1],state=t[2].get('execution_state'),seq=t[2].get('seq'),
                            aborted=t[2].get('execution_aborted')) for t in matching],
            event='execution_vbc_summary',evaluation_trigger=fields.get('evaluation_trigger'),
            trajectory_source=fields.get('trajectory_source'),success=fields.get('success'),has_violation=fields.get('has_violation'),
            original_reason=fields.get('reason'),native_state_subcondition=fields.get('native_state_subcondition'),
            unified_reason=fields.get('unified_gate_reason') or fields.get('unified_margin_reason'),
            phase_evidence={k:v for k,v in fields.items() if k.startswith('native_') or k.startswith('unified_')},violation_count=fields.get('violation_count'),evidence_line=line,
            source=str(folder/'execution_vbc_summary.csv'),raw_payload=payload))
    expected=s.get('execution_vbc',{}).get('unsafe')
    if expected is not None and expected!=len(rows):
        raise RuntimeError('Source execution-event count disagrees with native scoring: '+tag)
    return dict(real_armed=s['contact_guard'].get('armed'),valid_window=s.get('valid_window'),
            original_start_ros_ns=start,original_end_ros_ns=end,task_success=s.get('task_success'),strict_success=s.get('strict_success'),
            original_overall_safe=s.get('overall_safe'),original_configured_audits_passed=s.get('configured_audits_passed'),
            contacts=len(s.get('contact_events',[])),commits=s.get('commits'),native_audit=s.get('execution_vbc'),
            review_issues=s.get('review_issues'),events=rows)


def summarize(workspace,root):
    results={}
    for dest in sorted((root/'layers').glob('layer4_*')):
        if not (dest/'task_clock.json').is_file():continue
        a=json.loads((dest/'renderer_trial.json').read_text())['argv'];tag=a[a.index('--tag')+1]
        result=audit(workspace,tag)
        if result is not None:results[tag]=result
    save(root/'native_audits.json',results)
    return results
