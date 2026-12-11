"""Correspondence between actual native events, observations and the trial row."""
import collections
import csv
import io
import json
from pathlib import Path
import re
import zipfile

from common35 import OUT, read

FIELDS=re.compile(r'([a-zA-Z0-9_]+)=([^\s,]+)')


def rows(csv_bytes, lo, hi):
    for row in csv.DictReader(io.StringIO(csv_bytes.decode())):
        t=int(row['%time'])
        if lo<=t<hi:
            payload=','.join([row.get('field.data','')]+row.get(None,[]))
            yield dict(FIELDS.findall(payload))


def first_ten(data, verification, arm):
    end=arm+10_000_000_000
    event=collections.Counter(r.get('event','missing') for r in rows(data,arm,end))
    checks=list(rows(verification,arm,end))
    evaluated=[r for r in checks if r.get('success') in ('0','1') and 'has_violation' in r]
    rejected=collections.Counter()
    for r in evaluated:
        if r['success']=='0' or r['has_violation']=='1':
            kind='VBC_UNKNOWN' if r['success']=='1' else 'VBC_evaluation_failure'
            rejected[kind+':'+r.get('reason','unpublished')]+=1
    native={k:n for k,n in event.items() if any(w in k.lower() for w in ('reject','unsafe','infeasible','exhausted'))}
    return dict(candidate_vbc_evaluations=len(evaluated),candidate_proposals=event.get('cdf_query_armed',0),
                native_rejection_events=native,verification_rejections=dict(rejected),
                scopes='Candidate proposals use cdf_query_armed events. VBC evaluations and native rejection events have separate denominators.')


def retained_first_ten(path):
    """Distinguish published candidates, final verification, and transport admission."""
    with zipfile.ZipFile(path) as archive:
        arm=json.loads(archive.read('window/result.json'))['clock']['arm_clock_ns']
        end=arm+10_000_000_000
        local=archive.read('native/local_planner_summary.csv')
        metrics=first_ten(local,archive.read('native/candidate_vbc_summary.csv'),arm)
        published=sum(r.get('event')=='candidate_published' for r in rows(local,arm,end))
        verification=collections.Counter()
        admission=collections.Counter()
        for row in rows(archive.read('native/verification_outcome.csv'),arm,end):
            if row.get('result')!='safe':
                verification[f"{row.get('result','missing')}:{row.get('safety_gate','unpublished')}"]+=1
        for row in rows(archive.read('native/candidate_admission_status.csv'),arm,end):
            if row.get('admission_stage')=='rejected':
                admission[row.get('reason','unpublished')]+=1
        metrics.update(cdf_requests=metrics.pop('candidate_proposals'),candidates_published=published,
                       final_verification_rejections=dict(verification),transport_admission_rejections=dict(admission),
                       scopes='All counts are native events in [arm, arm+10s). Local CDF requests, published '
                              'candidates, candidate VBC evaluations, final verification and admission are separate streams.')
        return metrics


def seeing(d4):
    count=collections.Counter()
    for row in d4['rows']:
        values=row['selected_then_seen_3s']['selected_sensor']
        if values is None:
            count['no_sensor_identity']+=1
            continue
        for value in values:
            if value is None:
                count['censored']+=1
            else:
                count['observed']+=1
                count['seen']+=int(value)
    return dict(seen=count['seen'],observed=count['observed'],censored=count['censored'],
                selections_without_sensor=count['no_sensor_identity'],
                rate=count['seen']/count['observed'] if count['observed'] else None)


def extra(folder, row, result, raw):
    outcome=read(OUT/'VisCDF_online'/folder.name/'D4.json')
    return dict(intended_band=row.get('channel_intended_band'),repeat=row['formal_repeat'],
                diagnostic_only=row['known_map_diagnostic'],rehearsal=bool(row['rehearsal']),
                selected_sensor_3s=seeing(outcome),
                first_10_s=first_ten((raw/'local_planner_summary.csv').read_bytes(),
                                    (raw/'candidate_vbc_summary.csv').read_bytes(),result['clock']['arm_clock_ns']))


def random_trigger(folder, arm):
    examined=0
    for path in sorted((folder/'viscdf_audit').glob('random_search_*.jsonl')):
        with path.open() as source:
            for line in source:
                row=json.loads(line)
                if row.get('ros_ns',arm) is not None and row.get('ros_ns',arm)>=arm:
                    examined+=int(row.get('choice',{}).get('candidate_poses',0))
    return dict(kind='native_AV_R_candidate_sampling',candidate_poses=examined,passed=examined>0)
