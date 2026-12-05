"""Offline, evidence-backed rehearsal qualification; cannot clear a stop."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from round23_common import OUT,OLD,DISK,WINDOWS,save,sha
from command_proof import WIRE

def records(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]

def map_receipts(tag):
    folder=OUT/'windows'/tag
    versions={r['snapshot_key']:r for r in records(folder/'float_map.versions.jsonl')}
    index={r['sha256'] for r in records(folder/'float_map.index.jsonl')}
    published={r['snapshot_key']:int(r['map_stamp_ns']) for r in records(folder/'float_map.tracking.jsonl')}
    queries=defaultdict(list)
    for r in records(folder/'float_map.queries.jsonl'):
        queries[(r['request_sha256'],r['response_sha256'])].append(r)
    joined=[];errors=[]
    for file in sorted((folder/'map_use_audit').glob('*.jsonl')):
        for r in records(file):
            matches=[]
            for query in queries[(r['request_sha256'],r['response_sha256'])]:
                v=versions.get(query['snapshot_key'])
                if (v and v['instance']==r['instance'] and int(v['revision'])==r['revision']
                    and int(query['wall_ns'])<=r['received_wall_ns'] and v['sha256'] in index):
                    matches.append((query,v))
            keys={q['snapshot_key'] for q,v in matches}
            if len(keys)!=1:
                errors.append(dict(file=file.name,sequence=r['sequence'],matching_snapshots=sorted(keys)))
                continue
            query,v=matches[-1]
            publication=published.get(query['snapshot_key'])
            joined.append(dict(receipt=r,snapshot_key=query['snapshot_key'],snapshot_sha256=v['sha256'],
                snapshot_recording_sim_ns=int(v['ros_ns']),publication_sim_ns=publication,use_sim_ns=r['received_sim_ns'],
                publication_to_use_ns=None if publication is None else r['received_sim_ns']-publication))
    result=dict(tag=tag,passed=bool(joined) and not errors,receipts=len(joined),errors=errors,
        max_publication_to_use_ns=max((r['publication_to_use_ns'] for r in joined if r['publication_to_use_ns'] is not None),default=None),rows=joined,
        matching='Exact request/response hashes AND server instance/revision, server record wall time no later than client receipt. No nearest-map substitution.',
        timing_note='Version recording can follow the query; it is not publication time. Publication times come from tracking records. Per-process ROS clocks may differ by1ms; some server snapshots are queried before publication. Signed delays are retained, never clamped.')
    save(folder/'map_receipt_join.json',result)
    return result

def coverage(tag):
    start=next(r for r in records(OUT/'windows/starts.jsonl') if r['tag']==tag)
    done=json.loads((OUT/'windows'/tag/'launch_return.json').read_text())
    full=records(DISK/'whole_scans.jsonl')
    before=next(r for r in full if r['scan_id']==start['disk']['whole_scan_id'])
    after=next(r for r in full if r['began_wall_ns']>=done['wall_ns'] and r['generation']==before['generation'])
    whole_delta=after['project_bytes']-before['project_bytes']
    quick_delta=after['quick_reference']['total_bytes']-before['quick_reference']['total_bytes']
    difference=abs(whole_delta-quick_delta);tolerance=max(50_000_000,.01*abs(whole_delta))
    result=dict(tag=tag,passed=difference<=tolerance,whole_growth_bytes=whole_delta,
        quick_growth_bytes=quick_delta,absolute_difference_bytes=difference,tolerance_bytes=tolerance,
        roots=before['roots'],start_scan=before,end_scan=after,
        scope='Whole and fast scans immediately before launch and first completed whole scan begun after launch return; immutable historical scans, before cleanup.')
    save(OUT/'RH'/f'{tag}_disk_coverage.json',result);return result

def percentile(values):
    return dict(n=len(values),p50_us=None if not len(values) else float(np.percentile(values,50)),
        p99_us=None if not len(values) else float(np.percentile(values,99)))

def evaluation_us(rows):
    result=[]
    for row in rows:
        # rostopic echo CSV strings contain unquoted commas in vector fields.
        # DictReader preserves the remaining pieces under None.
        payload=','.join([row.get('field.data','')]+row.get(None,[]))
        match=re.search(r'(?:^|\s)total_eval_ms=([^\s]+)',payload)
        if match:result.append(float(match.group(1))*1000.)
    return result

def cycles(tag):
    folder=OUT/'windows'/tag;clock=json.loads((OUT/'windows/timing'/tag/'task_clock.json').read_text())
    lo=clock['arm_clock_ns'];hi=lo+60_000_000_000
    parts=[np.fromfile(str(f),WIRE) for f in (folder/'command_audit').glob('commands_*.bin')]
    rows=np.concatenate(parts);rows=rows[(rows['sim']>=lo)&(rows['sim']<=hi)]
    result={name:percentile((rows[rows['stage']==stage]['end'].astype(np.int64)-rows[rows['stage']==stage]['begin'].astype(np.int64))/1000.)
        for name,stage in [('tracker',12),('limiter',13)]}
    raw=Path(json.loads((folder/'result.json').read_text())['raw_run_directory'])
    with (raw/'candidate_vbc_summary.csv').open() as f:
        data=list(csv.DictReader(f))
    values=evaluation_us(data)
    result['signoff']=percentile(values)
    # Frozen F0 cannot be instrumented retroactively. Missing full-cycle fields
    # remain missing; publication-only intervals are a different measurement.
    historical=[]
    from zipfile import ZipFile
    for oldtag in WINDOWS:
        file=OLD/'windows'/oldtag/'native_original.zip'
        with ZipFile(file) as z:
            eligible=[n for n in z.namelist() if n.endswith('/candidate_vbc_summary.csv')]
            values=[]
            if eligible:
                import io
                values=evaluation_us(csv.DictReader(io.StringIO(z.read(eligible[0]).decode())))
            historical.append(dict(tag=oldtag,signoff=percentile(values),tracker=None,limiter=None,
                missing_reason='Frozen native archive has no full tracker/limiter callback begin/end instrumentation',archive_sha256=sha(file)))
    result=dict(tag=tag,recording_on=result,recording_off_historical=historical,
        definition='Complete callback/evaluation wall interval; end-record write itself excluded. Never substitute publication-only timing.')
    save(OUT/'RH'/f'{tag}_cycles.json',result);return result

def qualify(tag):
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text())
    d3=json.loads((OUT/'VisCDF_online'/tag/'D3.json').read_text())
    d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text())
    ra=json.loads((OUT/'RH/RA.json').read_text())
    joins=map_receipts(tag);disk=coverage(tag);timing=cycles(tag)
    arms=records(folder/'arm_events.jsonl');sent=[r for r in arms if r['event']=='arm_emitted']
    ready=json.loads((folder/'prearm_complete.json').read_text())
    errors=[]
    requirements=dict(RA=ra['passed'],physical_safety=result['safety_pass'],valid_window=result['valid'],
        arm_exactly_one=len(sent)==1,map_receipts=joins['passed'],D3_readable=d3['calls']>0,
        D4_complete=d4['all_arrivals_have_O2_O3_O4'],disk_coverage=disk['passed'],
        full_cycle_on=all(v['n']>0 for v in timing['recording_on'].values()),
        no_global_stop=not (OUT/'online_stop.json').exists(),no_local_diagnostic=not(folder/'diagnostic_abort.json').exists())
    errors=[k for k,v in requirements.items() if not v]
    row=dict(qualified=not errors,tag=tag,requirements=requirements,errors=errors,arm_events=arms,
        prearm_receipt=ready,task_result_sha256=sha(folder/'result.json'),
        D3_calls=d3['calls'],D4_selections=d4['selections'],D4_arrivals=d4['arrivals'],
        historical_full_cycle_off_available=False,
        timing_limitation='Old F0 has no complete tracker/limiter callback clocks; recording overhead remains separately measured, not reconstructed.')
    save(OUT/'RH/RB.json',row);save(OUT/'qualification/RH.json',row)
    print(json.dumps({k:v for k,v in row.items() if k not in ('arm_events','prearm_receipt')},indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('tag');a=p.parse_args();qualify(a.tag)
