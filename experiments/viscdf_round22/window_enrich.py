"""Native frozen observation tokens, compute traces, and explicit audit limits."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile
import numpy as np
from common import OUT,sha,save


def enrich(tag):
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text());run=Path(result['raw_run_directory'])
    lo=result['clock']['arm_clock_ns'];hi=lo+60_000_000_000
    cutoff=lo+round(result['arrival_sim_s']*1e9) if result['reached'] else hi
    tokens={}
    file=run/'visibility_guidance.csv'
    if file.exists():
        with file.open() as f:
            for r in csv.DictReader(f):
                at=int(r['%time']);token=r.get('field.observation_token','none')
                if not lo<=at<=cutoff or token=='none' or r.get('field.drive_enabled')!='1':continue
                row=tokens.setdefault(token,dict(first_native_guidance_ns=at,last_native_guidance_ns=at,min_q_inf=None))
                row['last_native_guidance_ns']=at
    acq=run/'visibility_acquisition_summary.csv'
    if acq.exists():
        for line in acq.read_text().splitlines()[1:]:
            stamp,text=line.split(',',1);at=int(stamp)
            if not lo<=at<=cutoff:continue
            f=dict(x.split('=',1) for x in text.split() if '=' in x);token=f.get('active_q_vis_token','none')
            if token not in tokens:continue
            value=float(f.get('active_q_distance_inf','nan'))
            if math.isfinite(value):
                row=tokens[token];row['min_q_inf']=value if row['min_q_inf'] is None else min(row['min_q_inf'],value)
    traces=[]
    for file in (run/'projector_traces').glob('*.json'):
        d=json.loads(file.read_text())
        try:created=d['deadline_absolute_ros_s']-d['c4_6_deadline_remaining_at_discovery_s']
        except (KeyError,TypeError):continue
        if not lo<=round(created*1e9)<=hi:continue
        traces.append(dict(file=str(file),sha256=sha(file),observation_token=d.get('observation_token'),
            generation_ros_s=created,generation_ms=d.get('c4_6_q_vis_generation_ms'),branch_ms=d.get('c4_6_per_sensor_branch_compute_ms')))
    times=[r['generation_ms'] for r in traces if r['generation_ms'] is not None and math.isfinite(r['generation_ms'])]
    archive=folder/'native_original.zip'
    if not archive.exists():archive=next(run.parents[2].glob('*live_'+tag+'.zip'))
    with ZipFile(archive) as z:
        log=z.read('logs/low_level_tracker.log').decode(errors='replace')
    stops=[s for s in log.splitlines() if '[TRACKING_STOP_SWEEP]' in s or '[TRACKING_ERROR_STOP]' in s]
    report=dict(tag=tag,served_view_target_tokens=len(tokens),tokens=tokens,
        count_scope='Unique native observation_token with drive_enabled=1 in the actual visibility_guidance stream before task success/end; generated but unserved and after-goal targets are separate.',
        generated_obligations=len(traces),generation_traces=traces,
        generation_p50_ms=None if not times else float(np.percentile(times,50)),generation_p99_ms=None if not times else float(np.percentile(times,99)),
        new_VisCDF_audit_enabled=False,D3_complete=False,D4_complete=False,
        hit_count=None,hit_count_reason='F0 frozen recording does not contain every selected-pose head prediction and full refreshed target region; no O4 hit rate is invented.',
        native_tracking_stop_log_lines=stops,tracker_log_in_zip='logs/low_level_tracker.log',
        exact_signoff_snapshot_join_complete=False,
        DR_reason='Full float snapshots and mapper request/response hashes retained. Frozen VBC/native GCDF binaries lack the required per-signoff source identities; do not join a nearest-time map.')
    save(folder/'frozen_observation_audit.json',report)
    result.update(observation_count=len(tokens),observation_hits=None,native_tracking_stops=stops,
        observation_count_scope=report['count_scope'],VisCDF_complete_query_count=None,
        VisCDF_native_generation_calls=len(traces),VisCDF_generation_p50_ms=report['generation_p50_ms'],
        VisCDF_generation_p99_ms=report['generation_p99_ms'],DR_complete=False)
    save(folder/'result.json',result);print(tag,'served targets',len(tokens),'generated',len(traces),'native stops',len(stops),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+');a=p.parse_args()
    for tag in a.tags:enrich(tag)
