"""Extend original hold evidence to every measured near-static 10 ms bin."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from c1_hold_timeline import score
from slow_motion_attribution import archive_case,rows
from run_round8_regression import STUDY,load,save


def ledger(root,tag):
    stage=root/STUDY/'612_round13'
    entry=next(r for p in (stage/'c/attempts').glob('*.json') for r in load(p) if r['tag']==tag)
    if not entry.get('rtf'):raise ValueError('A complete task interval is required')
    score(root,stage/'c',stage/'hold',tag)
    source=stage/'hold'/tag
    with gzip.open(source/'ticks.csv.gz','rt') as f: ticks=list(csv.DictReader(f))
    _,archive,_=archive_case(root,tag)
    commands={}
    with ZipFile(archive) as z:
        for row in rows(z,'low_level_reference_state'):
            commands[int(row['field.header.stamp'])]=max(abs(float(row['field.velocity'+str(j)])) for j in range(7))
    stamps=np.asarray(sorted(commands),dtype=np.int64)
    counters=Counter();result=[]
    for tick in ticks:
        if tick['peak_measured_rad_s'] in ('','None'):continue
        if float(tick['peak_measured_rad_s'])>.01:continue
        t=int(tick['measurement_ros_ns']); ref=np.searchsorted(stamps,t,side='right')-1
        cause=tick['cause']; detail=tick['reason']
        if cause=='monitor_braking':label='02_monitor_braking'
        elif tick['held']=='False':
            fresh=ref>=0 and t-int(stamps[ref])<=50_000_000
            label='03_executing_slow' if fresh else '12_unattributed'
            detail='tracking_lag' if fresh and commands[stamps[ref]]>.01 else detail
        elif cause=='tracker_receipt':label='04_handoff_gap'
        elif cause in ('gcdf_review','vbc_review'):label='06_signing_review'
        elif cause=='solving':label='07_scp_computing'
        elif cause=='map_snapshot':label='11_map_or_snapshot'
        elif cause=='ready_without_request':label='09_ready_without_request'
        elif cause in ('named_state','same_shape'):label='08_named_planning_wait'
        else:label='12_unattributed'
        dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9
        counters[label]+=dt
        result.append(dict(tick,round13_cause=label,round13_detail=detail))
    total=sum((int(t['end_ros_ns'])-int(t['start_ros_ns']))/1e9 for t in ticks
              if t['peak_measured_rad_s'] not in ('','None') and float(t['peak_measured_rad_s'])<=.01)
    residual=abs(sum(counters.values())-total)
    if residual>.1:raise ValueError('Nonconserving near-static ledger')
    destination=stage/'ledger'/tag
    destination.mkdir(parents=True,exist_ok=True)
    with gzip.open(destination/'ticks.csv.gz','wt') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    report=dict(tag=tag,total_near_static_sim_s=total,exclusive_sim_s=dict(counters),
                residual_s=residual,unattributed_s=counters['12_unattributed'],
                numeric_conservation_pass=residual<=.1 and counters['12_unattributed']<=1., K1_full_semantics_pass=False,
                incomplete_semantics=['goal tolerance before native success latch',
                    'separate signing veto from in-flight review','route availability matched to each idle bin'])
    save(destination/'summary.json',report)
    return report


if __name__=='__main__':
    import sys
    for tag in sys.argv[2:]:print(ledger(Path(sys.argv[1]),tag),flush=True)
