"""Preserve complete diagnostic windows, physical audits, and conserving ledgers."""
import argparse,csv,gzip,shutil,os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from round18_hold_timeline import score as hold,Stream,load_messages
from round14_hold_ledger import classify,LABELS
from slow_motion_attribution import archive_case,rows
from score_round11_b import score
from run_round8_regression import STUDY,load,save


def ledger(root,folder,entry):
    tag=entry['tag'];out=folder.parent;old=entry['registered']['pipeline']=='phase_e'
    hold(root,folder,out/'hold',tag,historical=old)
    with gzip.open(out/'hold'/tag/'ticks.csv.gz','rt') as f:ticks=list(csv.DictReader(f))
    _,archive,_=archive_case(root,tag)
    with ZipFile(archive) as z:
        planner=Stream(load_messages(z,'local_planner_summary'));commit=Stream(load_messages(z,'commit_summary'))
        references=Stream((int(r['field.header.stamp']),max(abs(float(r['field.velocity'+str(j)])) for j in range(7))) for r in rows(z,'low_level_reference_state'))
    sums=Counter();subs=Counter();result=[]
    for tick in ticks:
        speed=tick['peak_measured_rad_s']
        if speed in ('','None') or float(speed)>.01:continue
        at=int(tick['measurement_ros_ns']);label,detail=classify(tick,references.at(at),planner.at(at,age=250_000_000),commit.at(at,age=250_000_000))
        if old and label==LABELS[-1]:label='frozen_unavailable'
        subtype=''
        if label==LABELS[5]:subtype='in_progress' if tick['cause'] in ('gcdf_review','vbc_review') else 'ended'
        if label==LABELS[6]:subtype='in_progress' if detail.startswith('active_calculation/') else 'ended'
        dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9;sums[label]+=dt;subs[(label,subtype,detail)]+=dt
        result.append(dict(tick,ledger_cause=label,ledger_phase=subtype,ledger_detail=detail))
    total=sum((int(t['end_ros_ns'])-int(t['start_ros_ns']))/1e9 for t in ticks if t['peak_measured_rad_s'] not in ('','None') and float(t['peak_measured_rad_s'])<=.01)
    record=dict(tag=tag,near_static_s=total,exclusive_s={k:sums[k] for k in (*LABELS,'frozen_unavailable')},
        subconditions=[dict(cause=k,phase=s,detail=d,seconds=v) for (k,s,d),v in subs.most_common()],
        unattributed_s=sums[LABELS[-1]],sum_error_s=abs(total-sum(sums.values())),
        numeric_gate_pass=sums[LABELS[-1]]<=1. and abs(total-sum(sums.values()))<=.1,
        approximations=['Goal-stop latch; category 03 separates reference slow from measured tracking lag.',
            '06/07 include in-flight work as authorized. Frozen missing native ownership is explicitly unavailable.',
            'No route availability or limiting constraint is inferred from silence.'])
    dest=out/'ledger'/tag;dest.mkdir(exist_ok=True,parents=True)
    with gzip.open(dest/'ticks.csv.gz','wt') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    save(dest/'summary.json',record);return record

