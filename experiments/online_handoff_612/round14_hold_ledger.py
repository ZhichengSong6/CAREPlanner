"""Conserving measured-time ledger; uncertainty is never assigned to a failure."""
from collections import Counter
import argparse,csv,gzip,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from c1_hold_timeline import score,Stream,load_messages
from slow_motion_attribution import archive_case,rows
from run_round8_regression import STUDY,load,save

LABELS=('01_goal','02_monitor_braking','03_executing_slow','04_handoff_gap',
 '05_execution_veto','06_signing_veto_or_review','07_scp','08_request_or_named_block',
 '09_ready_without_request','10_no_route','11_stale_map','12_unattributed')


def classify(tick,reference,planner,commit):
    """Passive mapping of recorded, fresh native facts in execution precedence."""
    detail=tick['reason'];cause=tick['cause']
    if planner and int(planner.get('goal_stop_sample_ros_ns','0'))>0:return LABELS[0],'native_goal_stop_latch'
    if cause=='monitor_braking':return LABELS[1],detail
    if tick['held']=='False':
        if reference is not None and reference<=.01:return LABELS[2],'reference_speed_le_0.01rad_s'
        if reference is not None:return LABELS[2],'executing_tracking_lag_reference_gt_0.01rad_s'
        return LABELS[11],'executing_reference_missing'
    if cause=='tracker_receipt':return LABELS[3],detail
    if commit and commit.get('execution_audit_blocked')=='1':return LABELS[4],commit.get('execution_audit_reason','unspecified')
    if cause in ('gcdf_review','vbc_review'):return LABELS[5],cause+'/'+detail
    if cause=='map_snapshot':return LABELS[10],detail
    if cause=='solving':return LABELS[6],'active_calculation/'+detail
    if planner and planner.get('running')=='0' and planner.get('status'):
        status=planner['status']
        if status not in ('solved','success'):return LABELS[6],status
    if cause=='ready_without_request':return LABELS[8],detail
    if cause in ('named_state','same_shape'):return LABELS[7],detail
    if cause=='other' and detail.startswith(('accepted_request_queued/','candidate_in_admission/')):return LABELS[7],detail
    return LABELS[11],detail or 'missing_native_evidence'


def ledger(root,tag):
    out=root/STUDY/'612_round14'
    stages=[out/name for name in ('c','g','h') if (out/name/'timing'/tag/'task_clock.json').exists()]
    if len(stages)!=1:raise ValueError('A single native task clock is required for '+tag)
    score(root,stages[0],out/'hold',tag)
    source=out/'hold'/tag
    with gzip.open(source/'ticks.csv.gz','rt') as f:ticks=list(csv.DictReader(f))
    _,archive,_=archive_case(root,tag)
    with ZipFile(archive) as z:
        planner=Stream(load_messages(z,'local_planner_summary'));commit=Stream(load_messages(z,'commit_summary'))
        references=Stream((int(r['field.header.stamp']),max(abs(float(r['field.velocity'+str(j)])) for j in range(7))) for r in rows(z,'low_level_reference_state'))
    sums=Counter();subs=Counter();result=[]
    for row in ticks:
        speed=row['peak_measured_rad_s']
        if speed in ('','None') or float(speed)>.01:continue
        t=int(row['measurement_ros_ns']);p=planner.at(t,age=250_000_000);c=commit.at(t,age=250_000_000)
        label,detail=classify(row,references.at(t),p,c)
        dt=(int(row['end_ros_ns'])-int(row['start_ros_ns']))/1e9;sums[label]+=dt;subs[(label,detail)]+=dt
        result.append(dict(row,ledger_cause=label,ledger_detail=detail))
    total=sum((int(row['end_ros_ns'])-int(row['start_ros_ns']))/1e9 for row in ticks
        if row['peak_measured_rad_s'] not in ('','None') and float(row['peak_measured_rad_s'])<=.01)
    unknown=sums[LABELS[11]]
    report=dict(tag=tag,near_static_s=total,exclusive_s={x:sums[x] for x in LABELS},
        subconditions=[dict(cause=a,detail=b,seconds=s) for (a,b),s in subs.most_common()],
        unattributed_s=unknown,sum_error_s=abs(total-sum(sums.values())),
        complete_semantics=False,numeric_gate_pass=unknown<=1. and abs(total-sum(sums.values()))<=.1,
        numeric_coverage=1-unknown/total if total else 1,
        schema_extensions={'06':'includes in-flight signing review, rather than vetoes only',
            '07':'includes active computation, rather than failed solves only',
            '08':'includes positively recorded named waits and queued requests'},
        approximations=['Category 07 includes positively recorded active SCP/local CDF computation as well as failures; the supplied taxonomy lacks an active-calculation class.',
            'Native goal-stop latch is used; an earlier uncaptured entry into goal tolerance is not inferred.',
            'Category 03 includes measured near-static execution with either low reference speed or tracking lag, as separately identified subconditions.',
            'Admission in-flight waits are separate subconditions of category 06/08; missing route availability is not assumed to be an empty route.',
            'No-route availability requires explicit route ownership across idle periods; current route event records alone do not establish that lifetime.'])
    dest=out/'ledger'/tag;dest.mkdir(exist_ok=True,parents=True)
    with gzip.open(dest/'ticks.csv.gz','wt') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    save(dest/'summary.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();print(json.dumps(ledger(a.workspace,a.tag)),flush=True)
