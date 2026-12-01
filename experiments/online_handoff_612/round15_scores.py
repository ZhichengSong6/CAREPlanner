"""Preserve complete diagnostic windows, physical audits, and conserving ledgers."""
import argparse,csv,gzip,shutil,os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from c1_hold_timeline import score as hold,Stream,load_messages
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


def all_scores(root,series):
    os.environ['CARE_DIAGNOSTIC_SCORE_UNRESOLVED']='true'
    out=root/STUDY/'612_round15';folder=out/series
    mask=out/'b/phase_e_fixed_mount_voxels.json'
    if not mask.exists():mask.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(root/STUDY/'612_round13/frozen_mount_voxels.json',mask)
    for path in sorted((folder/'attempts').glob('*.json')):
        matches=[r for r in load(path) if r.get('armed') and r.get('archive_sha256') and r.get('native_locked_prior_cells')==[1227]]
        if len(matches)>1:raise ValueError('Choose a single complete diagnostic attempt explicitly')
        for entry in matches:
            tag=entry['tag'];dest=folder/'metrics'/tag/'metrics.json'
            if not dest.exists() and not (dest.parent/'missing_geometry.json').exists():
                try:score(root,folder,entry,allow_diagnostic=True)
                except ValueError as error:
                    if str(error)!='Missing native maps or physical joint samples':raise
                    save(dest.parent/'missing_geometry.json',dict(tag=tag,reason=str(error),
                        scope='The restored map process did not publish tracking grids. No historical geometry minimum is invented.'))
            if not dest.exists() and not (dest.parent/'partial_liveness.json').exists():
                from audit_final_failure_recovery import score as liveness
                from round11_review_metrics import receipt_delays_and_conditions
                rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
                clock=load(folder/'timing'/tag/'task_clock.json');live=liveness(root,dest.parent,tag,dest.parent/'liveness')
                delays,conditions=receipt_delays_and_conditions(archive,live,clock,rt,tag)
                save(dest.parent/'partial_liveness.json',dict(tag=tag,clock=clock,L1_L2=live,L2_simulation=delays,S7=conditions,
                    missing_geometry=True,scope='Independent liveness calculation only. This file is not a completed geometry or safety score.'))
            book=out/'ledger'/tag/'summary.json'
            if not book.exists():ledger(root,folder,entry)
            print(tag,'scored',load(book)['near_static_s'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--series',default='x');a=p.parse_args();all_scores(a.workspace,a.series)
