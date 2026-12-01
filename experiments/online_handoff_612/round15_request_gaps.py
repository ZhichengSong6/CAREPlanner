"""Attribute each historical ready-without-request interval from the real invariant topic."""
import argparse,csv,gzip,re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from audit_mount_envelope import open_bag
from c1_hold_timeline import Stream
from run_round8_regression import STUDY,load,save

BASE='/care_planner/local_planner/'


def tokens(text):return dict(re.findall(r'(\w+)=([^ ]+)',text))


def reason(v):
    if not v:return 'missing_invariant_record'
    for field,expected in [('actuator_ready','True'),('signed_after_brake','False'),('outside_goal','True')]:
        if v.get(field)!=expected:return field+'='+str(v.get(field))
    if v.get('processing')=='True':return 'processing=True/admission_or_planner'
    if v.get('eligible')!='True':return 'eligible='+str(v.get('eligible'))
    return 'eligible_no_processing; event='+str(v.get('event'))


def analyze(root):
    out=root/STUDY/'612_round15/q2r';all_windows=[]
    for n in (1,2,3):
        tag='c624hempty014e'+str(n);folder=root/STUDY/'612_round14/ledger'/tag
        with gzip.open(folder/'ticks.csv.gz','rt') as f:ticks=[x for x in csv.DictReader(f) if x['ledger_cause'].startswith('09')]
        rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'));events=[];states=[]
        with ZipFile(archive) as z:
            with open_bag(z.read('run/geometry_observations.bag')) as bag:
                for topic,m,t in bag.read_messages(topics=[BASE+'request_invariant',BASE+'request_invariant_state']):
                    row=tokens(m.data);stamp=int(row.get('ros_ns',t.to_nsec()))
                    (events if topic.endswith('/request_invariant') else states).append((stamp,row))
        gates=Stream(events);native=Stream(states);groups=[]
        for row in ticks:
            start=int(row['start_ros_ns']);end=int(row['end_ros_ns'])
            if not groups or groups[-1][-1]['end_ros_ns']!=row['start_ros_ns']:groups.append([])
            groups[-1].append(row)
        receipts=[]
        for path in (rt/'outputs/cdf_model_ab'/(tag+'_ros_logs')).glob('*/rosout.log*'):
            if path.parent.name=='latest':continue
            for line in path.open(errors='replace'):
                if '[REQUEST_INVARIANT_RECEIPT]' in line:
                    item=tokens(line.split('[REQUEST_INVARIANT_RECEIPT]',1)[1]);receipts.append(item)
        intervals=[];totals=Counter()
        for group in groups:
            counts=Counter();snapshots=[]
            for tick in group:
                at=int(tick['measurement_ros_ns']);v=gates.at(at,age=250_000_000);s=native.at(at,age=250_000_000)
                label=reason(v);dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9;counts[label]+=dt;totals[label]+=dt
                snapshots.append(dict(ros_ns=at,invariant=v,planner_request_state=s))
            lo=int(group[0]['start_ros_ns']);hi=int(group[-1]['end_ros_ns'])
            own=[r for r in receipts if lo<=int(r['received_ns'])<=hi]
            intervals.append(dict(start_ros_ns=lo,end_ros_ns=hi,duration_s=(hi-lo)/1e9,
                reasons_s=dict(counts),receipts=own,snapshots=snapshots))
        result=dict(tag=tag,intervals=intervals,total_s=sum(totals.values()),reason_seconds=dict(totals),
            invariant_records=len(events),planner_state_records=len(states),
            scope='Original native bag topics, not missing CSV exports; gate values are retained rather than inferred')
        save(out/(tag+'.json'),result);all_windows.append(result)
        print(tag,'intervals',len(intervals),'seconds',result['total_s'],'reasons',dict(totals),flush=True)
    save(out/'summary.json',dict(windows=all_windows));return all_windows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
