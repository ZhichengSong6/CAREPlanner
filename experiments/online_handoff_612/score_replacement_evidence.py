"""Join replacement returns to published tokens, native raw identities, final approval and measured ToF."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from attribute_envelope_evidence import ros_fields


def stamp_rows(archive,name):
    with archive.open("run/"+name+".csv") as stream:
        return {int(line.split(b",",3)[2]) for line in stream if line[:1].isdigit()}


def raw_publications(trial,tag):
    folder=trial/"baseline/fixed/runtime/outputs/cdf_model_ab"/(tag+"_ros_logs")
    rows={}
    logs={p.resolve() for p in folder.glob("*/rosout.log*") if p.parent.name!="latest"}
    frozen=trial/"native_tracker_events.log"
    if frozen.is_file():logs.add(frozen)
    for path in sorted(logs):
        with path.open(errors="replace") as stream:
            for line in stream:
                if "[REPLACEMENT_DIRECTION_RAW]" not in line:
                    continue
                t, _, text = line.partition(" ")
                try:ns=round(float(t)*1e9)
                except ValueError:continue
                fields=dict(p.split("=",1) for p in text.split("[REPLACEMENT_DIRECTION_RAW]",1)[1].split() if "=" in p)
                raw=int(fields["raw_candidate_stamp_ns"])
                key=(fields["observation_token"], fields["candidate_observation_token"],int(fields["mode_epoch"]),int(fields["plan_seq"]))
                if raw in rows and rows[raw]["identity"]!=key:
                    raise ValueError("Native source reused a raw stamp with different ownership")
                rows[raw]=dict(ros_ns=ns,identity=key)
    return rows


def active_tenure(trace, terminal, end_ns):
    token=terminal["new_token"]
    points=terminal.get("application_points",terminal["points"])
    expected=np.asarray(terminal['selected_joint_candidate'])
    selected=terminal['selected_sensor_id']
    candidates=[]
    for i,d in enumerate(trace):
        f=d["fields"]
        if d["stage"]=="scheduled" and f["observation_token"]==token and d["monotonic_s"]<=terminal["monotonic_s"] and (
            d["monotonic_s"]>=terminal["generation_started_wall"] and f.get("sensor")==selected and
            f.get("obligation_id")==terminal.get("obligation_id") and np.array_equal(f["q_vis"],expected)):
            candidates.append(i)
    if len(candidates)!=1 or token==terminal['old_token']:
        return None
    start=candidates[0]
    for d in trace[start+1:]:
        f=d['fields']
        if (d['stage']=='scheduled' and f.get('observation_token')!=token or
            d['stage']=='acquisition_published' and f.get('active_observation_token')!=token):
            end_ns=min(end_ns,round(d['ros_s']*1e9));break
    return round(trace[start]['ros_s']*1e9),end_ns,points


def eligible_commits(applied,life,raws,candidates,audits,issued,verdicts):
    token=applied['new_token'];start,end,_=life;epoch=int(applied['mode_epoch'])
    matching={raw: item for raw,item in raws.items()
              if start<=item['ros_ns']<end and item['identity'][:3]==(token,token,epoch) and raw in candidates}
    safe=[];rejected=[]
    for receipt,v in verdicts:
        raw=int(v['raw_candidate_stamp_ns'])
        if raw not in matching or not start<=receipt<end:continue
        exec_id=int(v['execution_stamp_ns']);audit=int(v['audited_trajectory_stamp_ns'])
        if v['result']=='safe' and v['committed']=='1' and exec_id in issued and audit in audits:
            safe.append(dict(raw_stamp_ns=raw,audited_stamp_ns=audit,execution_stamp_ns=exec_id,
                verdict_ros_ns=receipt,plan_seq=matching[raw]['identity'][3],mode_epoch=epoch))
        elif v['committed']=='0':
            rejected.append(dict(raw_stamp_ns=raw,result=v['result'],reason=v.get('failed_gate') or v.get('reason') or v['result']))
    return safe,rejected,sorted(matching)


def grid_index(point):
    return tuple(np.floor((np.asarray(point)-[-.95,-.95,0.])/.05+.5).astype(int).tolist())


def ray_match(row, region):
    x,y,z,ox,oy,oz,hit,head=row
    if not hit or not 0<=head<8:return None
    origin=np.asarray((ox,oy,oz));end=np.asarray((x,y,z));delta=end-origin;dist=np.linalg.norm(delta)
    if not np.isfinite(dist) or not .05<=dist<=1.5:return None
    cell=grid_index(end)
    if cell in region:return int(head),cell,"hit_endpoint"
    for along in np.arange(0,dist-.025,.025):
        cell=grid_index(origin+delta*(along/dist))
        if cell in region:return int(head),cell,"free_traverse_from_measured_hit"
    return None


def actual_echoes(archive,trial,requests):
    from audit_mount_envelope import open_bag
    from sensor_msgs.point_cloud2 import read_points
    tokens=[r for r in requests if r.get("commits")]
    if not tokens:return
    links={}
    rt=trial/"baseline/fixed/runtime"
    for p in rt.glob("logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl"):
        with p.open() as stream:
            for d in map(json.loads,stream):
                if d.get('status')=='published':
                    links[(int(d['input_stamp_ns']),d['output_sha256'])]=d['input_sha256']
    with open_bag(archive.read('run/geometry_observations.bag')) as bag:
        provenance=set()
        for _,m,_ in bag.read_messages(topics=['/care_planner/perception/tof_ray_observations/source_provenance']):
            source=json.loads(m.data)
            provenance.add((int(source['fused_stamp_sec'])*10**9+int(source['fused_stamp_nsec']),source['ray_data_sha256']))
        for _,msg,receipt in bag.read_messages(topics=['/care_planner/perception/valid_interval_tof_rays']):
            stamp=msg.header.stamp.to_nsec();available=max(stamp,receipt.to_nsec())
            active=[r for r in tokens if not r.get('echo') and r['first_execution_sample_ns'] is not None and
                    r['first_execution_sample_ns']<=stamp<=available<r['valid_until_ros_ns']]
            if not active:continue
            packet=hashlib.sha256(msg.data).hexdigest()
            original=links.get((stamp,packet),packet)
            if (stamp,original) not in provenance:
                for r in active:r['unverified_tof_packets']+=1
                continue
            for r in active:
                r['verified_tof_packets']+=1
                region=set(map(grid_index,r['blocked_points']))
                for row in read_points(msg,field_names=('x','y','z','origin_x','origin_y','origin_z','hit','sensor_id')):
                    matched=ray_match(row,region)
                    if matched:
                        sensor,cell,semantics=matched
                        r['echo']=dict(source_stamp_ns=stamp,available_ns=available,
                            source_sha256=original,packet_sha256=packet,grid_cell=cell,
                            sensor=sensor,selected_sensor_match=sensor==r['selected_sensor_id'],kind=semantics)
                        r['final']='blocked_region_echo'
                        break


def score(trial):
    tag=trial.name
    rec=json.loads((trial/'baseline/runs'/(tag+'.json')).read_text())
    win=rec['result']['benchmark_window'];runtime=trial/'baseline/fixed/runtime'
    trace=[json.loads(l) for l in (runtime/'outputs/cdf_model_ab'/(tag+'_observation.jsonl')).open()]
    paths=next(runtime.glob('*RESULT*.zip'))
    if hashlib.sha256(paths.read_bytes()).hexdigest()!=rec['result']['archive_sha256']:
        raise ValueError("Archive and runtime receipt mismatch")
    raws=raw_publications(trial,tag)
    with ZipFile(paths) as z:
        filename='run/projector_traces/candidate_replacement.jsonl'
        events=list(map(json.loads,z.open(filename))) if filename in z.namelist() else []
        stages=defaultdict(list);data={}
        for event in events:
            if not win['start_monotonic_s']<=event['monotonic_s']<=win['end_monotonic_s']:continue
            if event['event'] in ('joint_candidate_built','geometry_passed'):
                stages[event['request_id']].append(event['event'])
            if ('proposal_return_fields' in event or event['event']=='contract_error') and 'grant' in event:
                key=event['request_id']
                if key in data:raise ValueError("Duplicate terminal for one replacement grant")
                data[key]=event
        candidates=stamp_rows(z,'raw_candidate_trajectory');audits=stamp_rows(z,'audited_candidate_trajectory')
        issued=stamp_rows(z,'committed_trajectory');verdicts=list(ros_fields(z,'verification_outcome'))
        active_ticks=defaultdict(list)
        for _,f in ros_fields(z,'tracker_summary'):
            if f['source']=='active_trajectory' and float(f['phase_s'])>0:
                active_ticks[int(f['execution_stamp_ns'])].append(int(f['sample_ros_ns']))
        rows=[]
        for key,event in data.items():
            stage=event['event'];previous=stages[key]
            if previous.count('joint_candidate_built')>1 or previous.count('geometry_passed')>1:
                raise ValueError('Duplicate stage in one request')
            row=dict(tag=tag,request_id=key,joint_candidate_built='joint_candidate_built' in previous,
                geometry_passed='geometry_passed' in previous,commits=[],echo=None,final=stage,
                contract_error_field=event.get('contract_error_field'),selected_sensor_id=event.get('selected_sensor_id'),
                old_token=event.get('old_token'),new_token=event.get('new_token'),mode_epoch=event.get('mode_epoch'),
                query_stamp_ns=event.get('query_stamp_ns'),application_geometry=event.get('application_geometry'),
                verified_tof_packets=0,unverified_tof_packets=0,first_execution_sample_ns=None)
            rows.append(row)
            if stage!='applied_requires_existing_gates':continue
            tenure=active_tenure(trace,event,win['end_ros_ns'])
            if not tenure:
                row['final']='unbound_published_token';continue
            valid_at,valid_until,points=tenure
            safe,rejected,raw_ids=eligible_commits(event,tenure,raws,candidates,audits,issued,verdicts)
            row.update(commits=safe,planner_rejections=rejected,raw_candidate_stamps_ns=raw_ids,
                       valid_from_ros_ns=valid_at,valid_until_ros_ns=valid_until,blocked_points=points)
            motion=[t for c in safe for t in active_ticks[c['execution_stamp_ns']] if max(valid_at,c['verdict_ros_ns'])<=t<valid_until]
            row['first_execution_sample_ns']=min(motion,default=None)
            row['final']=('committed' if safe else 'planner_rejected:'+rejected[-1]['reason'] if rejected else 'geometry_passed')
        actual_echoes(z,trial,rows)
    totals=dict(returns=len(rows),contract_error=sum(r['final']=='contract_error' for r in rows),
                joint_candidate_built=sum(r['joint_candidate_built'] for r in rows),geometry_passed=sum(r['geometry_passed'] for r in rows),
                committed=sum(bool(r['commits']) for r in rows),blocked_region_echo=sum(bool(r['echo']) for r in rows))
    return dict(tag=tag,counts=totals,final_counts=dict(Counter(r['final'] for r in rows)),requests=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('trials',type=Path,nargs='+');a=p.parse_args();windows=[score(t.resolve()) for t in a.trials]
    total=Counter()
    for w in windows:total.update(w['counts'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(counts=dict(total),windows=windows),indent=2,allow_nan=False)+'\n')
    print(dict(total))
