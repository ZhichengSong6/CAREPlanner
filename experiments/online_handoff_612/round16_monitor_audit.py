"""Join negative execution audits to actual owned stops, without inventing queued motion."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from round16_evidence import metric,output
from run_round8_regression import STUDY,load,save
from score_hard_floor import nearest_unknown
from compute_fixed_mount_mask import RobotGeometry
from brake_start_trials import kinematics

W=Path(__file__).resolve().parents[2]

def run(root):
    base=root/STUDY;source=load(base/'612_round15/s3/summary.json');mon=load(base/'612_round15/mf/summary.json')
    events={w['tag']:w['events'] for w in mon['windows']};g=RobotGeometry(W/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');links,lever=kinematics(g);lev=np.array([lever[l] for l in links]);rows=[]
    for row in source['rows']:
        if row['category']!='predicted_below_h':continue
        tag=row['tag'];dest=output(root)/'f6/audit_stops'/(tag+'_'+str(row['ros_ns'])+'.json')
        if dest.exists():rows.append(load(dest));continue
        result=dict(tag=tag,audit=row['audit'],rejected_ns=row['ros_ns'],owners=row['execution_owners'],active=row['audited_owner_active_at_rejection'])
        matching=[e for e in events.get(tag,[]) if e['original']['native'].get('execution_stamp_ns') in row['execution_owners']]
        if not row['audited_owner_active_at_rejection']:
            result.update(status='not_measurable_for_queued_owner',reason='A queued/replaced path has no actual future stop sweep; an executed different owner is not a substitute')
        elif not matching:
            result.update(status='missing_owner_stop',reason='No token-matched complete monitor stop retained')
        else:
            event=min(matching,key=lambda e:abs(e['original']['native'].get('decision_ros_ns',0)-row['ros_ns']));native=event['original']['native'];geo=row['geometry']
            begin=int(geo.get('native_joint_stamp_ns',row['ros_ns']));end=event['original']['end_ns'];stamp=int(geo.get('native_grid_stamp_ns',geo['map_stamp_ns']))
            _,folder=metric(root,tag);p=np.load(folder/(tag+'_physical.npz'));maps=np.load(base/'612_round15/cache'/(tag+'_grids.npz'));ids=np.flatnonzero(maps['stamps']==stamp)
            use=(p['t_ns']>=begin)&(p['t_ns']<=end)
            if not len(ids) or not use.any() or end<begin:
                result.update(status='missing_exact_interval_or_map',source_ns=begin,end_ns=end,map_stamp_ns=stamp)
            else:
                q=p['q'][use];d,_=nearest_unknown(g,links,q,maps['states'][ids[-1]:ids[-1]+1],np.zeros(len(q),int));lower=float(d.min())
                if len(q)>1:lower=float(np.min(np.minimum(d[:-1],d[1:])-(abs(np.diff(q,axis=0))@lev.T)*.5))
                result.update(status='measured_owned_stop',source_ns=begin,end_ns=end,map_stamp_ns=stamp,
                    samples=len(q),sampled_min_m=float(d.min()),continuous_interval_lower_m=lower,actual_at_least_h=lower>=.005,
                    scope='Frozen exact execution-audit map; measured owned source-to-stop trajectory, conservative interval displacement bound; no counterfactual unbraked continuation')
        save(dest,result);rows.append(result)
    unavailable=[dict(tag=w['tag'],reason=e['reason'],decision_ns=e['original']['native'].get('decision_ros_ns'),
        action='retain_original_stop_result',original_stop_requested=True) for w in mon['windows'] for e in w['events'] if not e.get('hypothetical_model')]
    result=dict(audit_negatives=len(rows),status_counts=dict(Counter(r['status'] for r in rows)),
        actual_at_least_h=sum(r.get('actual_at_least_h',False) for r in rows),rows=rows,
        fallback_inputs=unavailable,fallback_reason_counts=dict(Counter(r['reason'] for r in unavailable)),
        production_fallback_implemented=False,shared_execution_audit_model_replaced=False,
        decision='F6 remains disabled: offline injections do not establish an implemented production fallback and complete queued execution-audit coverage')
    save(output(root)/'f6/audit_summary.json',result);print(result['status_counts'],result['actual_at_least_h'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
