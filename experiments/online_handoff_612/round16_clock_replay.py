"""Replay recorded future-evidence comparisons against their measured ROS-clock trace."""
import argparse,json,bisect
from pathlib import Path
from zipfile import ZipFile
from slow_motion_attribution import messages
from round16_evidence import archive,output,metric
from round11_dual_clock import ClockPairs
from run_round8_regression import load,save,STUDY


def run(root):
    events=[]
    for tag in ('c624m1plus014e1retry1','c624hempty014e3','c625m1s014e1','c625smore014e1'):
        m,folder=metric(root,tag);clock=ClockPairs.load(folder.parents[1]/'timing'/tag/'clock_pairs.csv')
        with ZipFile(archive(root,tag)) as z:
            for at,v in messages(z,'execution_vbc_summary'):
                if v.get('native_state_subcondition') not in ('joint_state_future','grid_future'):continue
                events.append(dict(tag=tag,kind='execution_audit',condition=v['native_state_subcondition'],
                     before_ns=int(v['native_state_check_ns']),joint_ns=int(v['native_joint_stamp_ns']),grid_ns=int(v['native_grid_stamp_ns'])))
            if tag=='c625smore014e1':
                for at,v in messages(z,'verification_outcome'):
                    raw=v.get('wrist_evidence')
                    if not raw:continue
                    evidence=json.loads(raw)
                    if evidence.get('measured_age_s',0)<0:
                        events.append(dict(tag=tag,kind='measured_wrist',condition='joint_state_future',
                            before_ns=evidence['check_ros_ns'],joint_ns=evidence['measured_stamp_ns'],grid_ns=0))
                    if evidence.get('snapshot_age_s',0)<0:
                        events.append(dict(tag=tag,kind='wrist_snapshot',condition='grid_future',
                            before_ns=evidence['snapshot_check_ros_ns'],joint_ns=0,grid_ns=evidence['snapshot_stamp_ns']))
        for e in [x for x in events if x['tag']==tag]:
            required=max(e['joint_ns'],e['grid_ns']);i=bisect.bisect_left(clock.ros,required)
            if i>=len(clock.ros):e.update(passed=False,reason='missing_following_clock');continue
            after=clock.ros[i]
            elapsed=(clock.wall_ns(after)[0]-clock.wall_ns(e['before_ns'])[0])/1e9
            joint_age=(after-e['joint_ns'])/1e9 if e['joint_ns'] else None
            grid_age=(after-e['grid_ns'])/1e9 if e['grid_ns'] else None
            e.update(source_lead_ms=(required-e['before_ns'])/1e6,after_ns=after,wall_wait_bound_s=elapsed,
                     joint_age_after_s=joint_age,grid_age_after_s=grid_age,
                     passed=0<=elapsed<=.020 and (joint_age is None or 0<=joint_age<=.05 if e['kind']=='execution_audit' else joint_age is None or 0<=joint_age<=.1)
                            and (grid_age is None or 0<=grid_age<=.1))
    result=dict(events=events,passed=all(e['passed'] for e in events),
       cause='Gazebo JointState/map ROS-source stamps precede per-process /clock delivery; wrist also compared a newly read state against a clock captured before the state snapshot.',
       fix='Coherent q/dq/stamp snapshot followed by comparison clock; at most20wall ms await ROS catch-up. All original age thresholds remain unchanged; paused/rewound clocks still reject.',
       scope='Recorded comparison timestamps and bracketing clock receipts, not a replay of the entire historical planner process. Each check is still required to pass geometry and all other gates.')
    save(output(root)/'f3/replay.json',result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();run(a.workspace)
