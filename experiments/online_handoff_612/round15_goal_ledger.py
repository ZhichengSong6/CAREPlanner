"""Classify goal holds from measured FK, independently of planner stop latches."""
import argparse,csv,gzip,shutil
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
import numpy as np
from scipy.spatial.transform import Rotation
from compute_fixed_mount_mask import RobotGeometry
from unknown_distance_tracking import endpoint_transform
from slow_motion_attribution import rows
from run_round8_regression import STUDY,load,save


def inside_goal(position_error,rotation_error,position_tolerance,rotation_tolerance):
    return (position_error<=position_tolerance)&(rotation_error<=rotation_tolerance)


def analyze(root):
    out=root/STUDY/'612_round15';reports=[]
    for folder in sorted((out/'ledger').iterdir()):
        if not (folder/'summary.json').exists():continue
        summary=load(folder/'summary.json');tag=summary['tag']
        if summary.get('pose_goal_schema')==1:reports.append(summary);continue
        rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
        geometry=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
        with ZipFile(archive) as z:
            limits=__import__('json').loads(z.read('run/goal_stop_status.json'))
            js=list(rows(z,'joint_states'));targets=list(rows(z,'ee_target_pose'))
        source_t=np.array([int(r['field.header.stamp']) for r in js],np.int64)
        source_q=np.array([[float(r['field.position'+str(k)]) for k in range(7)] for r in js]);order=np.argsort(source_t);source_t,source_q=source_t[order],source_q[order]
        if any([r['field.name'+str(k)] for k in range(7)]!=geometry.joints for r in js):raise ValueError('Measured FK joint ordering differs')
        tt=np.array([int(r['field.header.stamp']) for r in targets],np.int64);order=np.argsort(tt);tt=tt[order];targets=[targets[i] for i in order]
        if any(r['field.header.frame_id'].lstrip('/')!='base_link' for r in targets):raise ValueError('Unregistered task target frame')
        with gzip.open(folder/'ticks.csv.gz','rt') as f:ticks=list(csv.DictReader(f))
        at=np.array([int(t['measurement_ros_ns']) for t in ticks],np.int64);q=np.array([np.interp(at,source_t,source_q[:,j]) for j in range(7)]).T
        wrist,extrinsic,_=endpoint_transform(geometry);poses=geometry.poses([wrist],q)[wrist]@extrinsic
        ix=np.searchsorted(tt,at,side='right')-1;valid=(ix>=0)&(at>=source_t[0])&(at<=source_t[-1]);ix=np.maximum(ix,0)
        xyz=np.array([[float(r['field.pose.position.'+k]) for k in 'xyz'] for r in targets]);quat=Rotation.from_quat([[float(r['field.pose.orientation.'+k]) for k in 'xyzw'] for r in targets])
        distance=np.linalg.norm(poses[:,:3,3]-xyz[ix],axis=1);angle=(quat[ix].inv()*Rotation.from_matrix(poses[:,:3,:3])).magnitude()
        inside=valid&inside_goal(distance,angle,limits['position_tolerance_m'],limits['orientation_tolerance_rad'])
        changed=Counter();sums=Counter();subs=Counter();old_outside=0
        for n,tick in enumerate(ticks):
            dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9
            if inside[n] and tick['ledger_cause']!='01_goal':
                changed[tick['ledger_cause']]+=dt;tick.update(ledger_cause='01_goal',ledger_phase='',ledger_detail='measured_task_pose_inside_tolerance')
            elif tick['ledger_cause']=='01_goal' and valid[n] and not inside[n]:old_outside+=1
            sums[tick['ledger_cause']]+=dt;subs[(tick['ledger_cause'],tick['ledger_phase'],tick['ledger_detail'])]+=dt
        if old_outside:raise ValueError('Old goal latch needs a full negative reclassification: '+tag)
        for name in ('summary.json','ticks.csv.gz'):
            backup=folder/(name.replace('.json','_pre_pose_goal.json').replace('.csv.gz','_pre_pose_goal.csv.gz'))
            if not backup.exists():shutil.copy2(folder/name,backup)
        summary.update(pose_goal_schema=1,goal_reclassified_from_s=dict(changed),goal_tolerances=dict(position_m=limits['position_tolerance_m'],orientation_rad=limits['orientation_tolerance_rad']),
            exclusive_s={k:sums[k] for k in summary['exclusive_s']},subconditions=[dict(cause=c,phase=s,detail=d,seconds=v) for (c,s,d),v in subs.most_common()],
            unattributed_s=sums['12_unattributed'],sum_error_s=abs(summary['near_static_s']-sum(sums.values())),
            goal_pose_scope='Actual recorded measured joints interpolated at the ledger sample, exact URDF FK and contemporaneous task target; tolerances from native goal_stop_status. No success latch is required.')
        summary['approximations']=['Goal membership uses measured FK and the native position/orientation tolerances; sampled joint interpolation is explicit.',
            '02 uses STOPPING as a proxy and can include planned braking; it is not the native monitor event counter.',
            '03 separately retains low reference speed and tracking lag; active limiting constraints were not recorded.',
            '06/07 include in-flight work as authorized; frozen missing native ownership is explicitly unavailable.',
            'No route availability or limiting constraint is inferred from silence.']
        summary['numeric_gate_pass']=summary['unattributed_s']<=1 and summary['sum_error_s']<=.1
        with gzip.open(folder/'ticks.csv.gz','wt') as f:
            writer=csv.DictWriter(f,fieldnames=list(ticks[0]));writer.writeheader();writer.writerows(ticks)
        save(folder/'summary.json',summary);reports.append(summary);print(tag,'goal reassigned',dict(changed),flush=True)
    save(out/'ledger/pose_goal_update.json',dict(windows=[dict(tag=x['tag'],changed_s=x.get('goal_reclassified_from_s',{})) for x in reports]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
