"""Compare empirical s with the same material points in recorded actual stops."""
import argparse, os
from pathlib import Path
import numpy as np
from round16_evidence import output,runtime,metric
from run_round8_regression import STUDY,load,save,digest
from compute_fixed_mount_mask import RobotGeometry
from calibrate_tracking_envelope import primitive_samples,displacements
from unified_margin import UnifiedMargin,JOINTS,UnsupportedSpeed


def analyze(root):
    source=root/STUDY/'612_round15/mf/summary.json';mf=load(source)
    calibration=Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file'])
    raw=load(calibration);records=[]
    for window in mf['windows']:
        usable=[e for e in window['events'] if e.get('hypothetical_model')]
        if not usable:continue
        tag=window['tag'];_,folder=metric(root,tag);physical=np.load(folder/(tag+'_physical.npz'))
        robot=RobotGeometry(runtime(root,tag)/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
        table=UnifiedMargin.load(calibration,robot.path,JOINTS)
        links=list(table.rows);points={l:[primitive_samples(p) for p in robot.geometry_by_link[l]] for l in links}
        for event in usable:
            original=event['original'];native=original['native'];q=np.array(native['used_q']);dq=np.array(native['used_dq'])
            stamp=native['joint_stamp_ns'];end=original['end_ns']
            use=(physical['t_ns']>=stamp)&(physical['t_ns']<=end)
            if not use.any():raise ValueError('No measured stop poses')
            measured=robot.poses(links,physical['q'][use]);initial=robot.poses(links,q)
            data=[]
            for l in links:
                low,upper=displacements(np.broadcast_to(initial[l],measured[l].shape),measured[l],points[l])
                speed=float(np.abs(dq)@np.array(table.rows[l][0]))
                try:r=table.at_speed(l,speed)
                except UnsupportedSpeed:raise ValueError('Recorded supported stop outside deployed table')
                data.append(dict(link=l,material_speed_mps=speed,stop_displacement_lower_m=float(low.max()),
                    stop_displacement_upper_m=float(upper.max()),e_m=r.e_m,s_m=r.s_m,
                    measured_over_s=float(upper.max()/r.s_m) if r.s_m else None))
            records.append(dict(tag=tag,decision_ns=native.get('decision_ros_ns'),joint_source_ns=stamp,
                end_ns=end,per_link=data,state_to_decision_s=(native['decision_ros_ns']-stamp)/1e9,
                configured_acceleration_rad_s2=event['hypothetical_model']['acceleration_rad_s2'],
                scope='Recorded header-time poses; whole rigid-surface displacement upper bound; not1ms physics reconstruction'))
    summary={}
    for l in raw['links']:
        ratios=[x['measured_over_s'] for r in records for x in r['per_link'] if x['link']==l and x['measured_over_s'] is not None]
        summary[l]=dict(samples=len(ratios),**{'p'+str(p):float(np.percentile(ratios,p)) for p in (50,90)},maximum=float(max(ratios)))
    decomposition=[]
    for l,row in raw['links'].items():
        b=int(np.searchsorted(raw['speed_upper_mps'],.1));decomposition.append(dict(link=l,query_speed_mps=.1,
            bin_upper_mps=raw['speed_upper_mps'][b],s_m=row['s_m'][b],e_m=row['e_m'][b],r_m=row['r_m'][b],
            multiplier=row['multipliers']['s'],raw_training_witness=row['training_maxima']['s'][b],
            tau_s=row['tau_s'][b],
            additive_response_mm=None,additive_braking_mm=None,
            rationale='Empirical trigger-source-to-rest displacement envelope; delay and braking are jointly measured, not independent additive scalar formula terms. Source-age corrections and refits are in the original table; numerical decomposition requires witness physics replay.',
            remaining_segment_time_in_lookup=False))
    result=dict(stops=len(records),records=records,ratios=summary,decomposition=decomposition,
                table_sha256=digest(calibration),source_sha256=digest(source),
                definition='s uses complete material-point displacement from trigger/source to native settlement, binned by conservative lever-weighted speed, monotone closure and calibration/refit coefficients; it is not v*tau+v^2/(2a) online')
    save(output(root)/'sv/summary.json',result)
    print('stops',len(records),'ratios',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args()
    if os.environ.get('CARE_STOP_COMPONENT_AUDIT')!='true':raise RuntimeError('CARE_STOP_COMPONENT_AUDIT defaults off')
    analyze(a.workspace)
