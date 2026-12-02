"""Map-aware classification and offline-only stopping-curve hypothesis checks."""
import argparse,os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from unified_margin import UnifiedMargin,JOINTS
from round15_map_history import history
from slow_motion_attribution import messages
from replay_f3_braking_decision import brake_parameters
from brake_start_trials import kinematics
from compute_fixed_mount_mask import RobotGeometry
from score_hard_floor import nearest_unknown
from slow_motion_solves import trajectories
from signed_path_clearance import center_curve,midpoints_and_bounds
from run_round8_regression import STUDY,load,save
from replay_floor_stops import nominal_stop


def reaction_bound(state_age_s,controller_hz,calibrated_tau_s):
    return state_age_s+max(1./controller_hz,calibrated_tau_s)


def proposed_distance(original_m,stop_lower_m,reference_lower_m,e_max_m,enabled=False):
    if not enabled:return original_m
    return min(stop_lower_m,reference_lower_m)-e_max_m


def analyze(root,round_numbers=(14,15),output_round=15,selected_tags=None):
    out=root/STUDY/('612_round'+str(output_round))/'mf';reports=[]
    calibration=load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file'];enabled=os.getenv('CARE_MONITOR_PREDICTION_FIX')=='true'
    sources=[p for number in round_numbers for p in sorted((root/STUDY/('612_round'+str(number))).glob('*/metrics/*/metrics.json'))]
    if selected_tags is not None:sources=[p for p in sources if p.parent.name in selected_tags]
    for file in sources:
        m=load(file)
        if m.get('S5_native_stop_replay') is None:continue
        tag=m['tag'];rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
        table=UnifiedMargin.load(calibration,rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf',JOINTS)
        physical=np.load(file.parent/(tag+'_physical.npz'));maps=history(root,tag,cache_round=output_round);ts=maps['stamps'];state=maps['states']
        lo=m['clock']['arm_clock_ns'];hi=lo+60_000_000_000;in_window=(ts>=lo)&(ts<=hi)
        regressions=np.zeros(state.shape[1],bool);regression_events=0
        for j in np.flatnonzero(in_window):
            if j:
                back=(state[j-1]==1)&(state[j]==0);regressions|=back;regression_events+=int(back.sum())
        geometry=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
        links,levers=kinematics(geometry);lever=np.array([levers[l] for l in links]);signed={};tracker=[]
        with ZipFile(next(rt.glob('*live_'+tag+'.zip'))) as z:
            acceleration,rate=brake_parameters(z.read('logs/low_level_tracker.log').decode(errors='replace'),JOINTS)
            paths=trajectories(z,'committed_trajectory')
            tracker=[(int(v.get('sample_ros_ns',at)),v) for at,v in messages(z,'tracker_summary')]
            for at,r in messages(z,'verification_outcome'):
                if r.get('committed')=='1' and r.get('execution_stamp_ns','').isdigit():signed[int(r['execution_stamp_ns'])]=(at,r)
        events=[]
        for event in m['S5_native_stop_replay']['events']:
            n=event['native'];when=n.get('decision_ros_ns',n['stamp_ns']);owner=n['execution_stamp_ns'];nominal=event['nominal'];post=event['whole_body_measured_min_m']
            j=int(np.searchsorted(ts,n.get('grid_stamp_ns',when),side='right')-1);cell=None
            if n.get('center_m'):
                from audit_mount_envelope import replay
                xyz=np.rint((np.asarray(n['center_m'])-replay.LO)/replay.RES).astype(int)
                if np.all(xyz>=0) and np.all(xyz<replay.SHAPE):cell=int(np.ravel_multi_index(xyz,replay.SHAPE))
            signature=signed.get(owner);sign_map_ns=None
            if signature:
                text=signature[1].get('map_stamp_ns','')
                sign_map_ns=int(text) if text.isdigit() else None
            k=int(np.searchsorted(ts,sign_map_ns if sign_map_ns else owner,side='right')-1)
            reverted=bool(cell is not None and j>=0 and k>=0 and state[k,cell]==1 and state[j,cell]==0)
            continued=None
            earlier=[(at,t) for at,t in tracker if at<=when and int(t.get('execution_stamp_ns',0))==owner and t.get('source')=='active_trajectory']
            if owner in paths and earlier and j>=0:
                at,t=max(earlier,key=lambda x:x[0]);phase=float(t['phase_s'])+(when-at)/1e9
                path=paths[owner];times=path[:,-1]/1e9;qref=path[:,:7];vref=path[:,7:14]
                curve=center_curve(qref,vref,times);a=int(np.searchsorted(times,phase,side='right')-1)
                if 0<=a<len(times)-1:
                    dt=times[a+1]-times[a];s=(phase-times[a])/dt;delta=qref[a+1]-qref[a]
                    at_q=qref[a]+s*delta+4*s*(1-s)*curve[a]
                    at_v=(delta+4*(1-2*s)*curve[a])/dt
                    qref=np.vstack([at_q,qref[a+1:]]);vref=np.vstack([at_v,vref[a+1:]]);times=np.r_[phase,times[a+1:]]
                    curve=center_curve(qref,vref,times);divisions=max(1,int(np.ceil(np.diff(times).max()/.005)))
                    mid,bounds=midpoints_and_bounds(qref,curve,divisions,lever)
                    ds,_=nearest_unknown(geometry,links,mid,state[j:j+1],np.zeros(len(mid),int))
                    continued=dict(sampled_upper_m=float(ds.min()),lower_m=float((ds-bounds).min()),
                        phase_s=phase,samples=len(mid),maximum_interval_s=.005,
                        scope='Frozen decision map; original signed nodal ramp or selector-compatible linear fallback')
            if nominal and nominal['sampled_upper_m']<.005 or continued and continued['sampled_upper_m']<.005:category=1;reason='independent_stop_or_unbraked_reference_sample_below_h'
            elif reverted:category=2;reason='signed_free_to_decision_unknown'
            elif nominal and (j<0 or n.get('grid_stamp_ns')!=int(ts[j])):category=3;reason='exact_native_map_version_not_recovered'
            elif nominal and nominal['lower_m']>=.005 and post is not None and post>=.005 and continued is not None and event.get('end_reason')=='settled':category=4;reason='scalar_calibrated_sweep_radius_vs_measured_state_brake_curve'
            elif nominal and event.get('end_reason')!='settled':category=7;reason='physical_stop_censored_before_settlement'
            elif nominal and continued is None:category=7;reason='original_reference_not_reconstructable_at_decision'
            else:category=7;reason=n['reason']
            test=None
            if enabled and nominal and len(n.get('used_dq',[]))==7:
                dq=np.asarray(n['used_dq']);q=np.asarray(n['used_q']);acc=np.asarray(acceleration);stamp=n['joint_stamp_ns']
                tau=max(table.at(link,dq).tau_s for link in links)
                reaction=reaction_bound((when-stamp)/1e9,rate,tau)
                revised=nominal_stop(geometry,links,levers,state[j],q,dq,acc,reaction)
                use=(physical['t_ns']>=stamp)&(physical['t_ns']<=event['end_ns']);t=(physical['t_ns'][use]-stamp)/1e9
                stop=abs(dq)/acc;brake=np.minimum(stop,np.maximum(0.,t[:,None]-reaction))
                predicted=q+np.minimum(t,reaction)[:,None]*dq+dq*brake-.5*np.sign(dq)*acc*brake**2
                per_link=[]
                for link,(link_lever,maximum,bins) in table.rows.items():
                    row=table.at(link,dq);error=abs(physical['q'][use]-predicted)@np.asarray(link_lever)
                    per_link.append(dict(link=link,material_displacement_upper_m=float(error.max()) if len(error) else None,e_m=row.e_m,
                        covered=bool(len(error) and error.max()<=row.e_m)))
                lower=proposed_distance(n.get('minimum_m',float('-inf')),revised['lower_m'],continued['lower_m'] if continued else float('inf'),max(v['e_m'] for v in per_link),enabled=True)
                test=dict(proposed_lower_m=lower,actual_min_m=post,per_link=per_link,
                    error_covered=all(v['covered'] for v in per_link),
                    distance_conservative=bool(post is not None and lower<=post),would_trigger=lower<.005,
                    acceleration_rad_s2=acc.tolist(),controller_hz=rate,reaction_s=reaction,calibrated_response_tau_s=tau,revised_sweep=revised,
                    model='measured q/dq; recorded per-joint brake acceleration; source age plus max(control period, calibrated response tau); full-grid interval lower bound minus maximum link e')
            events.append(dict(original=event,category=category,reason=reason,
                signing_map_stamp_ns=sign_map_ns,signing_lookup_fallback=sign_map_ns is None,
                recovered_decision_map_stamp_ns=int(ts[j]) if j>=0 else None,
                hypothetical_model=test,unbraked_reference_continuation=continued))
        record=dict(tag=tag,counts=dict(Counter(str(e['category']) for e in events)),events=events,
            free_to_unknown_unique_cells=int(regressions.sum()),free_to_unknown_events=regression_events)
        reports.append(record);save(out/(tag+'.json'),record);print(tag,record['counts'],flush=True)
    tests=[e['hypothetical_model'] for r in reports for e in r['events'] if e['hypothetical_model']]
    result=dict(windows=reports,total=sum(len(x['events']) for x in reports),model_tests=len(tests),
        material_error_covered=sum(x['error_covered'] for x in tests),distance_conservative=sum(x['distance_conservative'] for x in tests),
        would_trigger=sum(x['would_trigger'] for x in tests),
        needed=[e for w in reports for e in w['events'] if e['category']==1],
        feature_enabled=enabled,scope='Offline hypothesis only. No online monitor change; missing-state stops retain their fail-closed guard and have no hypothetical geometric curve.')
    save(out/'summary.json',result);print({k:v for k,v in result.items() if k!='windows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
