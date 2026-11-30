"""Off-line fixed-material braking sensitivity to the commanded fraction of joint limits."""
import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import HalfspaceIntersection

from brake_start_trials import EDGES,MODEL,STUDY,read
from calibrate_tracking_envelope import save_json,sha
from round9_physical_sources import LINKS,W
from unified_margin import JOINTS,UnifiedMargin


def material_travel(levers,velocity,latency,braking):
    """Sum angular travel [rad] times URDF distance per joint [m/rad]."""
    u=np.abs(np.asarray(velocity,dtype=float));a=np.asarray(braking,dtype=float)
    if np.any(a<=0) or latency<0:raise ValueError('Positive deceleration and nonnegative latency required')
    return np.sum(np.asarray(levers)*(u*latency+u*u/(2*a)),axis=-1)


def extremal_velocities(levers,link_index,cap,link_caps,joint_caps):
    """Vertices of the feasible joint-speed magnitudes for the clipped link bin.

    All link lever coefficients are nonnegative. Zeroing descendant axes cannot
    change this link's material displacement and cannot violate any other cap.
    Scaling each remaining coordinate makes the lowest (1e-6 m/s) bin as well
    conditioned as the fastest. A convex quadratic attains a maximum at a vertex.
    """
    levers=np.asarray(levers,dtype=float);l=levers[link_index];active=l>0
    sub=levers[:,active];limits=np.asarray(link_caps,dtype=float).copy();limits[link_index]=min(limits[link_index],cap)
    scales=np.asarray(joint_caps,dtype=float)[active].copy()
    for weights,limit in zip(sub,limits):
        positive=weights>0
        scales[positive]=np.minimum(scales[positive],limit/weights[positive])
    n=len(scales)
    if not n or np.any(scales<=0) or not np.all(np.isfinite(scales)):raise ValueError('Empty link speed domain')
    if n==1:z=np.array([[0.],[1.]])
    else:
        rows=[a for a in sub*scales/limits[:,None] if np.sum(a)>1.+1e-13]
        # Box constraints and all remaining coupled inequalities are explicit.
        eye=np.eye(n);A=np.vstack((eye,-eye,*rows));b=np.r_[np.ones(n),np.zeros(n),np.ones(len(rows))]
        point=np.full(n,.25/max(1.,np.sum(np.maximum(A,0.),axis=1).max()))
        if np.any(A@point>=b):raise ValueError('Strict interior point required by the vertex solver')
        z=HalfspaceIntersection(np.c_[A,-b],point).intersections
        if np.any(A@z.T-b[:,None]>1e-8):raise ValueError('Infeasible convex-polytope vertex')
        z=np.clip(z,0.,1.)
    full=np.zeros((len(z),7));full[:,active]=z*scales
    if np.any(full@levers.T-limits>1e-8) or np.any(full-joint_caps>1e-8):raise ValueError('Worst direction violates a frozen speed cap')
    return full


def get_physical_limits(work,out):
    sources=read(out/'braking_sources.json')['sessions'];watchdog=work/'src/arm_description/config/controllers_watchdog.yaml'
    if {r['controller_config_sha256'] for r in sources.values()}!={sha(watchdog)}:raise ValueError('Different physical controller configuration')
    cfg=yaml.safe_load(watchdog.read_text())['care_arm']['arm_group_velocity_controller']
    if tuple(cfg['joints'])!=JOINTS:raise ValueError('Unexpected actuator axis order')
    before=set();vel=set()
    import re
    for folder,record in sources.items():
        log=Path(folder)/'limiter.log'
        if sha(log)!=record['limiter_log_sha256']:raise ValueError('Live limiter evidence changed')
        match=re.search(r'vel=\[([^\]]+)\]\s+accel=\[([^\]]+)\]',log.read_text(errors='replace'))
        if not match:raise ValueError('Missing live velocity/acceleration bounds')
        vel.add(tuple(map(float,match[1].split())));before.add(tuple(map(float,match[2].split())))
    if len(vel)!=1 or len(before)!=1:raise ValueError('Nonunique live limiter bounds')
    return dict(source=str(watchdog),source_sha256=sha(watchdog),calibration_sessions=list(sources),
             applied_limiter_acceleration_rad_s2=list(before.pop()),applied_limiter_velocity_rad_s=list(vel.pop()),
             configured_watchdog_acceleration_rad_s2=cfg['acceleration_limits'],configured_watchdog_velocity_rad_s=cfg['velocity_limits'])


def table(base,identity,fraction):
    result=copy.deepcopy(base);levers=np.array([base['links'][l]['lever_m'] for l in LINKS]);caps=np.array([base['links'][l]['max_calibrated_speed_mps'] for l in LINKS]);
    u_cap=np.minimum(identity['configured_watchdog_velocity_rad_s'],identity['applied_limiter_velocity_rad_s']);decel=fraction*np.array(identity['configured_watchdog_acceleration_rad_s2']);rows=[]
    age=base['max_joint_state_age_s']
    for k,l in enumerate(LINKS):
        ref=base['links'][l];out=result['links'][l];floor=ref['s_m'][0]
        for b,edge in enumerate(EDGES):
            if ref['r_m'][b] is None:continue
            upper=min(float(edge),caps[k]);tau=ref['tau_s'][b];velocities=extremal_velocities(levers,k,upper,caps,u_cap)
            transit=material_travel(levers[k],velocities,age+tau,decel);i=int(np.argmax(transit));u=velocities[i]
            approx=float(transit[i]);s=max(floor,approx,out['s_m'][b-1] if b else 0.);static=(b==0)
            if static and s>floor+1e-13:raise ValueError('Static release would become less supported')
            out['s_m'][b]=s;out['r_m'][b]=(result['hard_floor_m']+out['e_m'][b])+s
            rows.append(dict(link=l,bin=b,v_upper_mps=upper,lookup_edge_mps=float(edge),empirical_tau_s=tau,
                allowed_source_age_s=age,source_to_brake_s=tau+age,worst_direction_abs_dq_rad_s=u.tolist(),
                attained_link_speed_mps=float(u@levers[k]),pp_vertices=len(velocities),
                response_path_m=float((u@levers[k])*(tau+age)),braking_path_m=float(material_travel(levers[k],u,0,decel)),
                hypothetical_s_m=s,original_s_m=ref['s_m'][b],e_m=ref['e_m'][b],hypothetical_r_m=out['r_m'][b],
                original_r_m=ref['r_m'][b],retained_empirical_stationary_s_m=floor))
    result.update(version=f'j5_offline_{round(fraction*100)}pct_ideal_joint_braking',research_only=True,
              hypothesis={'fraction_of_configured_joint_deceleration':fraction,'a_rad_s2':decel.tolist(),
                'method':'At fixed speed through the original 50ms source-age allowance plus the frozen link/bin actuator response bound, and simultaneous ideal constant joint deceleration to zero, bound the path of each fixed link material point by sum lever[j]*(abs(dq[j])*tau+abs(dq[j])**2/(2*a[j])). Maximize over nonnegative joint speeds obeying every frozen G2 link cap, joint speed caps, and this clipped bin. No extension to unsupported speeds.',
                'stationary_policy':'Retain the measured zero-speed stopping offset, e and h. Monotone upper closure within each link.',
                'simulation_status':'Counterfactual offline. No nonlinear actuation, jerk-rise or continued acceleration during latency is validated; do not deploy in any online planner.',
                'evidence_sha256':identity['source_sha256']})
    return result,rows


def summarize_diagnostics(old,dest,params):
    with (old/'braking_joint_trials.csv').open() as fp:joints=list(csv.DictReader(fp))
    selected=[r for r in joints if r['rest_dwell_50ms']=='True' and r['average_deceleration_rad_s2']!='']
    if len({(r['cohort'],r['index']) for r in joints})!=227:raise ValueError('Expected the 227 real held and braked trials')
    with (old/'braking_by_speed.csv').open() as fp:speed=list(csv.DictReader(fp))
    if len(speed)!=7*len(EDGES):raise ValueError('Incomplete physical speed stratification')
    # Preserve denominators per bin and the original precensored physical samples.
    with (dest/'measured_by_speed.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(speed[0]));writer.writeheader();writer.writerows(speed)
    def summary(rs):
        return dict(confirmed_joint_braking_measurements=len(rs),**{
             name:float(np.median([float(r[field]) for r in rs])) for name,field in [
              ('median_deceleration_rad_s2','average_deceleration_rad_s2'),('median_fraction_actual_limiter','ratio_to_live_limiter'),('median_fraction_configured_joint_limit','ratio_to_watchdog')]})
    groups={j:summary([r for r in selected if r['joint']==j]) for j in JOINTS}
    report=dict(trials=227,all_axes=summary(selected),per_joint=groups,limits=params,source_digest={f:sha(old/f) for f in
             ('braking_joint_trials.csv','braking_by_speed.csv','braking_sources.json')},
             measurement='Start at physically confirmed applied decreasing-or-zero limiter command. Average ODE joint speed to first sample with all subsequent 50 ms below 0.001 rad/s. Each trial and moving axis enters the pooled ratio at most once. Report original live upstream command cap as well as the higher configured actuator bound.')
    save_json(dest/'physical_diagnostics.json',report);return report


def run(root):
    study=root/STUDY;old=study/'612_round9/i1';dest=study/'612_round10/j5';dest.mkdir(parents=True,exist_ok=True)
    gate=read(old/'gate.json');source=Path(gate['approved_model_path']);base=read(source)
    if not gate['qualified'] or sha(source)!=gate['sha256']:raise ValueError('The evidence-based I1/G2 table is required')
    params=get_physical_limits(W,old);diagnosis=summarize_diagnostics(old,dest,params);records=[];tables={}
    for f in (.5,.8):
        candidate,rows=table(base,params,f);candidate['hypothesis']['original_i1_table_sha256']=sha(source)
        name='hypothetical_'+str(round(f*100))+'.json';save_json(dest/name,candidate)
        loaded=UnifiedMargin.load(dest/name,W/MODEL,JOINTS);tables[name]=loaded.sha256
        for row in rows:
            if loaded.at_speed(row['link'],row['v_upper_mps']).r_m!=row['hypothetical_r_m']:raise ValueError('Native-compatible closed-edge lookup differs')
            records.append(dict(fraction=f,**row))
    save_json(dest/'hypothesis_bin_witnesses.json',dict(physical_limits=params,original_model_sha256=sha(source),tables=tables,rows=records))
    with (dest/'hypothesis_bins.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print(diagnosis['all_axes'],tables,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);run(p.parse_args().workspace.resolve())
