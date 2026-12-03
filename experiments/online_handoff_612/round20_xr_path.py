"""Prepare XG-derived C2 references; no unsigned path has execution authority."""
import argparse
from pathlib import Path
import numpy as np,yaml
from scipy.interpolate import PPoly
from round20_protocol import W,stage
from run_round8_regression import STUDY,load,save,digest
from score_hard_floor import nearest_unknown
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from round18_s0 import current_table
from round18_time import solve_group,inverse
from round20_retime import solve,sample

def inputs(root,tag):
    p=root/STUDY/'612_round19';f=next(p.glob('*/metrics/'+tag+'/metrics.json'));return load(f),p/'floor'/tag

def run(root,repeat):
    import round19_time as smoothing
    tag='c629exg014e'+str(repeat);out=stage(root)/'xr/paths'/str(repeat);out.mkdir(parents=True,exist_ok=True)
    if (out/'eligibility.json').exists():(out/'eligibility.json').unlink()
    smoothing.stage=stage;smoothing.metric=inputs
    data,check=smoothing.smooth(root,tag)
    fit=stage(root)/'time'/tag/'bounded_fit.npz'
    with np.load(fit) as z:curve=PPoly(z['coefficients'],z['knots'])
    # Restore exact spline boundaries after the historical nanosecond grid rounding.
    ss=data['s'].copy()
    for knot in curve.x:ss[np.abs(ss-knot)<1e-8]=knot
    ss=np.unique(ss);data.update(s=ss,q=curve(ss),qs=curve(ss,1),qss=curve(ss,2),
        length_weights=np.linalg.norm(np.diff(curve(ss),axis=0),axis=1),
        ns=data['ns'][0]+np.rint(ss*1e9).astype(np.int64))
    _,old=current_table(root);r1=load(W/'src/care_confidence_map/config/brake_start_envelope_r1.json')
    with np.load(root/STUDY/'612_round19/cache'/(tag+'_grids.npz')) as z:maps={k:z[k] for k in z.files}
    ix=np.searchsorted(maps['stamps'],data['ns'],'right')-1
    if np.any(ix<0):raise ValueError('XG path precedes authenticated donor map')
    geom,_=geometry(W/MODEL);d,cells=nearest_unknown(geom,list(old['links']),data['q'],maps['states'],ix)
    np.savez_compressed(out/'distance_history.npz',distances=d,cells=cells,source_versions=maps['source_versions'][ix],source_stamps=maps['stamps'][ix])
    cfg=yaml.safe_load((W/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())['mpc']
    velocity=np.array([cfg['joint_velocity_limits'][j] for j in old['joint_names']]);groups=[]
    for group,model in [('T1',old),('T1R',r1)]:
        record=solve_group(dict(data,include_zero_speed_caps=True),d,model,group,np.full(7,.5),velocity);groups.append(record)
        save(out/(group+'.json'),record)
    if groups[0]['strict_status']!='feasible':
        save(out/'eligibility.json',dict(eligible=False,reason='Donor temporal-map T1 infeasible',results=groups));return
    s=data['s'];q1=data['qs'];cap=np.min(velocity/np.maximum(abs(q1),1e-12),axis=1)
    for li,l in enumerate(old['links']):
        factor=abs(q1)@np.array(old['links'][l]['lever_m']);allowed=np.array([inverse(old,l,x-.0005)[0] for x in d[:,li]])
        cap=np.minimum(cap,allowed/np.maximum(factor,1e-12))
    # Right-closed speed bins change discontinuously within a path interval.
    # Both endpoint caps constrain each adjacent interval; half-mm numerical
    # reserve also covers native velocity-integration geometry error.
    cap=np.minimum.reduce([cap,np.r_[cap[0],cap[:-1]],np.r_[cap[1:],cap[-1]]])
    # Independent interior cuts remove the unsafe endpoint-only retiming error.
    timed=solve(curve,s,cap,np.full(7,.5*(1-1e-4)),velocity*(1-1e-4))
    t=timed['time']*1.1;speed=timed['path_speed']/1.1
    query=np.unique(np.round(np.r_[np.arange(0,t[-1],.01),np.arange(0,t[-1],.5),t[-1]],10))
    query[-1]=t[-1]
    q,v,a,phase=sample(curve,s,speed,t,query)
    analytic_q=q.copy()
    # Native tracker uses a quadratic only when trapezoid endpoint velocities
    # reproduce its displacement. Integrate those velocities, rather than use
    # unstable alternating inverse-trapezoid differentiation.
    q=np.vstack([q[0],q[0]+np.cumsum(.5*(v[:-1]+v[1:])*np.diff(query)[:,None],axis=0)])
    levers=np.array([old['links'][l]['lever_m'] for l in old['links']])
    integration_error=float(np.max(abs(q-analytic_q)@levers.T))
    midpoint=.5*(query[1:]+query[:-1]);actual_mid=q[:-1]+.5*np.diff(query)[:,None]*v[:-1]+.125*np.diff(query)[:,None]*(v[1:]-v[:-1])
    qm,_,_,_=sample(curve,s,speed,t,midpoint)
    integration_error=max(integration_error,float(np.max(abs(actual_mid-qm)@levers.T)))
    if integration_error+check['material_error_upper_m']>.001:raise ValueError('Native quadratic exceeds1mm donor-path material error')
    native_acceleration=np.diff(v,axis=0)/np.diff(query)[:,None]
    if abs(native_acceleration).max()>.5+1e-8:raise ValueError('Native quadratic acceleration bound')
    native_ix=np.searchsorted(maps['stamps'],data['ns'][0]+np.rint(phase*1e9).astype(np.int64),'right')-1
    nd,nc=nearest_unknown(geom,list(old['links']),q,maps['states'],native_ix)
    actual_proxy=abs(v)@levers.T
    allowed_proxy=np.array([[inverse(old,l,float(dd))[0] for l,dd in zip(old['links'],row)] for row in nd])
    if np.any(actual_proxy>allowed_proxy+1e-8):raise ValueError('Native quadratic donor-map r(v) violation')
    np.savez_compressed(out/'reference.npz',t=query,q=q,dq=v,ddq=a,analytic_q=analytic_q,phase=phase,path_s=s,path_speed=speed,path_t=t,knots=curve.x,coefficients=curve.c)
    record=dict(eligible=True,donor=tag,C2_sampled_material_deviation_m=check['material_error_upper_m'],
        native_quadratic_material_error_m=integration_error,native_quadratic_max_acceleration_rad_s2=float(abs(native_acceleration).max()),
        native_geometry_clearance_reserve_m=.0005,adjacent_interval_speed_caps=True,
        T1_endpoint_grid_estimate_s=groups[0]['strict_time_s'],T1_continuous_kinematic_feasible_s=float(t[-1]/1.1),
        execution_law_s=float(t[-1]),slow_factor=1.1,continuous_kinematics=timed['history'],
        reference_sha256=digest(out/'reference.npz'),donor_maps_assumed_same_at_path_phase=True,aging_not_replayed=True,
        limits_velocity_rad_s=velocity.tolist(),limits_acceleration_rad_s2=[.5]*7,
        note='Every0.5s segment still requires live production audit. This numerical donor-map timing is not an online safety certificate.')
    save(out/'eligibility.json',record);print(tag,'XR ready',record['execution_law_s'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--repeat',type=int,required=True);a=p.parse_args();run(a.workspace,a.repeat)
