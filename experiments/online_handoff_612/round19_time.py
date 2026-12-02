"""C2 measured-path retiming with an explicitly verified constant-speed witness."""
import argparse
from pathlib import Path
import numpy as np
from scipy.interpolate import UnivariateSpline,CubicSpline
from round19_protocol import stage,W
from round16_evidence import X,metric,maps
from round18_time import retime,solve_group
from round18_s0 import current_table
from run_round8_regression import STUDY,load,save
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from score_hard_floor import nearest_unknown
import yaml

def continuous_derivative_max(spline):
    c=spline.c;h=np.diff(spline.x)[:,None];a,b,d=c[0],c[1],c[2]
    vmax=np.maximum(abs(d),abs(3*a*h*h+2*b*h+d));amax=np.maximum(abs(2*b),abs(6*a*h+2*b))
    with np.errstate(divide='ignore',invalid='ignore'):u=-b/(3*a)
    inside=np.isfinite(u)&(u>0)&(u<h);turn=abs(3*a*u*u+2*b*u+d)
    vmax=np.maximum(vmax,np.where(inside,turn,0.))
    return vmax.max(axis=0),amax.max(axis=0)

def retimed_extrema(curve,s,speed):
    """Exact polynomial extrema within each cubic/linear-squared-speed cell."""
    from numpy.polynomial.polynomial import polymul,polyder,polyval,polyroots
    velocity=np.zeros(7);acceleration=np.zeros(7);x=speed**2
    for i,h in enumerate(np.diff(s)):
        a0=curve(s[i],1);a1=curve(s[i],2);a2=.5*curve(s[i],3);k=(x[i+1]-x[i])/h
        for j in range(7):
            p=np.array([a0[j],a1[j],a2[j]]);v2=polymul(polymul(p,p),[x[i],k])
            roots=polyroots(polyder(v2));points=[0.,h]+[float(r.real) for r in roots if abs(r.imag)<1e-8 and 0<r.real<h]
            velocity[j]=max(velocity[j],float(np.sqrt(max(0.,max(polyval(t,v2) for t in points)))))
            a=np.array([a1[j]*x[i]+.5*a0[j]*k,2*a2[j]*x[i]+1.5*a1[j]*k,2.5*a2[j]*k])
            points=[0.,h]
            if abs(a[2])>1e-30:
                t=-a[1]/(2*a[2])
                if 0<t<h:points.append(t)
            acceleration[j]=max(acceleration[j],max(abs(polyval(t,a)) for t in points))
    return velocity,acceleration

def smooth(root,tag):
    out=stage(root)/'time'/tag;out.mkdir(parents=True,exist_ok=True)
    m,p=metric(root,tag)
    with np.load(p/(tag+'_physical.npz')) as z:ns,q,v=z['t_ns'],z['q'],z['dq']
    end=m['first_confirmed_terminal_rest_sim_ns'];use=(ns>=m['clock']['arm_clock_ns'])&(ns<=end)
    ns,q,v=ns[use],q[use],v[use]
    active=np.flatnonzero(abs(v).max(axis=1)>1e-3)
    lo=max(0,int(active[0])-3);hi=min(len(ns),int(active[-1])+4);ns,q,v=ns[lo:hi],q[lo:hi],v[lo:hi]
    t=(ns-ns[0])/1e9;elapsed=t[-1];_,model=current_table(root);levers=np.array([r['lever_m'] for r in model['links'].values()])
    observed_v=abs(v).max(axis=0);observed_a=(abs(np.diff(v,axis=0))/np.diff(t)[:,None]).max(axis=0)
    from round19_bounded_spline import fit as bounded_fit
    from run_round8_regression import digest
    signature=digest(Path(__file__).with_name('round19_bounded_spline.py'))
    cached=out/'bounded_fit.npz';receipt=out/'bounded_fit.json'
    if cached.exists() and receipt.exists() and load(receipt)['algorithm_sha256']==signature:
        from scipy.interpolate import PPoly
        with np.load(cached) as z:curve=PPoly(z['coefficients'],z['knots'])
        errors=load(receipt)['per_joint_fit_errors_rad']
    else:
        curve,errors=bounded_fit(t,q,observed_v,observed_a)
        np.savez_compressed(cached,knots=curve.x,coefficients=curve.c)
        save(receipt,dict(algorithm_sha256=signature,per_joint_fit_errors_rad=errors,original_time_law=True))
    knots=curve.x;error=float((abs(curve(t)-q)@levers.T).max());sv,sa=continuous_derivative_max(curve)
    scale=max(float(np.max(sv/np.maximum(observed_v,1e-12))),float(np.sqrt(np.max(sa/np.maximum(observed_a,1e-12)))),1.)
    if error>.001 or scale>1.+1e-8:raise ValueError('Constrained C2 fit failed actual-time-law feasibility or1mm sampled material bound')
    history=[dict(method='Sparse LP Chebyshev cubic fit with continuous derivative cuts',material_lever_error_upper_m=error,constant_time_scale=scale)]
    best=(scale,curve,error,sv,sa)
    scale,curve,error,sv,sa=best;s=np.unique(np.rint(np.r_[np.arange(0,elapsed,.005),knots,elapsed]*1e9).astype(np.int64))/1e9;qq=curve(s);qs=curve(s,1);qss=curve(s,2)
    cap=np.min(observed_v/np.maximum(abs(qs),1e-12),axis=1);cap=np.minimum(cap,100.)
    seconds,speed=retime(s,qs,qss,cap,observed_a,start_rest=False,end_rest=False)
    # A constant squared path speed1/scale² satisfies all sampled constraints;
    # continuous derivative extrema above separately verify its feasibility.
    witness=elapsed*scale
    rv,ra=retimed_extrema(curve,s,speed)
    correction=max(float(np.max(rv/np.maximum(observed_v,1e-12))),float(np.sqrt(np.max(ra/np.maximum(observed_a,1e-12)))),1.)*(1+1e-10)
    certificate=seconds*correction
    proof=bool(np.all(rv/correction<=observed_v*(1+1e-10)) and np.all(ra/correction**2<=observed_a*(1+1e-10)))
    passed=bool(scale<=1.+1e-8 and seconds<=elapsed*1.02)
    data=dict(q=qq,s=s,qs=qs,qss=qss,length_weights=np.linalg.norm(np.diff(qq,axis=0),axis=1),ns=ns[0]+np.rint(s*1e9).astype(np.int64),zero_endpoint_tangents=True)
    np.savez_compressed(out/'smooth.npz',**data)
    report=dict(tag=tag,measured_elapsed_s=float(elapsed),old_nonstatic_sum_s=load(root/STUDY/'612_round18/time'/tag/'reference.json').get('actual_motion_s') if (root/STUDY/'612_round18/time'/tag/'reference.json').exists() else None,
        material_error_upper_m=float(error),measured_velocity_max_rad_s=observed_v.tolist(),measured_acceleration_max_rad_s2=observed_a.tolist(),
        smoothed_velocity_max_rad_s=sv.tolist(),smoothed_acceleration_max_rad_s2=sa.tolist(),witness_time_scale=scale,witness_duration_s=float(witness),
        original_clock_law_feasible=bool(scale<=1.+1e-10),constant_time_witness_verified=bool(scale<=1.+1e-10),
        retimed_velocity_max_rad_s=rv.tolist(),retimed_acceleration_max_rad_s2=ra.tolist(),retimed_certificate_verified=proof,
        certificate_time_s=certificate,certificate_time_scale=correction,T0_time_s=seconds,selfcheck_passed=passed,search=history,
        limitation='Original measured elapsed-time law is feasible: C2 fit derivative bounds are enforced by sparse LPs and polynomial-extremum cuts.1mm material deviation is certified at retained physical samples via global levers. Fixed-path retiming remains a finite-grid lower-bound approximation, not a continuous global optimum proof.')
    save(out/'selfcheck.json',report);print(tag,'C2 error_mm',error*1000,'T0',seconds,'actual',elapsed,'witness_scale',scale,'passed',passed,flush=True)
    return data,report

def run(root,selfcheck_only=False):
    out=stage(root)/'time';out.mkdir(exist_ok=True);oldfile,old=current_table(root);reports=[];results=[]
    config=yaml.safe_load((W/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
    velocity=np.array([config['mpc']['joint_velocity_limits'][j] for j in old['joint_names']])
    fast=load(root/STUDY/'612_round17/calibration/R/v2_screened_acceleration/v2_all_source_phases/brake_start_envelope.json')
    for tag in X:
        data,check=smooth(root,tag);reports.append(check)
        if not check['selfcheck_passed']:
            save(out/'status.json',dict(stopped=True,item='Tdoubleprime',reason='C2 retiming or feasible-time-law selfcheck failed',checks=reports));return
        if selfcheck_only:continue
        grid=maps(root,tag);indices=np.searchsorted(grid['stamps'],data['ns'],'right')-1
        if np.any(indices<0):raise ValueError('Original map before path point unavailable')
        g,_=geometry(W/MODEL);links=list(old['links'])
        for kind,ix in [('temporal',indices),('final',np.full(len(indices),len(grid['stamps'])-1))]:
            dist,cells=nearest_unknown(g,links,data['q'],grid['states'],ix)
            np.savez_compressed(out/tag/('distances_'+kind+'.npz'),distances=dist,cells=cells)
            for group in ('T1','T1R','T3','T4'):
                table=fast if group=='T3' else old
                if group=='T1R':
                    from round19_calibration import candidate_paths
                    file,_=candidate_paths(stage(root)/'r1')
                    if not file.exists():continue
                    table=load(file)
                row=solve_group(dict(data,include_zero_speed_caps=True),dist,table,group,np.array([3,3,4,4,6,6,6]) if group=='T3' else np.full(7,.5),velocity)
                row.update(tag=tag,map=kind,unvalidated_table=group=='T3',minimum_distance_m=float(dist.min()))
                results.append(row);save(out/tag/(group+'_'+kind+'.json'),row);print(tag,kind,group,row['strict_status'],row['strict_time_s'],flush=True)
    save(out/'summary.json',dict(checks=reports,rows=results,temporal_map_assumption='Same donor map at the same path parameter, though slower motion changes evidence online',P2_paths='Pending shortcut and C2 map-preservation checks'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--selfcheck-only',action='store_true');a=p.parse_args();run(a.workspace,a.selfcheck_only)
