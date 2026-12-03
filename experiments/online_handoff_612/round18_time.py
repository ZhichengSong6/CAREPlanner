"""Fixed-reference retiming with a kinematic-only selfcheck, never a signing gate."""
import argparse
from pathlib import Path
import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from round18_protocol import stage,enabled,W
from round16_evidence import X,metric,maps
from round17_time import eliminate_next
from run_round8_regression import STUDY,load,save,digest
from score_hard_floor import nearest_unknown
from compute_fixed_mount_mask import RobotGeometry
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from calibrate_tracking_envelope import displacements

def retime(s,tangent,curvature,cap,acceleration,start_rest=True,end_rest=True):
    caps=np.asarray(cap)**2;limits=caps.copy()
    if end_rest:limits[-1]=0.
    constraints=[]
    for i,h in enumerate(np.diff(s)):
        rows=[]
        for end in (0,1):
            a=(curvature[i+end] if end==0 else 0.)-tangent[i+end]/(2*h)
            b=(curvature[i+end] if end==1 else 0.)+tangent[i+end]/(2*h)
            for sign in (-1.,1.):rows.extend(zip(sign*a,sign*b,np.broadcast_to(acceleration,(7,))))
        constraints.append(rows)
    for i in reversed(range(len(s)-1)):limits[i]=eliminate_next(constraints[i],limits[i+1],limits[i])
    x=np.zeros(len(s));x[0]=0. if start_rest else limits[0]
    for i,rows in enumerate(constraints):
        lo,hi=0.,limits[i+1]
        for a,b,c in rows:
            rem=c-a*x[i]
            if b>1e-14:hi=min(hi,rem/b)
            elif b< -1e-14:lo=max(lo,rem/b)
            elif rem< -1e-8:raise ValueError('Forward acceleration state infeasible')
        if hi<lo-1e-8:raise ValueError('Forward reachable set empty')
        x[i+1]=max(0.,hi)
    v=np.sqrt(x);den=v[:-1]+v[1:]
    if np.any(den<=1e-14):raise ValueError('Zero-speed nonzero path interval')
    return float(np.sum(2*np.diff(s)/den)),v

def inverse(model,link,d,only_e=False):
    tab=model['links'][link];r=np.array(tab['e_m'] if only_e else tab['r_m'],dtype=float)
    if only_e:r=r+model['hard_floor_m']
    ok=np.isfinite(r)&(r<=d+1e-12)
    if not ok[0]:return 0.,False
    j=np.flatnonzero(ok)[-1]
    return min(model['speed_upper_mps'][j],tab['max_calibrated_speed_mps']),True

def reference(root,tag):
    out=stage(root)/'time'/tag;out.mkdir(parents=True,exist_ok=True);cache=out/'reference.npz'
    if cache.exists():return np.load(cache),load(out/'reference.json')
    m,folder=metric(root,tag);timeline=load(folder/'window_scores'/(tag+'.json'))['timeline'];segments=sorted(timeline['trajectories'],key=lambda x:x['tracker_accept_ros_s'])
    end=m['first_confirmed_terminal_rest_sim_ns']/1e9;points=[];stamps=[];jumps=[];sources=[];max_reconstruction=0.
    # Raw X ZIPs were deleted in R16. The complete219 native reference sample
    # arrays survive, with q/v/a, source identity and actual acceptance timeline.
    # Reconstruct each native constant-acceleration interval exactly from them.
    for i,seg in enumerate(segments):
        begin=seg['tracker_accept_ros_s'];pause=seg.get('measured_phase_pause_ros_s',0.)
        if begin>=end:break
        file=root/STUDY/'612_round16/c'/tag/(str(seg['exec_ns'])+'.npz')
        if not file.exists():raise ValueError('Missing retained native reference segment')
        with np.load(file) as z:t,q,v,a=[z[k] for k in ('t','q','v','a')]
        error=np.max(abs(q[:-1]+v[:-1]*np.diff(t)[:,None]+.5*a[:-1]*np.diff(t)[:,None]**2-q[1:]))
        max_reconstruction=max(max_reconstruction,float(error))
        if error>1e-8:raise ValueError('Retained segment cannot reproduce native quadratic position intervals')
        stop=min(end,segments[i+1]['tracker_accept_ros_s'] if i+1<len(segments) else end)
        cut=min(float(t[-1]),max(0.,stop-begin-pause))
        if cut<=0:continue
        tt=np.unique(np.r_[np.arange(0,cut,.004),cut]);j=np.clip(np.searchsorted(t,tt,'right')-1,0,len(t)-2);dt=tt-t[j]
        qq=q[j]+v[j]*dt[:,None]+.5*a[j]*dt[:,None]**2
        if points:jumps.append(dict(owner=seg['exec_ns'],joint_inf_rad=float(abs(qq[0]-points[-1]).max()),joint_length_rad=float(np.linalg.norm(qq[0]-points[-1]))))
        points.extend(qq);stamps.extend(begin+pause+tt);sources.append(dict(owner=seg['exec_ns'],sha256=digest(file),used_phase_s=cut))
    q=np.asarray(points);ns=np.rint(np.array(stamps)*1e9).astype(np.int64);keep=np.r_[True,np.linalg.norm(np.diff(q,axis=0),axis=1)>1e-9];q,ns=q[keep],ns[keep]
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))];spline=CubicSpline(s,q,axis=0);qs=spline(s,1);qss=spline(s,2)
    # Numerical geometry error against the retained dense piecewise chord.
    midpoint_error=float(abs(spline((s[:-1]+s[1:])/2)-(q[:-1]+q[1:])/2).max())
    g,solids=geometry(W/MODEL);links=list(solids)
    with np.load(folder/(tag+'_physical.npz')) as z:mt,mq=z['t_ns'],z['q']
    actual=np.column_stack([np.interp(ns,mt,mq[:,j]) for j in range(7)]);poses=g.poses(links,np.vstack((q,actual)))
    deviations={l:float(displacements(poses[l][:len(q)],poses[l][len(q):],solids[l])[1].max()) for l in links}
    record=dict(tag=tag,source='Retained R16 native signed reference samples plus original tracker acceptance timeline; original raw ZIP unavailable before R18',
       sources=sources,raw_source_available=False,max_quadratic_reconstruction_error_rad=max_reconstruction,
       length_rad=float(s[-1]),samples=len(s),maximum_joint_deviation_rad=float(abs(q-actual).max()),maximum_material_deviation_m=deviations,
       handoff_bridges=jumps,maximum_handoff_joint_jump_rad=max((j['joint_inf_rad'] for j in jumps),default=0.),
       numerical_midpoint_chord_deviation_rad=midpoint_error,actual_motion_s=float(np.diff(mt)[(abs(np.diff(mq,axis=0))/np.diff(mt)[:,None]*1e9).max(axis=1)>.01].sum()/1e9),
       actual_arrival_s=m['M0_first_qualified_sim_s'],timing_certified=False,
       scope='Fixed reconstructed reference,4ms native sampling; cubic arclength collocation is a numerical approximation. Handoff gaps are explicitly joined by straight geometric bridges, not hidden as original commands.')
    np.savez_compressed(cache,q=q,s=s,qs=qs,qss=qss,ns=ns);save(out/'reference.json',record);return np.load(cache),record

def solve_group(data,dist,model,group,accel,velocity):
    q,s,qs,qss=[data[k] for k in ('q','s','qs','qss')];links=list(model['links']);joint=np.min(np.where(abs(qs)>1e-12,velocity/np.maximum(abs(qs),1e-12),1e4),axis=1)
    cap=joint.copy();r_cap=np.full(len(q),np.inf);bad=np.zeros(len(q),bool);allowed_material=np.full(len(q),np.inf);witnesses=[]
    if group!='T0':
        for li,link in enumerate(links):
            factor=abs(qs)@np.asarray(model['links'][link]['lever_m'])
            for i,d in enumerate(dist[:,li]):
                vmax,ok=inverse(model,link,d,group in ('T4','T4f'))
                if not ok:
                    bad[i]=True;witnesses.append(dict(point=i,link=link,distance_m=float(d),r0_m=float(model['hard_floor_m']+model['links'][link]['e_m'][0] if group in ('T4','T4f') else model['links'][link]['r_m'][0])))
                if factor[i]>1e-12:r_cap[i]=min(r_cap[i],vmax/factor[i]);allowed_material[i]=min(allowed_material[i],vmax)
        cap=np.minimum(cap,r_cap)
    good=(~bad if data.get('include_zero_speed_caps',False) else ~bad&(cap>1e-12));bounds=np.flatnonzero(np.diff(np.r_[False,good,False]));total=0.;active=np.zeros(3);covered=0.;numerical=[]
    for lo,hi in zip(bounds[::2],bounds[1::2]):
        if hi-lo<2:continue
        sl=s[lo:hi];length=data['length_weights'][lo:hi-1] if 'length_weights' in data else np.diff(sl)
        try:
            clamped=bool(data.get('zero_endpoint_tangents',False))
            seconds,v=retime(sl,qs[lo:hi],qss[lo:hi],cap[lo:hi],accel,start_rest=lo==0 and not clamped,end_rest=hi==len(q) and not clamped)
        except ValueError as exc:numerical.append(dict(start=int(lo),end=int(hi),reason=str(exc)));continue
        total+=seconds;covered+=float(length.sum());vm=(v[:-1]+v[1:])/2;lim=np.minimum(cap[lo:hi-1],cap[lo+1:hi]);idx=np.where(vm<.999*lim,0,np.where(r_cap[lo:hi-1]<joint[lo:hi-1]+1e-9,2,1))
        for k in range(3):active[k]+=float(length[idx==k].sum())
    invalid_edges=bad[:-1]|bad[1:];length=data['length_weights'] if 'length_weights' in data else np.diff(s);low=allowed_material[:-1]<.05
    return dict(group=group,strict_time_s=None if bad.any() or numerical else total,
       strict_status='infeasible' if bad.any() else 'numerical_failure' if numerical else 'feasible',feasible_piece_time_s=None if numerical and data.get('include_zero_speed_caps',False) else total,computed_piece_partial_s=total,
       infeasible_points=int(bad.sum()),infeasible_length_rad=float(length[invalid_edges].sum()),infeasible_length_fraction=float(length[invalid_edges].sum()/max(length.sum(),1e-30)),
       active_length_fractions=dict(zip(['acceleration','joint_velocity','margin'],(active/max(covered,1e-30)).tolist())),
       allowed_material_below_005_length_fraction=float(length[low&~invalid_edges].sum()/max(length.sum(),1e-30)),
       numerical_failures=numerical,witnesses=witnesses,table_validated=group not in ('T3','T4f'),
       piece_boundary='Free boundary speeds where an infeasible gap was omitted; rest only at original mission endpoints. Piece sum is not an executable mission time.')

def run(root,selfcheck_only=False):
    enabled('CARE_ROUND18_TIME');out=stage(root)/'time';out.mkdir(exist_ok=True)
    oldpath=root/'.runtime_tmp/c627gf014e1/baseline/fixed/runtime/brake_start_envelope.json';old=load(oldpath);fast=load(root/STUDY/'612_round17/calibration/R/v2_screened_acceleration/v2_all_source_phases/brake_start_envelope.json')
    frozen_path=root/'experiments/phase_e_static_baseline_20261030/overlay/src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml'
    cfg=yaml.safe_load(frozen_path.read_text())['mpc'];names=list(cfg['joint_velocity_limits']);frozen_v=np.array([cfg['joint_velocity_limits'][j] for j in names]);frozen_a=np.array([3,3,4,4,6,6,6.]);receiving_v=np.array([2.]*7)
    selfchecks=[];allrows=[]
    for tag in X:
        data,meta=reference(root,tag);baseline=solve_group(data,None,old,'T0',frozen_a,frozen_v);value=baseline['strict_time_s'];actual=meta['actual_motion_s'];check=dict(tag=tag,time_s=value,actual_motion_s=actual,ratio=None if value is None else value/actual,fallback_used=False)
        if value is not None and value>1.2*actual:
            _,folder=metric(root,tag)
            with np.load(folder/(tag+'_physical.npz')) as z:t,dq=z['t_ns'],z['dq']
            p99a=np.percentile(abs(np.diff(dq,axis=0))/np.diff(t)[:,None]*1e9,99,axis=0);p99v=np.percentile(abs(dq),99,axis=0)
            baseline=solve_group(data,None,old,'T0',p99a,p99v);value=baseline['strict_time_s'];check.update(time_s=value,ratio=None if value is None else value/actual,fallback_used=True,p99_acceleration=p99a.tolist(),p99_velocity=p99v.tolist())
        check['passed']=value is not None and .3*actual<=value<=1.2*actual;selfchecks.append(check);save(out/'selfcheck.json',dict(rows=selfchecks,passed=all(x['passed'] for x in selfchecks)))
        print('T0',check,flush=True)
        if not check['passed']:
            save(out/'status.json',dict(stopped=True,item='Tprime',reason='Kinematic-only T0 selfcheck failed; other items continue',rows=selfchecks));return
        if selfcheck_only:continue
        grid=maps(root,tag);ix=np.searchsorted(grid['stamps'],data['ns'],'right')-1
        if np.any(ix<0):raise ValueError('Reference precedes authenticated map history')
        geom=RobotGeometry(root/'.runtime_tmp/c627gf014e1/baseline/fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf');links=list(old['links'])
        for kind,indices in [('temporal',ix),('final',np.full(len(ix),len(grid['stamps'])-1))]:
            file=out/tag/('distances_'+kind+'.npz')
            if file.exists():
                with np.load(file) as z:dist=z['distances']
            else:
                dist,cells=nearest_unknown(geom,links,data['q'],grid['states'],indices);np.savez_compressed(file,distances=dist,cells=cells)
            for group in ['T0','T1','T3','T4','T4f']:
                result=baseline if group=='T0' else solve_group(data,dist,fast if group in ('T3','T4f') else old,group,frozen_a if group in ('T3','T4f') else np.full(7,.5),receiving_v)
                result=dict(result,tag=tag,map=kind,table_sha256=digest(oldpath) if group in ('T1','T4') else digest(root/STUDY/'612_round17/calibration/R/v2_screened_acceleration/v2_all_source_phases/brake_start_envelope.json') if group in ('T3','T4f') else None)
                save(out/tag/(group+'_'+kind+'.json'),result);allrows.append(result);print(tag,kind,group,result['strict_status'],result['strict_time_s'],result['feasible_piece_time_s'],flush=True)
    save(out/'summary.json',dict(selfchecks=selfchecks,rows=allrows,frozen_velocity_limits_rad_s=frozen_v.tolist(),mainline_velocity_limits_rad_s=receiving_v.tolist(),
       temporal_map_approximation='Fixed donor map at each original path point, though retiming would change sensor-clock evidence online',P2_paths='Await corrected serial-positive inputs',production_certified=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--selfcheck-only',action='store_true');a=p.parse_args();run(a.workspace,a.selfcheck_only)
