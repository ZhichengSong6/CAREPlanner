"""Compare ideal braking models at material coordinates actually witnessed in 227 trials."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brake_start_trials import EDGES,MODEL,STUDY,read
from calibrate_tracking_envelope import save_json,sha
from j5_braking_sensitivity import material_travel
from round9_physical_sources import LINKS,Trial,W,geometry,groups


def hypothetical_path(q,dq,delay,a):
    """Exact independent-joint position for constant speed then constant deceleration."""
    q=np.asarray(q);dq=np.asarray(dq);a=np.asarray(a);rest=np.abs(dq)/a
    finish=delay+max(rest);t=np.unique(np.r_[0.,delay,delay+rest,np.linspace(0.,finish,1+int(np.ceil(finish/.002)))])
    decel_time=np.minimum(np.maximum(t[:,None]-delay,0.),rest[None,:])
    path=q+np.minimum(t,delay)[:,None]*dq+decel_time*dq-.5*np.sign(dq)*a*decel_time**2
    return t,path


def actual_witness(physical,start,solids):
    """A single material coordinate, fixed in the URDF link for all comparisons."""
    best=(-1.,None,None,-1);delta_R=physical[:,:3,:3]-start[:3,:3];delta_t=physical[:,:3,3]-start[:3,3]
    for i,(points,_) in enumerate(solids):
        v=points@np.swapaxes(delta_R,1,2)+delta_t[:,None,:];sq=np.einsum('ijk,ijk->ij',v,v)
        j,k=np.unravel_index(np.argmax(sq),sq.shape)
        if sq[j,k]>best[0]:best=(float(sq[j,k]),i,points[k],int(j))
    return float(np.sqrt(best[0])),best[1],best[2],best[3]


def physical_point_path(poses,pt,start):
    p=poses[:,:3,:3]@pt+poses[:,:3,3];p0=start[:3,:3]@pt+start[:3,3]
    return np.linalg.norm(p-p0,axis=1)


def one(job):
    folder,file,models,params=job;x=Trial(folder,file);g,solids=geometry(W/MODEL);rr=[];t=x.ns
    trigger=x.native['trigger_ns'];applied=x.times['first_confirmed_actuator_braking_command_by_ns'];ia=int(t.searchsorted(applied))
    # Pair an actual measured joint-header origin with the ODE observation at the trigger.
    origins={'oldest_admissible_header':int(x.observed_sources[0]),'trigger_physics':int(t.searchsorted(trigger))}
    for origin,i in origins.items():
        q=x.phy['q'][i];dq=x.phy['v'][i];delay=(applied-int(t[i]))*1e-9
        real=np.stack((x.phy['q'][i:],x.phy['post_q'][i:]),1).reshape(-1,7)
        actual=g.poses(LINKS,real);out={}
        for label,fraction in [('50',.5),('80',.8)]:
            a=np.array(params['configured_watchdog_acceleration_rad_s2'])*fraction
            ti,pi=hypothetical_path(q,dq,delay,a);tb,pb=hypothetical_path(x.phy['q'][ia],x.phy['v'][ia],0.,a)
            # The columns are deliberately distinct: the formula assumes fixed
            # speed during reaction. The hybrid retains genuinely measured accel
            # before the command arrives and changes only the model after that.
            ip=g.poses(LINKS,pi);hp=g.poses(LINKS,pb);out[label]=(a,ti,ip,tb,hp)
        for k,l in enumerate(LINKS):
            trace=actual[l];p0=trace[0];length,n,local,idst=actual_witness(trace,p0,solids[l]);lev=models['50']['links'][l]['lever_m']
            v=float(np.abs(dq)@lev);v1=float(np.abs(x.phy['v'][ia])@lev);in_domain=v<=models['50']['links'][l]['max_calibrated_speed_mps']
            for label,(a,ti,ip,tb,hp) in out.items():
                ideal=physical_point_path(ip[l],local,p0);hyb=physical_point_path(hp[l],local,p0)
                before=physical_point_path(trace[:2*(ia-i)+1],local,p0);hybrid=max(float(np.max(before)),float(np.max(hyb)))
                analytic=float(material_travel(lev,dq,delay,a))
                if np.max(ideal)>analytic+1e-9:raise ValueError('The link lever bound failed for fixed material')
                row=models[label]['links'][l];b=int(np.searchsorted(EDGES,v));upper=row['s_m'][b] if in_domain else None
                if upper is not None and max(ideal)>upper+1e-9:raise ValueError('Fixed-speed path exceeded the tabulated envelope')
                rr.append(dict(cohort=folder.name,index=x.record['index'],owner=x.owner,origin=origin,source_ns=int(t[i]),actual_trigger_ns=trigger,
                     applied_brake_by_ns=applied,source_to_actuator_s=delay,origin_speed_mps=v,at_actuator_speed_mps=v1,
                     link=l,bin=b,valid_for_this_link=in_domain,fraction=label,source_primitive=n,source_material_point=local.tolist(),
                     original_measured_same_material_peak_m=length,original_peak_ns=int(t[i+idst//2]),original_peak_side=('pre','post')[idst%2],
                     formula_upper_same_speed_m=analytic,ideal_same_material_peak_m=float(np.max(ideal)),hypothetical_bin_s_m=upper,
                     measured_response_then_ideal_brake_same_material_peak_m=hybrid,
                     hybrid_minus_hypothesis_m=None if upper is None else hybrid-upper,raw_sha256=x.record['raw_npz_sha256']))
    return rr


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();root=a.workspace.resolve();d=root/STUDY/'612_round10/j5';models={k:read(d/('hypothetical_'+k+'.json')) for k in ('50','80')}
    params=read(d/'physical_diagnostics.json')['limits'];jobs=[(c,f,models,params) for c in groups(root,False) for f in sorted((c/'trials').glob('*.json'))]
    if len(jobs)!=227:raise ValueError('Missing original physical trials')
    with ProcessPoolExecutor(max_workers=a.workers) as ex:rows=[r for group in ex.map(one,jobs,chunksize=1) for r in group]
    with (d/'counterfactual_material_points.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    stats={}
    for label in models:
        r=[x for x in rows if x['fraction']==label and x['valid_for_this_link']];viol=[x for x in r if x['hybrid_minus_hypothesis_m']>1e-9]
        stats[label]=dict(paired_domain_sources=len(r),ideal_material_overruns=sum(x['ideal_same_material_peak_m']>x['hypothetical_bin_s_m']+1e-9 for x in r),
                    measured_response_plus_ideal_brake_above_formula_rows=len(viol),affected_trials=len({x['raw_sha256'] for x in viol}),
                    max_hybrid_excess_m=max((x['hybrid_minus_hypothesis_m'] for x in viol),default=0.),
                    worst_measured_response_witness=max(viol,key=lambda x:x['hybrid_minus_hypothesis_m']) if viol else None)
    save_json(d/'counterfactual_material_summary.json',dict(trials=len(jobs),rows=len(rows),stats=stats,
              table_sha256={k:sha(d/('hypothetical_'+k+'.json')) for k in models},
              scope='Original ODE state, geometry and real response are observations. Both stronger brake segments are analytic hypothetical trajectories. Every conditional comparison uses the exact same locally fixed witnessed material coordinate. Sampled ideal maxima are lower bounds; the separate lever formula covers continuous ideal movement.'))
    print({k:{a:b for a,b in v.items() if a!='worst_measured_response_witness'} for k,v in stats.items()},flush=True)


if __name__=='__main__':main()
