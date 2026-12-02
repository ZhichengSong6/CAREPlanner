"""Check whether the requested constant Cartesian deceleration model is well-defined."""
import argparse
from pathlib import Path
import numpy as np
from round19_protocol import stage,W
from round19_calibration import candidate_paths
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from run_round8_regression import load,save

def run(root):
    out=stage(root)/'r1';model=load(candidate_paths(out)[0]);robot,solids=geometry(W/MODEL)
    designs=load(out/'main/design.json')['rows'];q=np.array([r['q_initial'] for r in designs]);rng=np.random.default_rng(6291931)
    u=rng.uniform(.05,1.8,q.shape)*rng.choice([-1.,1.],q.shape);a=-.5*np.sign(u);dt=.0002
    frames=[robot.poses(list(model['links']),q+u*t+.5*a*t*t) for t in (0.,dt,2*dt)]
    reports=[]
    features=[load(p) for p in (out/'features').glob('*/*.json')]
    delay=max((r['identity']['first_brake_command_ns']-r['identity']['actual_stop_ns'])/1e9 for r in features if r.get('valid') and r['pool']!='SV_fast')
    tau=.05+max(0.,delay)
    for l,tab in model['links'].items():
        points=np.concatenate([row[0] for row in solids[l]])
        world=[np.einsum('nij,pj->npi',f[l][:,:3,:3],points)+f[l][:,None,:3,3] for f in frames]
        v0=np.linalg.norm((world[1]-world[0])/dt,axis=2);v1=np.linalg.norm((world[2]-world[1])/dt,axis=2);decel=(v0-v1)/dt
        moving=(v0>.001);decel=np.where(moving,decel,np.inf);idx,point=np.unravel_index(decel.argmin(),decel.shape);minimum=float(decel[idx,point])
        compare=[]
        for speed,bound in zip(model['speed_upper_mps'],tab['s_m']):
            if bound is None:continue
            physical=None if minimum<=0 else float(speed*tau+speed*speed/(2*minimum))
            compare.append(dict(speed_upper_mps=speed,R1_s_m=bound,s_phys_sampled_m=physical,
                R1_below_sampled_scalar_model=None if physical is None else bound<physical,
                explanation='Sampled scalar minimum is not a proved global bound; R1 uses exact lever-weighted joint braking allocations instead of a uniform Cartesian acceleration. A Cartesian point can initially speed up during independent joint braking.' if physical is None or bound<physical else 'Candidate is above the sampled scalar reference; sample coverage is not a global proof.'))
        reports.append(dict(link=l,poses=len(q),surface_samples=len(points),sampled_minimum_material_deceleration_mps2=minimum,
            witness=dict(q=q[idx].tolist(),dq=u[idx].tolist(),material_point_local_m=points[point].tolist(),speed_start_mps=float(v0[idx,point]),speed_next_mps=float(v1[idx,point]),dt_s=dt),
            tau_s=tau,maximum_fit_trigger_delay_s=delay,source_age_window_s=.05,global_constant_positive_deceleration_proved=False,comparison=compare))
    result=dict(rows=reports,simple_model_valid_as_global_bound=False,
        conclusion='Independent-joint0.5rad/s² braking does not supply a positive uniform Cartesian point-deceleration constant. Nonpositive sampled minima invalidate the requested v*tau+v²/(2*a_link) global model for those links. Do not replace these with convenient positive values.',
        R1_alternative='Conservative full-velocity-box/simplex joint braking guard, complete I1 roles,50ms source phases and fresh validation; diagnostic only.')
    save(out/'physical_comparison.json',result);print([(r['link'],r['sampled_minimum_material_deceleration_mps2']) for r in reports],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
