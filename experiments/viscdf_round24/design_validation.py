"""Fresh calibration stimuli, not a reuse of any B3 physical qualification."""
import json
from pathlib import Path
import numpy as np
from round24_common import OUT,OLD,WINDOWS,ACCELERATION,save,sha

def profile(row,t):
    hold=row['hold_s'];ramp=row['ramp_s'];plateau=row['plateau_s'];peak=row['peak_rad_s']
    t=max(0.,float(t)-hold)
    if t<=ramp:distance=.5*peak/ramp*t*t;speed=peak/ramp*t
    elif t<=ramp+plateau:distance=.5*peak*ramp+peak*(t-ramp);speed=peak
    elif t<=2*ramp+plateau:
        d=t-ramp-plateau;distance=.5*peak*ramp+peak*plateau+peak*d-.5*peak/ramp*d*d;speed=peak*(1-d/ramp)
    else:distance=peak*(ramp+plateau);speed=0.
    direction=np.asarray(row['direction']);return np.asarray(row['q0'])+direction*distance,direction*speed

def material_speed(oracle,parts,q,direction):
    eps=1e-6;frames=oracle.transforms(np.stack((q-eps*direction,q,q+eps*direction)))
    speeds={}
    for part in parts:
        T=frames[part['link']]
        points=np.einsum('nij,pj->npi',T[:,:3,:3],part['points'])+T[:,:3,3][:,None,:]
        linear=(points[2]-points[0])/(2*eps)
        rotation=(T[2,:3,:3]-T[0,:3,:3])/(2*eps)
        upper=float(np.linalg.norm(linear,axis=1).max()+np.linalg.norm(rotation,ord=2)*part['cover'])
        speeds[part['link']]=max(speeds.get(part['link'],0.),upper)
    return speeds

def floor_clearance(oracle,parts,poses):
    frames=oracle.transforms(np.asarray(poses));minimum=float('inf')
    for part in parts:
        T=frames[part['link']]
        z=np.einsum('nj,pj->np',T[:,2,:3],part['points'])+T[:,2,3,None]
        minimum=min(minimum,float(z.min()-part['cover']))
    return minimum

def enroll(cohort):
    if cohort not in ('V3','V4'):raise ValueError(cohort)
    destination=OUT/'TB2'/cohort/'design.json'
    if destination.exists():return json.loads(destination.read_text())
    # Import/geometry generation is offline and must not run with Gazebo.
    from a1_oracle import Oracle
    from stock_compare_score import materials
    oracle=Oracle();parts,geometry_sha=materials();catalog=[];early_catalog=[]
    for tag in WINDOWS:
        folder=OLD/'windows'/tag
        result=json.loads((folder/'result.json').read_text())
        with np.load(folder/'physical_distances.npz') as z:
            t=z['t_ns'];q=z['q'];start=result['clock']['arm_clock_ns']
            selected=np.flatnonzero((t>=start)&(t<=start+round(result['arrival_sim_s']*1e9)))[::200]
            catalog.extend(q[selected])
            early_catalog.extend(q[selected[t[selected]<=start+3_000_000_000]])
    catalog=np.asarray(catalog);early_catalog=np.asarray(early_catalog)
    if not len(catalog):raise RuntimeError('No frozen physical pose catalog')
    seeds=dict(V3=2026120524,V4=2026120525)
    rng=np.random.default_rng(seeds[cohort]);count=480
    kinds=np.array(['accelerating']*160+['decelerating']*160+['near_zero']*100+['cruise']*60)
    rng.shuffle(kinds);kind_counts={k:0 for k in set(kinds.tolist())}
    rows=[];acceleration=np.asarray(ACCELERATION)
    for index in range(count):
        # Classes overlap in measured reporting, not by relabeling a trial.
        kind=str(kinds[index]);ordinal=kind_counts[kind];kind_counts[kind]+=1
        near_subtype=('initial_hold' if ordinal<80 else 'terminal_hold' if ordinal<90 else 'slow_cruise') if kind=='near_zero' else None
        if kind=='near_zero' and near_subtype=='slow_cruise':target=float(rng.uniform(.001,.006))
        elif kind=='near_zero':target=float(rng.choice([.3,1.,2.2]))
        elif (kind=='accelerating' and ordinal<140) or (kind=='decelerating' and ordinal<100):target=float(rng.uniform(2.20,2.30))
        elif kind=='cruise' and ordinal<40:target=float(rng.uniform(2.12,2.30))
        else:target=float(rng.choice([.15,.3,.6,1.,1.5,1.9]))
        selected=None
        for attempt in range(20000):
            source_poses=early_catalog if target>=1.8 else catalog
            q=source_poses[rng.integers(len(source_poses))]+rng.uniform(-.025,.025,7)
            direction=rng.normal(size=7);direction/=abs(direction).max()
            gain=max(material_speed(oracle,parts,q,direction).values())
            if gain<=.05:continue
            peak=target/gain
            if peak>1.85:continue
            ramp=max(.02,float(np.max(abs(direction)*peak/(.88*acceleration))))
            row=dict(index=index,kind=kind,q0=q.tolist(),direction=direction.tolist(),peak_rad_s=peak,
                ramp_s=ramp,plateau_s=.25,hold_s=.06,requested_peak_material_speed_mps=target)
            phase=.06+(ramp+.12 if kind in ('cruise','near_zero') else .95*ramp if kind=='accelerating' else 1.15*ramp+.25)
            if near_subtype=='initial_hold':phase=.03
            elif near_subtype=='terminal_hold':phase=.06+2*ramp+.25+.07
            duration=.06+2*ramp+.25+.12
            samples=np.unique(np.r_[np.arange(0,duration,.02),.06,.06+ramp,.06+ramp+.25,.06+2*ramp+.25,duration])
            poses=[profile(row,t)[0] for t in samples]
            qstop,vstop=profile(row,phase)
            # Pre-screen a generous100ms delay + frozen-axis stop; physical
            # latency/error are still measured later and never inferred here.
            for t in np.arange(0,.1+float(np.max(abs(vstop)/acceleration))+.03,.02):
                delay=min(t,.1);brake=np.maximum(0.,t-.1)
                time=np.minimum(brake,abs(vstop)/acceleration)
                poses.append(qstop+vstop*delay+np.sign(vstop)*(abs(vstop)*time-.5*acceleration*time*time))
            poses=np.asarray(poses)
            if np.any(poses<oracle.limits[:,0]+.06) or np.any(poses>oracle.limits[:,1]-.06):continue
            floor=floor_clearance(oracle,parts,poses)
            if floor<.045:continue
            # Freeze integer ROS durations FIRST, then integrate each velocity
            # trapezoid at exactly those durations. Float Duration.from_sec()
            # truncation can otherwise turn a valid ramp into a legacy linear
            # segment at the native guard's1nm integral tolerance.
            times_ns=np.unique(np.rint(samples*1e9).astype(np.int64));knots=[];position=q.copy();previous_v=None;previous_ns=None
            for ns in times_ns:
                v=profile(row,float(ns)*1e-9)[1]
                if previous_v is not None:position=position+.5*(previous_v+v)*float(ns-previous_ns)*1e-9
                knots.append(dict(t_ns=int(ns),t_s=float(ns)*1e-9,q=position.tolist(),v=v.tolist()))
                previous_v=v;previous_ns=ns
            row.update(trigger_phase_s=phase,trigger_phase_ns=round(phase*1e9),duration_s=duration,screened_floor_m=floor-1e-8,near_zero_subtype=near_subtype,
                knots=knots,screening_attempts=attempt+1)
            selected=row;break
        if selected is None:raise RuntimeError('No screened TB1 stimulus '+str(index))
        rows.append(selected)
        if len(rows)%10==0:print('TB1 enrolled',cohort,len(rows),'/',count,flush=True)
    result=dict(cohort=cohort,seed=seeds[cohort],rows=rows,source_pose_catalog='Actual successful frozen F0 physical paths plus independent±0.025rad perturbation. Peak>=1.8m/s stimuli use the initial3s pose subset to avoid long high-speed reference excursions near terminal joint limits. Targets fixed before pose screening.',
        physical_results_reused=False,reference_type='trajectory_msgs/JointTrajectory at actual tracker committed input',
        frozen_acceleration_rad_s2=ACCELERATION,target_domain_mps=2.5,geometry_sha256=geometry_sha,
        speed_note='Stimulus peak is pre-screened from collision-material directional FK. Qualification counts use newly measured physical speeds, never these requested values.',
        independent_seed=True,qualified=False)
    save(destination,result);return result

if __name__=='__main__':
    import sys
    from round24_common import allocation
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'viscdf_round23'))
    with allocation('offline TB2 fresh validation stimulus enrollment'):enroll(sys.argv[1])
