"""Fresh stock-F0 same-material tracking errors; no table fitting or retiming."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from common import ROOT,WORKTREE,OUT,JOINTS,sha,save


def measure(tag):
    from brake_start_envelope import geometry
    from calibrate_tracking_envelope import displacements
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text());run=Path(result['raw_run_directory'])
    source=run/'low_level_reference_state.csv'
    with source.open() as f:
        ref=[(int(r['field.header.stamp']),*[float(r['field.position'+str(j)]) for j in range(7)],
               *[float(r['field.velocity'+str(j)]) for j in range(7)]) for r in csv.DictReader(f)]
    refs={int(r[0]):r for r in ref};ref=np.array([refs[t] for t in sorted(refs)],float)
    with np.load(folder/'physical_distances.npz') as z:t=z['t_ns'].copy();q=z['q'].copy()
    ix=np.searchsorted(ref[:,0].astype(np.int64),t,'right')-1;age=np.where(ix>=0,t-ref[np.maximum(ix,0),0],np.inf)
    valid=(ix>=0)&(age<=50_000_000);ref=ref[np.maximum(ix,0)];qref=ref[:,1:8];dqref=ref[:,8:15]
    model=WORKTREE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf';g,solids=geometry(model)
    table=json.loads((OUT/'B3/brake_table_B3.json').read_text());nodes=np.array(table['speed_upper_mps']);links=list(table['links'])
    rows={l:dict(samples=0,lower_max_m=0.,upper_max_m=0.,definite_e_failures=0,upper_not_covered_samples=0,worst=None) for l in links}
    for lo in range(0,len(q),256):
        good=valid[lo:lo+256];at=t[lo:lo+256][good];a=qref[lo:lo+256][good];b=q[lo:lo+256][good];v=dqref[lo:lo+256][good]
        if not len(at):continue
        poses=g.poses(links,np.vstack((a,b)))
        for link in links:
            tab=table['links'][link];r=rows[link];first,last=np.split(poses[link],2)
            lower,upper=displacements(first,last,solids[link]);speed=abs(v)@np.array(tab['lever_m']);bins=np.searchsorted(nodes,speed)
            allowed=np.array(tab['e_m'])[np.minimum(bins,len(nodes)-1)];outside=bins>=len(nodes);allowed[outside]=-np.inf
            failure=lower>allowed+1e-10;not_covered=upper>allowed+1e-10
            r['samples']+=len(at);r['definite_e_failures']+=int(failure.sum());r['upper_not_covered_samples']+=int(not_covered.sum())
            r['lower_max_m']=max(r['lower_max_m'],float(lower.max()));r['upper_max_m']=max(r['upper_max_m'],float(upper.max()))
            k=int(np.argmax(upper-allowed))
            if r['worst'] is None or upper[k]-allowed[k]>r['worst']['deficit_upper_m']:
                r['worst']=dict(sim_ns=int(at[k]),reference_stamp_ns=int(ref[lo:lo+256][good][k,0]),
                    reference_age_ns=int(at[k]-ref[lo:lo+256][good][k,0]),q_reference=a[k].tolist(),q_actual=b[k].tolist(),
                    dq_reference=v[k].tolist(),speed_bound_mps=float(speed[k]),bin=int(bins[k]),
                    measured_lower_m=float(lower[k]),measured_upper_m=float(upper[k]),allowed_e_m=float(allowed[k]),
                    deficit_upper_m=float(upper[k]-allowed[k]))
    info=dict(tag=tag,controller='Frozen ROS stock velocity_controllers',table_sha256=sha(OUT/'B3/brake_table_B3.json'),
        rows=rows,physical_pre_post_samples=len(t),source_missing_or_stale_samples=int((~valid).sum()),
        all_observed_samples_upper_covered=not np.any(~valid) and all(r['upper_not_covered_samples']==0 for r in rows.values()),
        any_definite_lower_violation=any(r['definite_e_failures'] for r in rows.values()),
        scope='Every1ms pre/post material state against latest issued reference header not later than that state, age<=50ms; exact box vertices and cylinder surface samples with sagitta upper. No nominal interpolation or future reference substitution.',
        reference_csv_sha256=sha(source),physics_sha256=sha(folder/'physics.bin'))
    save(folder/'fresh_F0_tracking_error.json',info)
    print(tag,[(l,round(1000*r['upper_max_m'],3),r['definite_e_failures']) for l,r in rows.items()],flush=True)


if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+');a=p.parse_args()
    for tag in a.tags:measure(tag)
