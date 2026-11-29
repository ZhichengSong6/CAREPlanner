"""Reproduce held-pose material errors from signed targets, first native stop and full ODE states."""
import argparse
from pathlib import Path

import numpy as np
from brake_start_trials import MODEL,STUDY,read
from calibrate_tracking_envelope import displacements,save_json
from h2_phase_measurement import LINKS,W,geometry,native_stop,series


def report(root,out,partition):
    durations=read(out/"phase_durations.json")
    g,solid=geometry(W/MODEL)
    verified=[];early=[];short=[];mx={l:0. for l in LINKS}
    for co in (partition,partition+"_long"):
        for path in sorted((out/co/"trials").glob("*.json")):
            rec=read(path)
            if rec["kind"]!="planned_stop":
                continue
            rec,rt,ref,_,phy=series(root,out/co,path)
            stop=native_stop(rec)
            signed=rec["reference_knots"][-2]
            terminal=rec["begin_ros_ns"]+round(signed["t_s"]*1e9)
            until=stop["trigger_ns"]
            evidence=dict(cohort=co,index=rec["index"],terminal_ns=terminal,**stop)
            if until<=terminal:
                early.append(evidence)
                continue
            qgoal=np.array(signed["q"])
            # Use the real fixed-reference issue, including a sample that
            # remains the last applied reference for the entire short tail.
            fixed=(np.max(np.abs(ref[:,1:8]-qgoal),axis=1)<=1e-8)&(np.max(np.abs(ref[:,8:]),axis=1)<=1e-10)
            i0=np.flatnonzero((rt>=terminal)&(rt<until)&fixed)
            if not len(i0):
                short.append(dict(evidence,reason="fixed_reference_never_issued"));continue
            first=int(rt[i0[0]])+round(durations["T_settle_s"]*1e9)
            keep=(phy["ns"]>=first)&(phy["ns"]<until)
            if not np.any(keep):
                short.append(evidence)
                continue
            t=phy["ns"][keep]
            selected=(rt>=rt[i0[0]])&(rt<until)
            last=np.searchsorted(rt,t,'right')-1
            if not fixed[selected].all() or (t-rt[last]).max()>50_000_000:
                raise ValueError("Native fixed terminal reference not issued: "+str(path))
            native=[r for r in rec["tracker"] if int(rt[i0[0]])<=r[0]<until]
            if not native or any(r[1]!=rec["execution_stamp_ns"] or r[2]!="EXECUTING" or r[4]!="active_trajectory" for r in native):
                raise ValueError("A held target requires its executing owner continuously")
            pos=g.poses(LINKS,np.vstack([qgoal,phy["q"][keep],phy["post_q"][keep]]))
            worst={}
            for link in LINKS:
                lo,up=displacements(np.broadcast_to(pos[link][0],pos[link][1:].shape),pos[link][1:],solid[link])
                k=int(np.argmax(up))
                worst[link]=dict(upper_m=float(up[k]),lower_m=float(lo[k]),stamp_ns=int(t[k%len(t)]),
                                 ode_side="pre" if k<len(t) else "post")
                mx[link]=max(mx[link],worst[link]["upper_m"])
            verified.append(dict(evidence,fixed_reference_first_issued_ns=int(rt[i0[0]]),first_ns=int(t[0]),last_ns=int(t[-1]),samples=len(t),
                                 per_link_max_material_displacement=worst))
    return dict(dataset=partition,T_settle_s=durations["T_settle_s"],enrolled_planned_stops=len(verified)+len(early)+len(short),
          observed_fixed_goal_windows=len(verified),physical_frames=sum(r["samples"] for r in verified),
          preempted_endpoints=early,shorter_than_T_settle=short,
          link_max_e_m=mx,h_plus_1p2e_m={l:.005+1.2*v for l,v in mx.items()},held=verified)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--dataset",choices=("training","independent"),default="training")
    a=p.parse_args();root=a.workspace.resolve();out=root/STUDY/"612_round8/h2"
    result=report(root,out,a.dataset)
    save_json(out/("held_endpoint_observations.json" if a.dataset=="training" else "independent_held_endpoints.json"),result)
    print({k:v for k,v in result.items() if k not in ("held","preempted_endpoints","shorter_than_T_settle")},flush=True)
