"""Check exact native/Python rows, signed polynomial phases, and hard speed rejection."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from brake_start_trials import MODEL,STUDY,read
from calibrate_tracking_envelope import save_json,sha
from replay_f3_braking_decision import build
W=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(W/"src/egocentric_arm_planner/scripts"))
from phase_envelope import PHASES,PhaseEnvelope,signed_phase_spans,covering_final_hold
from unified_margin import JOINTS,LINKS,UnsupportedSpeed


def verify(binary,model,g1,urdf):
    phase_model=PhaseEnvelope.load(model,urdf,JOINTS)
    bits={p:1<<i for i,p in enumerate(PHASES)}
    rng=np.random.default_rng(618292)
    commands,known=[],[]
    for link in LINKS:
        cap=phase_model.rows[link]["max_calibrated_speed_mps"]
        limits=(*phase_model.edges,cap)
        speeds=[0.,*rng.uniform(0.,cap*1.09,200)]
        speeds+= [float(x) for e in limits for x in (np.nextafter(e,0.),e,np.nextafter(e,float("inf")))]
        for p in PHASES:
            for speed in speeds:
                commands.append(f"lookup {link} {bits[p]} {speed!r}")
                try:
                    row=phase_model.at_speed(link,speed,p)
                except UnsupportedSpeed:
                    row=None
                known.append(row)
    cases=[read(g1.parent/"main/trials/0000.json")["reference_knots"]]
    for moving in (True,False):
        u=np.array([.8,.4,-.12,0.,0.,0.,0.]) if moving else np.zeros(7)
        v=np.array([.4,.8,.12,0.,0.,0.,0.]) if moving else np.zeros(7)
        q=np.zeros(7)
        path=[dict(t_s=0.,q=q.tolist(),v=u.tolist())]
        for t,a,b in ((1.,u,v),(2.,v,np.zeros(7)),(2.05,np.zeros(7),np.zeros(7)),(3.,np.zeros(7),np.zeros(7))):
            q=q+(t-path[-1]["t_s"])*(a+b)*.5
            path.append(dict(t_s=t,q=q.tolist(),v=b.tolist()))
        cases.append(path)
    # A linear-position fallback with both reported knot velocities zero can
    # still exceed the domain strictly between those two knots.
    q=[0.]*7
    cases.append([dict(t_s=0.,q=q,v=q),dict(t_s=.001,q=[.1]*7,v=q)])
    cases.append([dict(t_s=0.,q=q,v=q),dict(t_s=1.,q=q,v=q)])
    for path in cases:
        commands.append("trajectory "+str(len(path)))
        for p in path:
            commands.append(" ".join(map(str,[p["t_s"],*p["q"],*p["v"]])))
    commands.append("geometry")
    # Native test binaries use the same archived runtime libraries as the launched tracker.
    old_run=g1.parents[3]/"baseline/fixed/runtime/devel/lib"
    env=dict(os.environ)
    env["CARE_TRACKING_ENVELOPE_FILE"]=str(g1.parents[2]/"612_round5/e1/tracking_envelope.json")
    env["LD_LIBRARY_PATH"]=str(old_run)+":"+env.get("LD_LIBRARY_PATH","")
    proc=subprocess.run([binary,urdf,g1,model],input="\n".join(commands)+"\n",text=True,
                        capture_output=True,check=True,env=env)
    out=iter([l.split() for l in proc.stdout.splitlines() if l.startswith(("row ","outside","schedule ","span ","terminal ","phase_geometry ","issued_controls "))])
    accepted=0
    for row in known:
        emitted=next(out)
        if row is None:
            assert emitted==["outside"]
        else:
            assert emitted[0]=="row" and tuple(map(float.fromhex,emitted[1:]))==tuple(row)
            accepted+=1
    curve_results=[]
    for path in cases:
        head=next(out)
        assert head[0]=="schedule"
        native=[next(out) for _ in range(int(head[1]))]
        py=signed_phase_spans(path,phase_model.t_settle_s,phase_model.t_start_s)
        assert len(native)==len(py)
        for obs,(lo,hi,roles) in zip(native,py):
            assert np.allclose([float.fromhex(obs[1]),float.fromhex(obs[2])],[lo,hi],rtol=0.,atol=1.1e-9)
            assert int(obs[3])==sum(bits[p] for p in roles)
        end=path[-1]["t_s"];late=end+2*phase_model.t_settle_s
        tail=[sum(bits[p] for p in covering_final_hold(path,lo,hi,phase_model.t_settle_s,phase_model.t_start_s))
              for lo,hi in ((end-.0001,end+.0001),(late,late+.001))]
        extra=next(out)
        assert extra[0]=="terminal" and list(map(int,extra[1:]))==tail
        curve_results.append(dict(signed_spans=len(native),within_all_speed_caps=head[2]=="1"))
    assert curve_results[-1]["within_all_speed_caps"] and not curve_results[-2]["within_all_speed_caps"]
    geometry={}
    assert next(out)==["issued_controls","2","1","1"]
    for p in PHASES:
        line=next(out)
        assert line[0]=="phase_geometry" and int(line[1])==bits[p]
        accepted,denied,unavailable,mismatches,open_signed,open_monitored=map(int,line[2:])
        assert not mismatches and denied and open_signed==open_monitored==1
        geometry[p]=dict(random_physical_poses=250,signed=accepted,monitor_veto=denied,
                         unsupported=unavailable,signed_then_denied=mismatches,
                         open_grid_signed_and_allowed=bool(open_signed and open_monitored))
    assert next(out,None) is None
    finite=sum(row is not None for row in known)
    return dict(native_lookup_queries=len(known),bitwise_equal_supported=finite,
                identical_unsupported=len(known)-finite,continuous_path_tests=curve_results,
                same_grid_phase_geometry=geometry,
                issued_geometry=dict(local_and_remote_fixed_accepted=2,wrong_target_veto=1,stale_history_unresolved=1),
                model_sha256=sha(model),native_sha256=sha(binary),K2=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",required=True,type=Path)
    p.add_argument("--model",type=Path);p.add_argument("--compile-only",action="store_true")
    a=p.parse_args();root=a.workspace.resolve();out=root/STUDY/"612_round8/h2"
    bdir=out/"native";bdir.mkdir(exist_ok=True,parents=True)
    binary,metadata=build(root,bdir,Path(__file__).resolve().with_name("test_phase_envelope_native.cpp"))
    save_json(bdir/"build.json",metadata)
    if not a.compile_only:
        result=verify(binary,a.model or out/"phase_envelope.json",root/STUDY/"612_round7/g1/v3_age50_brake_start.json",
                      W/MODEL)
        save_json(out/"native_phase_parity.json",result)
        print(result)
