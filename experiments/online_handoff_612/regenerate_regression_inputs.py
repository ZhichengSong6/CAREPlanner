"""Regenerate equivalent replacement-spec and stable-seed inputs from recorded simulation.

The dependency cycle and the short counterfactual probe belong to the offline
test. Recorded tokens, measurements, sensor geometry and raw tracker rows retain
their original identities. No candidate in this fixture is an execution receipt.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/"src/care_visibility_cdf/scripts"))
SOURCE=Path("outputs/phase_e_cdf25mm_ab_20261029/fixed/runtime/CAREPlanner_C5_RESULT_phase_e_goal_007_cdfab_s1_nonblock_new.zip")
R3=Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round3/window_inputs")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(z, name):
    lines=z.read("run/"+name+".csv").decode().splitlines()
    begin=next((i for i,l in enumerate(lines) if l.startswith("%time,")),len(lines))
    return [r for r in csv.DictReader(lines[begin:]) if r.get("%time","").isdigit()]


def save(path, obj):
    def arrays(x):
        return x.tolist() if isinstance(x,np.ndarray) else x.item()
    path.write_text(json.dumps(obj,indent=2,default=arrays,allow_nan=False)+"\n")


def stable(root):
    from candidate_replacement_runtime import StableGenerationSeed
    paths=list(sorted((root/R3).glob("c613*/baseline/fixed/runtime/*.zip")))
    for directory in sorted((root/"outputs").glob("phase_e*202610*")):
        paths.extend(sorted(directory.rglob("CAREPlanner_C5_RESULT*.zip")))
    for controlled_grant in (False,True):
        result=find_stable(root,paths,StableGenerationSeed,controlled_grant)
        if result:return result
    raise ValueError("No recorded interval matched the original suspended VBC hold.")


def find_stable(root,paths,gate_type,controlled_grant):
    for path in paths:
        with ZipFile(path) as z:
            if "run/tracker_summary.csv" not in z.namelist():continue
            trackers=rows(z,"tracker_summary")
            inactive=next((r["field.data"] for r in trackers if r["field.data"].startswith("TRACKER active=0 ")),None)
            holds=[r for r in trackers if "source=external_vbc_hold" in r["field.data"] and "active=1 " in r["field.data"]]
            if not inactive or not holds:continue
            if controlled_grant:
                grants=[dict(r,**{"%time":str(int(r["%time"])-100_000_000)}) for r in holds
                        if any("source=active_trajectory" in a["field.data"] and
                           int(r["%time"])-300_000_000<int(a["%time"])<int(r["%time"]) for a in trackers)]
            else:
                if "run/candidate_replacement_grant.csv" not in z.namelist():continue
                grants=[r for r in rows(z,"candidate_replacement_grant") if " granted=1 " in r["field.data"]]
            joints=rows(z,"joint_states")
            for grant in grants:
                start=int(grant["%time"])
                events=[]
                for r in joints:
                    t=int(r["%time"])
                    if start-115_000_000<=t<=start+2_000_000_000:
                        events.append([t,0,int(r["field.header.stamp"]),[float(r["field.position"+str(i)]) for i in range(7)]])
                for r in trackers:
                    t=int(r["%time"])
                    if start-115_000_000<=t<=start+2_000_000_000:
                        events.append([t,1,t,r["field.data"]])
                gate=gate_type()
                for t,kind,stamp,arg in sorted(events,key=lambda e:e[:2]):
                    now=t/1e9
                    if kind:gate.observe_tracker(arg,now)
                    else:gate.observe_measured(arg,stamp/1e9)
                    ok,detail=gate.ready(now,start/1e9)
                    if not ok:continue
                    if detail["tracker"]["active"] and detail["tracker"]["source"]=="external_vbc_hold":
                        return dict(archive=str(path.relative_to(root)),archive_sha256=digest(path.read_bytes()),
                                    grant=grant,controlled_grant=controlled_grant,granted_ns=start,first_ready_ns=t,raw_inactive_tracker=inactive,
                                    events=sorted((e for e in events if e[0]<=t),key=lambda e:e[:2]),
                                    member_sha256={n:digest(z.read("run/"+n+".csv")) for n in (
                                        "tracker_summary","joint_states","candidate_replacement_grant")
                                        if "run/"+n+".csv" in z.namelist()})
                    break


def replacement(root):
    import torch
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from observation_identity import observation_token
    import yaml
    torch.set_num_threads(1)
    path=root/SOURCE
    with ZipFile(path) as z:
        pairs={n:next(v for v in z.namelist() if "/c46_obligation_%03d_"%n in v) for n in (1,6)}
        traces={}
        for n, member in pairs.items():
            recorded=json.loads(z.read(member))
            t={k:recorded[k] for k in ("active_set_points_xyz","q_vis","q_zero","q_vis_joint_mask",
                                       "per_sensor_selected_sensor_id","observation_token","generation_event_id")}
            ob=dict(t,id=n,points=t["active_set_points_xyz"])
            assert observation_token(ob)==t["observation_token"]
            traces[str(n)]=t
        points=np.array(t["active_set_points_xyz"])
        cfg=recorded["per_sensor_hybrid"]["config"]
        ck=REPO/"src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt"
        assert digest(ck.read_bytes())==cfg["checkpoint_sha256"]
        limits=yaml.safe_load((REPO/"src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml").read_text())["mpc"]["joint_position_limits"]
        keys=["joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"]
        urdf=REPO/"src/arm_description/urdf"
        runtime=PerSensorVisibilityRuntime(str(ck),str(urdf/"Arm.urdf"),str(urdf/"Arm_with_self_filter_collision.urdf"),
                  torch.device("cpu"),[limits[k]["lower"] for k in keys],[limits[k]["upper"] for k in keys],
                  **{k:cfg[k] for k in ("projection_iters","projection_damping","projection_epsilon_f",
                     "projection_max_step_norm","root_refine_iters","root_tolerance_f","branch_ascent_steps",
                     "branch_step_size","branch_max_step_norm","branch_fallback_ascent_steps","require_primitive_los")})
        joints=rows(z,"joint_states")
        jq=np.array([[float(r["field.position"+str(i)]) for i in range(7)] for r in joints])
        jt=np.array([int(r["field.header.stamp"]) for r in joints])
        query={int(r["field.header.stamp"]):r for r in rows(z,"local_gcdf_query")}
        witness=z.read("run/local_witness_selector_diagnostics.csv").decode()
        for line in z.read("run/local_planner_summary.csv").decode().splitlines():
            if "event=cdf_query_armed " not in line or t["observation_token"] not in line: continue
            ns=int(re.search(r"\bquery_stamp_ns=(\d+)",line)[1])
            maps=re.findall(r"\bquery_stamp_ns=%d map_stamp_ns=(\d+)"%ns,witness)
            if ns not in query or len(set(maps))!=1:continue
            q=[float(query[ns]["field.points0.positions"+str(i)]) for i in range(7)]
            exact=np.flatnonzero((np.max(abs(jq-q),axis=1)<1e-12)&(jt<=ns))
            if not len(exact): continue
            branch=runtime._optimize_branch(torch.tensor(points,dtype=torch.float32),torch.tensor([q],dtype=torch.float32),7)
            geom=runtime._candidate_geometry(points,branch["q_candidate"],7)
            delta=np.asarray(branch["q_candidate"])-q
            if not geom["accepted"] or max(abs(np.asarray(branch["q_candidate"])-t["q_vis"]))<=.01:continue
            # Sample the original 0.03 rad diagnostic displacement in isolation.
            steps=np.array(q)+np.linspace(0,min(1.,.03/max(abs(delta))),7)[:,None]*delta
            prefix=[runtime._candidate_geometry(points,x,7)["min_conservative_g"] for x in steps]
            return dict(archive=str(SOURCE),archive_sha256=digest(path.read_bytes()),
                        equivalents="Recorded O1/O6 poses, exact query/measurement/map, CPU R1/S7 reprojection; synthetic dependency cycle. Partial optical check only.",
                        member_sha256={n:digest(z.read(n)) for n in [*pairs.values(),"run/local_gcdf_query.csv",
                                      "run/local_witness_selector_diagnostics.csv","run/local_planner_summary.csv","run/joint_states.csv"]},
                        traces=traces,snapshot=dict(label="case007_equivalent",query_stamp_ns=ns,
                          measured_stamp_ns=int(jt[exact[-1]]),map_stamp_ns=int(maps[0]),measured_q=q),
                        branch={k:branch[k] for k in ("q_zero","q_candidate")},geometry=geom,
                        checkpoint_sha256=cfg["checkpoint_sha256"],segment=dict(experiments=[dict(label="S7_first_0.03",
                           prefix_brake_hold=dict(execution_authorized=False,complete_map_gcdf_vbc="NOT_RUN"),
                           measured_start=q,sampled_candidate_q=steps,frame_geometry_margin_m=prefix)]))
    raise ValueError("No exact post-O6 measured query yielded a distinct accepted S7 proposal")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/"stable.json",stable(a.workspace.resolve()))
    save(a.out/"replacement.json",replacement(a.workspace.resolve()))
