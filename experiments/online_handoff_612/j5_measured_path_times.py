"""Recheck the two registered observation paths with the frozen simulated-actuator envelope."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from j5_path_times import Scene,STUDY,TimeSearch,isolated_audit,rates,read,save_json,sha,sources
from certified_speed_profile import edge_profile
from oracle_path import lattice
from unified_margin import EDGES,LINKS


def support(model):
    rows={}
    for link in LINKS:
        m=model["links"][link];v=m["max_calibrated_speed_mps"]
        rows[link]=dict(maximum_speed_mps=v,static_r_m=m["r_m"][0],
             measured_bins=[i for i,r in enumerate(m["r_m"]) if r is not None],
             missing_inside_advertised_domain=[i for i,r in enumerate(m["r_m"]) if r is None and (not i or EDGES[i-1]<v)])
    return rows


def run(root):
    d=root/STUDY/"612_round10/j5";model=d/"gazebo/measured_brake_envelope.json";seal=read(d/"gazebo/freeze.json")
    if sha(model)!=seal["sha256"]:raise ValueError("The training-only frozen table differs")
    table=read(model)
    scene=Scene(root,"height_clutter");grid,registered,_=sources(root,scene,"observations",None)
    ref=read(d/"original_observation_routes.json")
    before={r["id"]:r for r in ref["selected_routes"]};rows={}
    result=dict(model_sha256=sha(model),training_trials=seal["training_trials"],simulation_only=True,
          map_sha256=ref["map_state_sha256"],support=support(table),
          scoped_to="Unchanged round-nine motion vertices and grid. The I2 native geometric prefix and brake verifier loaded the empirical J5 test table. These re-timings do not issue a signed command or measure an online execution.",
          physical_validation=(read(d/"gazebo/independent/assessment.json") if (d/"gazebo/independent/assessment.json").exists() else None),
          routes=rows)
    os.environ["CARE_TIME_OPTIMAL_CERT"]="true"
    try:
        audit=isolated_audit(scene,model)
        obj=TimeSearch(audit,grid,seed=620014,joint_limit=.46)
        result["native_geometry_library_sha256"]=audit.library_sha
    except (ValueError,RuntimeError) as exc:
        result["model_unavailable"]=str(exc);save_json(d/"measured_routes.json",result);return result
    for ent in registered:
        key=ent["id"];v=np.asarray(ent["vertices"]);orig=before[key]
        if ent["file_sha256"]!=orig["file_sha256"] or not np.array_equal(v,np.asarray(orig["vertices"])):
            raise ValueError("Original motion vertices changed")
        reference={k:x["native_waypoint_motion_s"] for k,x in orig["estimates"].items()}
        row=dict(original_and_hypothetical_s=reference,map_sha256=ref["map_state_sha256"],vertices=ent["vertices"],
                 verified_model_s=None,numerical_s=None,segments=None,failure=None,actual_lookup_bins={})
        rows[key]=row;bin_data={l:set() for l in LINKS};max_speed={l:0. for l in LINKS};t=0.
        for i,(a,b) in enumerate(zip(v,v[1:])):
            qs=lattice(a,b);bodies=obj.collision.body_pose(qs)
            for sample,(q,body) in enumerate(zip(qs,bodies)):
                issue=obj.collision.check(q,body,grid,audit.hold)
                if issue:
                    row["failure"]=dict(stage="static_geometry",segment=i,sample=sample,q=q.tolist(),detail=issue);break
            if row["failure"]:break
            try:
                _,speed,timing,unit=edge_profile(a,b,audit.table,audit.distances,obj.cap,.5,.02,lambda:None)
            except (ValueError,RuntimeError) as exc:
                try:detail=json.loads(str(exc))
                except ValueError:detail=str(exc)
                row["failure"]=dict(stage="speed_profile",segment=i,detail=detail);break
            for l in LINKS:
                vals=speed*float(np.abs(unit)@audit.table.rows[l][0])
                max_speed[l]=max(max_speed[l],float(np.max(vals)))
                bin_data[l].update(np.searchsorted(EDGES,vals).tolist())
            t+=float(timing[-1])
        row["actual_lookup_bins"]={l:dict(indices=sorted(bin_data[l]),peak_planned_speed_mps=max_speed[l],cap_mps=audit.table.rows[l][1]) for l in LINKS}
        if row["failure"]:continue
        row["numerical_s"]=t
        try:
            parts=obj.certify(v,max_evaluated_s=420.)
            row["verified_model_s"]=sum(float(p["prefix_s"]) for p in parts);row["segments"]=len(parts)
            row["fraction_faster_than_original"]=rates(reference["empirical"],row["verified_model_s"])
        except (ValueError,RuntimeError) as exc:
            row["failure"]=dict(stage="native_continuous_prefix_and_brake",detail=str(exc))
    if rows and all(r["verified_model_s"] is not None for r in rows.values()):
        old=sum(r["original_and_hypothetical_s"]["empirical"] for r in rows.values())
        new=sum(r["verified_model_s"] for r in rows.values())
        result["both_routes"]=dict(original_s=old,frozen_empirical_s=new,fraction_faster_than_original=rates(old,new))
    save_json(d/"measured_routes.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",required=True,type=Path)
    a=p.parse_args();m=run(a.workspace.resolve())
    print([(k,v["verified_model_s"],v["failure"]) for k,v in m["routes"].items()],flush=True)
