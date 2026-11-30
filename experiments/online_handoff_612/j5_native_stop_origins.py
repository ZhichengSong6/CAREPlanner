"""Adjudicate registered stop requests that a previously issued native guard preempted."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json

from brake_start_trials import KINDS,MODEL,RobotGeometry,design,read,screen_design
from calibrate_tracking_envelope import save_json,sha
from j1_brake_holdout import motion_key
from j5_gazebo_calibration import W,directory,immutable


def adjudicate(r):
    requested=r["trigger_ros_ns"];owner=r["execution_stamp_ns"]
    events=[x for x in r["tracker"] if x[1]==owner and x[2] in ("STOPPING","STOPPED_HOLD")]
    if not events or events[0][0]>=requested:return r,"registered_request"
    t,_,_,_,cause=events[0]
    curve=r.get("actuator_hard_brake_curve") or {}
    if (cause!="primitive_tracking_envelope_hold" or curve.get("owner")!=owner or
            not t<=curve["applied_ns"]<requested or curve.get("source")!="/gazebo"):
        raise ValueError("An earlier native stop lacks matched physical actuation and cause")
    return dict(r,registered_trigger_ros_ns=requested,registered_trigger_phase_s=r["trigger_phase_s"],
                trigger_ros_ns=t,trigger_phase_s=(t-r["begin_ros_ns"])*1e-9,
                trigger_path="native_tracker/primitive_tracking_envelope_hold",
                native_stop_adjudication="earlier guard verified by native state and actual matching actuator"),cause


def cohorts(d,cohort):
    yield d/cohort
    if cohort=="main":
        for extra in sorted((d/"supplement").glob("batch*/main")):
            yield extra


def inventory(d,cohort):
    items=[]
    for folder in cohorts(d,cohort):
        rows={x["index"]:x for x in read(folder/"design.json")["rows"]}
        for file in sorted((folder/"trials").glob("*.json")):
            raw=read(file);corrected,origin=adjudicate(raw);idx=raw["index"]
            items.append(dict(folder=folder,file=file,index=idx,design=rows[idx],origin=origin,
                              normalized=corrected))
    if len(items)!=len(set(x["index"] for x in items)):raise ValueError("Duplicate physical trial index")
    return items


def enroll(root):
    d=directory(root)
    if any((d/"independent/trials").glob("*.json")):raise ValueError("No enrollment change after holdout exposure")
    base=read(d/"main/design.json");allrows=inventory(d,"main")
    if len(allrows)<len(base["rows"]):raise ValueError("Original training incomplete")
    for folder in cohorts(d,"main"):
        if len(list((folder/"trials").glob("*.json")))!=len(read(folder/"design.json")["rows"]):
            return folder.parent
    groups=Counter((r["kind"],r["requested_tier"]) for r in base["rows"])
    observed=Counter((x["design"]["kind"],x["design"]["requested_tier"]) for x in allrows if x["origin"]=="registered_request")
    missing=list((groups-observed).elements())
    if not missing:return None
    batch=len(list((d/"supplement").glob('batch*/main')))+1
    path=d/"supplement"/("batch%02d"%batch);co=path/"main"
    seed=6205301+batch*23
    draw=design(root,W,co/"design.json",max(20,5*len(missing)),seed,"main")
    screen_design(draw,RobotGeometry(W/MODEL));existing={motion_key(x["design"]) for x in allrows}
    reserved=[]
    for kind,tier in missing:
        row=next(x for x in draw["rows"] if x["kind"]==kind and x["requested_tier"]==tier and motion_key(x) not in existing)
        existing.add(motion_key(row));reserved.append(dict(row,index=len(allrows)+len(reserved),split="train",post_stop_hold_s=.18))
    draw.update(schema=base["schema"],rows=reserved)
    immutable(co/"design.json",draw)
    evidence=[dict(index=x["index"],kind=x["design"]["kind"],tier=x["design"]["requested_tier"],source=x["origin"],
                   requested_ns=x["normalized"]["registered_trigger_ros_ns"],native_stop_ns=x["normalized"]["trigger_ros_ns"],
                   actuator_ns=x["normalized"]["actuator_hard_brake_curve"]["applied_ns"],raw_trial_sha256=sha(x["file"]))
              for x in allrows if x["origin"]!="registered_request"]
    immutable(path/"enrollment.json",dict(seed=seed,original_sha256=sha(d/"main/design.json"),design_sha256=sha(co/"design.json"),
            still_unexposed_independent=not any((d/"independent/trials").glob("*.json")),
            sources=evidence,rows=[dict(index=x["index"],kind=x["kind"],tier=x["requested_tier"]) for x in reserved],
            rule="Append exactly the missing registered class and requested tier using the original screened generator. Retain every preempted native guard as a physical brake, measured from its earlier actual trigger."))
    return path


def verified_extension(root,out,cohort):
    d=directory(root);out=out.resolve()
    if cohort!="main" or out.parent!=d/"supplement" or not out.name.startswith("batch"):
        raise ValueError("Unknown J5 supplemental plant")
    a=read(out/"enrollment.json")
    if (a["original_sha256"]!=sha(d/"main/design.json") or a["design_sha256"]!=sha(out/cohort/"design.json") or
            not a["still_unexposed_independent"] or any((d/"independent/trials").glob("*.json"))):
        raise ValueError("Supplemental enrollment is not the original pre-exposure enrollment")
    from j5_gazebo_calibration import NATIVE
    prefix=root/NATIVE;bundle=read(prefix/"build.json");training=read(d/"main/pre_exposure.json")
    if sha(prefix/"build.json")!=training["build"] or any(sha(prefix/"lib"/f)!=v for f,v in bundle["artifacts"].items()):
        raise ValueError("J5 supplemental actuator differs from original physical training control")
    immutable(out/cohort/"pre_exposure.json",dict(enrollment_sha256=sha(out/"enrollment.json"),**training))
    return prefix


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",required=True,type=Path)
    a=p.parse_args();print(enroll(a.workspace.resolve()))
