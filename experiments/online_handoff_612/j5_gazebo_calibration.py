"""Enroll, fit and independently validate a private, scoped 50% simulated actuator brake."""
import argparse
import collections
import csv
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
import inspect
from pathlib import Path
import time

import numpy as np

from audit_g2_material import audit
from brake_start_envelope import fit,measure
from brake_start_trials import EDGES,KINDS,MODEL,STUDY,RobotGeometry,design,screen_design,read
from calibrate_tracking_envelope import save_json,sha
from j1_brake_holdout import motion_key,stop_evidence,unique_sources
from refit_g2_measured_braking import adjust
from round9_physical_sources import LINKS,Trial,W

SCHEMA="care_j5_gazebo_hard_brake_v1"
COHORT={"main":(6205101,200),"independent":(6205191,70)}
NATIVE=".runtime_tmp/c620_j5_native"


def immutable(path, payload):
    if path.exists() and read(path)!=payload:raise ValueError("Frozen J5 input changed: "+str(path))
    if not path.exists():save_json(path,payload)


def directory(root):
    return root/STUDY/"612_round10/j5/gazebo"


def enroll(root):
    out=directory(root); hashes={}; all_keys=set()
    for cohort,(seed,per_kind) in COHORT.items():
        path=out/cohort/"design.json"
        if path.exists():
            trial=read(path)
        else:
            trial=design(root,W,path,per_kind,seed,cohort)
            trial["schema"]=SCHEMA;screen_design(trial,RobotGeometry(W/MODEL))
            for row in trial["rows"]:
                row["split"]="train" if cohort=="main" else "external"
                row["post_stop_hold_s"]=.18
            immutable(path,trial)
        kinds=collections.Counter(x["kind"] for x in trial["rows"])
        if trial["seed"]!=seed or kinds!=dict.fromkeys(KINDS,per_kind) or trial["schema"]!=SCHEMA:
            raise ValueError("Unexpected J5 enrollment")
        for row in trial["rows"]:
            key=motion_key(row)
            if key in all_keys:raise ValueError("Repeated trial stimulus")
            all_keys.add(key)
        hashes[cohort]=sha(path)
    immutable(out/"registered.json",dict(schema=SCHEMA,design_sha256=hashes,fraction=.5,jerk_ramp_s=.05,
          control_classes=list(KINDS),calibration_per_class=200,independent_per_class=70,
          independent_total=210,physics_step_s=.001,source_age_s=.05,
          fallback_class="Any missing or mismatched real actuator curve is a failed hard-brake exposure. Retain it.",
          schedule="Private Gazebo after J1 completes. Characterization only; never substitute for the deployed task safety model."))


def method_identity():
    functions=(command_match,physical_row,assess,stop_evidence,audit,adjust,fit,measure)
    return {f.__module__+"."+f.__name__:hashlib.sha256(inspect.getsource(f).encode()).hexdigest()
            for f in functions}


def check_collect(root,out,cohort):
    if out.resolve()!=directory(root).resolve():
        from j5_native_stop_origins import verified_extension
        return verified_extension(root,out,cohort)
    if cohort not in COHORT:raise ValueError("Unknown physical cohort")
    reg=read(out/"registered.json");prefix=root/NATIVE;build=read(prefix/"build.json")
    if sha(out/cohort/"design.json")!=reg["design_sha256"][cohort]:raise ValueError("Unregistered stimuli")
    for filename,digest in build["artifacts"].items():
        if sha(prefix/"lib"/filename)!=digest:raise ValueError("Changed J5 executable")
    for file,digest in build["sources"].items():
        if sha(W/file)!=digest:raise ValueError("Changed active controls after build: "+file)
    method_path=out/"method_preregistration.json"
    immutable(method_path,dict(sha256_by_function=method_identity(),stimuli_sha256=sha(out/"registered.json")))
    start=dict(build=sha(prefix/"build.json"),registered_sha256=sha(out/"registered.json"),
               scored_with=sha(method_path),
               fraction=reg["fraction"],design_sha256=reg["design_sha256"][cohort])
    if cohort=="independent":
        freeze=read(out/"freeze.json")
        if freeze["sha256"]!=sha(out/"measured_brake_envelope.json") or freeze["training_trials"]<600 or any(
                freeze.get("registered_actual_counts",{}).get(kind,0)<200 for kind in KINDS):
            raise ValueError("A physical 600-trial training-only freeze is required")
        start["model_sha256"]=freeze["sha256"]
        start["native_trigger_amendment"]=sha(out/"native_trigger_amendment.json")
    receipt=out/cohort/"pre_exposure.json"
    if receipt.exists() and read(receipt)!=start:
        old=read(receipt)
        session_logs=list((out/cohort/"sessions").glob("*/trials.log"))
        metadata=[read(f.parent/"provenance.json") for f in session_logs]
        if (cohort!="main" or not session_logs or any((out/cohort/"trials").glob("*.json")) or
            {k:v for k,v in old.items() if k!="build"}!={k:v for k,v in start.items() if k!="build"} or
            any("RuntimeError: Watchdog controller not active" not in f.read_text(errors="replace") for f in session_logs) or
            any(x.get("build_sha256")!=old["build"] for x in metadata)):
            raise ValueError("A J5 control revision cannot alter an exposed cohort")
        immutable(out/cohort/"pre_exposure_revisions"/(old["build"]+".json"),old)
        immutable(out/cohort/"pre_exposure_revisions"/(start["build"]+"_reason.json"),dict(
            old=old["build"],new=start["build"],captured_trials=0,prior_startup_logs={str(f):sha(f) for f in session_logs},
            reason="Gazebo's versioned system executable resolves through the distribution symlink; compare OS inode."))
        save_json(receipt,start)
    else:
        immutable(receipt,start)
    return prefix


def command_match(record, controls):
    curve=record.get("actuator_hard_brake_curve")
    if not curve:return dict(qualified=False,reason="no_actuator_hard_brake_receipt")
    source=int(curve["start_ns"]);applied=int(curve["applied_ns"]);settled=record["settled_native_ros_ns"]
    if (curve["owner"]!=record["execution_stamp_ns"] or curve["source"]!="/gazebo" or
            not record["trigger_ros_ns"]<=applied<=settled or not 0<applied-source<=20000000):
        return dict(qualified=False,reason="unmatched_actuator_apply_time_or_owner")
    points=curve["knots"];offset=np.array([row["offset_ns"] for row in points])
    qs=np.array([row["q"] for row in points]);vs=np.array([row["dq"] for row in points]);acc=np.array([row["ddq"] for row in points])
    if not (len(offset)>0 and offset[0]==0 and np.all(np.diff(offset)>0) and np.all(vs[-1]==0) and np.all(acc[-1]==0)):
        return dict(qualified=False,reason="malformed_actuator_curve")
    samples=controls["plugin"];live=samples[(samples[:,0]>=applied)&(samples[:,0]<=settled)]
    if not len(live):return dict(qualified=False,reason="no_actual_applied_command")
    x=live[:,0].astype(np.int64)-source
    k=np.searchsorted(offset,x,side="right")-1
    j=np.minimum(k+1,len(offset)-1);interval=(offset[j]-offset[k])*1e-9
    dt=(x-offset[k])*1e-9
    jerk=np.divide(acc[j]-acc[k],interval[:,None],out=np.zeros_like(acc[k]),where=interval[:,None]>0)
    pred=vs[k]+dt[:,None]*(acc[k]+.5*dt[:,None]*jerk)
    error=float(np.max(abs(pred-live[:,4:11])))
    observed=any("HARD_BRAKE_REFERENCE" in m[1] and ("owner="+str(curve["owner"])+" ") in m[1] for m in record["native_log"])
    return dict(qualified=bool(error<2e-8 and observed),reason="verified" if error<2e-8 and observed else "reference_or_applied_mismatch",
            monitor_received_curve=observed,applied_by_ns=applied,reference_origin_ns=source,
            trigger_to_actuator_s=(applied-record["trigger_ros_ns"])*1e-9,applied_samples=len(live),
            actual_max_command_error_rad_s=error,actual_initial_command_rad_s=float(np.max(abs(vs[0]))),
            duration_s=offset[-1]*1e-9,knots=len(offset),q_terminal=qs[-1].tolist())


def physical_row(job):
    folder,file,model=job;tr=Trial(folder,file);tail,physical=stop_evidence(tr)
    row=audit((folder,file,model),trial=tr,physical_tail=tail)
    hard=command_match(tr.record,tr.controls)
    if "applied_by_ns" in hard:
        body=tr.phy[tr.phy["ns"]>=hard["applied_by_ns"]]
        if len(tail):body=np.concatenate((body,tail))
        if len(body):
            accel=(body["post_v"]-body["v"])/.001
            physical["physics_peak_abs_accel_rad_s2"]=np.max(abs(accel),axis=0).tolist()
            physical["physics_p95_abs_accel_rad_s2"]=np.quantile(abs(accel),.95,axis=0).tolist()
            if len(accel)>1:
                physical["physics_peak_abs_jerk_rad_s3"]=np.max(abs(np.diff(accel,axis=0)/.001),axis=0).tolist()
            physical["physics_dynamic_frames"]=len(body)
    trigger_idx=int(np.searchsorted(tr.ns,tr.native["trigger_ns"]))
    physical["trigger_link_speed_mps"]={
        link:float(abs(tr.phy["v"][trigger_idx])@model["links"][link]["lever_m"]) for link in LINKS}
    row.update(hard_brake=hard,physical=physical)
    return row


def assess(root,cohort):
    out=directory(root);folder=out/cohort;d=read(folder/"design.json")
    files=sorted((folder/"trials").glob("*.json"))
    if len(files)!=len(d["rows"]):raise ValueError("The enrolled cohort has outstanding trials")
    rids={r["index"]:r for r in d["rows"]}
    for f in files:
        rec=read(f)
        if rec["kind"]!=rids[rec["index"]]["kind"] or rec["split"]!=rids[rec["index"]]["split"]:
            raise ValueError("Physical trial does not match registered stratum")
    if cohort=="main":
        with ProcessPoolExecutor(max_workers=4) as pool:
            base=list(pool.map(measure,[(root,W,out,cohort,f) for f in files],chunksize=1))
        m,_=fit(out,d,base,"v1")
    else:
        m=read(out/"measured_brake_envelope.json")
        if sha(out/"measured_brake_envelope.json")!=read(folder/"pre_exposure.json")["model_sha256"]:
            raise ValueError("Model changed after independent exposure")
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[]
        for x in pool.map(physical_row,[(folder,f,m) for f in files],chunksize=1):
            save_json(folder/"material"/("%04d.json"%x["index"]),x);rows.append(x)
    unique_sources(rows,set() if cohort=="main" else set(read(out/"freeze.json")["physical_training_sha256"]))
    counts=collections.Counter(x["kind"] for x in rows);matched=collections.Counter(x["kind"] for x in rows if x["hard_brake"]["qualified"])
    units=dict(trials=len(rows),all_stimuli=dict(counts),matched_actuator_and_monitor=dict(matched),
               missed_controller_or_tracker_receipts=sum(not x["hard_brake"]["qualified"] for x in rows),
               physical_rest_unconfirmed=sum(not x["physical"]["physical_rest_confirmed"] for x in rows),
               observed_contact_trials=sum(x["physical"]["any_post_stop_contact"] for x in rows),
               confirmed_overrun_trials=sum(bool(x["overruns"]) for x in rows),
               unresolved_material_trials=sum(bool(x["uncertain"]) for x in rows),
               outside_domain_trials=sum(bool(x["domain"]) for x in rows),
               actual_trigger_to_apply_max_s=max((x["hard_brake"].get("trigger_to_actuator_s",0.) for x in rows),default=0.))
    if cohort=="main":
        # Fit the observed upper bound, including fits whose tight interval
        # straddles the candidate limit. Keep genuinely independent data sealed.
        observations=[dict(r,overruns=r["overruns"]+r["uncertain"]) for r in rows]
        changes=adjust(m,observations)
        m.update(max_joint_state_age_s=.050,
                 stopping_origin_contract="Physical excursions from admissible measured states up to 50 ms before native stop, signed/issued and actual material through observed settlement at 1 kHz.",
                 version="J5_gazebo_half_acceleration_only",simulation_only=True,eligible_for_online_deployment=False,
                 empirical_hard_brake=dict(fraction=.5,ramp_s=.05,corrected_material_bins=changes,
                     calibration_sources=600,receipt_count=dict(matched)))
        units["training_initial_contract"]={k:units[k] for k in ("confirmed_overrun_trials","unresolved_material_trials")}
        confirmed=unresolved=0
        for row in rows:
            lows=[];highs=[]
            for cell in row["cells"]:
                spec=m["links"][cell["link"]];b=cell["bin"]
                bound=(spec["s_m"][b] if cell["source"].split("/")[0]=="measured_header" else
                       spec["r_m"][b]-m["hard_floor_m"])
                lows.append(cell["observed_material_lower_m"]-bound)
                highs.append(cell["proved_material_upper_m"]-bound)
            over=any(value>1e-10 for value in lows)
            confirmed+=int(over)
            unresolved+=int((not over) and any(value>1e-10 for value in highs))
        units["confirmed_overrun_trials"]=confirmed;units["unresolved_material_trials"]=unresolved
        immutable(out/"measured_brake_envelope.json",m)
        immutable(out/"freeze.json",dict(sha256=sha(out/"measured_brake_envelope.json"),training_trials=len(rows),
                  physical_training_sha256=sorted(x["raw_control_sha256"] for x in rows),
                  earliest_independent_exposure="after this freeze",registered_sha256=sha(out/"registered.json"),
                  partial_research_only=sum(matched.values())!=600))
    rate_rows=[];bin_rows=[]
    for row in rows:
        physical=row["physical"];hard=row["hard_brake"];by_link=physical["trigger_link_speed_mps"]
        for link,v in by_link.items():
            bin_rows.append(dict(trial=row["index"],kind=row["kind"],link=link,bin=int(np.searchsorted(EDGES,v)),speed_mps=v,
                                 reaction_s=hard.get("trigger_to_actuator_s"),confirmed_actuator=hard["qualified"],
                                 stop_observed=physical["physical_rest_confirmed"]))
        for j,axis in enumerate(physical["joint_deceleration"]):
            a=axis["mean_decel_rad_s2"];bound=axis["watchdog_rad_s2"]
            rate_rows.append(dict(trial=row["index"],owner=row["actual_owner_ns"],kind=row["kind"],joint=d["joints"][j],
                           confirmed_actuator=hard["qualified"],initial_measured_rad_s=axis["real_applied_abs_rad_s"],
                           stable_s=axis["stable_s"],deceleration_rad_s2=a,original_hard_limit_rad_s2=bound,
                           fraction_of_original_hard_limit=None if a is None else a/bound,
                           requested_deceleration_rad_s2=.5*bound,command_jerk_limit_rad_s3=.5*bound/.05,
                           physics_peak_abs_accel_rad_s2=physical.get("physics_peak_abs_accel_rad_s2",[None]*7)[j],
                           physics_p95_abs_accel_rad_s2=physical.get("physics_p95_abs_accel_rad_s2",[None]*7)[j],
                           physics_peak_abs_jerk_rad_s3=physical.get("physics_peak_abs_jerk_rad_s3",[None]*7)[j]))
    for name,records in (("actual_joint_response",rate_rows),("reaction_by_link_speed",bin_rows)):
        with (folder/(name+".csv")).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    confirmed=[a for a in rate_rows if a["confirmed_actuator"] and a["deceleration_rad_s2"] is not None]
    if confirmed:
        units["moving_joint_responses"]=len(confirmed)
        units["observed_median_deceleration_rad_s2"]=float(np.median([a["deceleration_rad_s2"] for a in confirmed]))
        units["observed_median_fraction_configured_watchdog"]=float(np.median([a["fraction_of_original_hard_limit"] for a in confirmed]))
    units["qualified"]=(matched==counts and not any(units[k] for k in (
        "physical_rest_unconfirmed","observed_contact_trials","confirmed_overrun_trials","unresolved_material_trials","outside_domain_trials")))
    units["deploy_to_task_planner"]=False
    save_json(folder/"assessment.json",units);print(json.dumps(units,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("enroll","assess"));p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--cohort",choices=COHORT,default="main")
    args=p.parse_args();root=args.workspace.resolve()
    if args.action=="enroll":enroll(root)
    else:assess(root,args.cohort)
