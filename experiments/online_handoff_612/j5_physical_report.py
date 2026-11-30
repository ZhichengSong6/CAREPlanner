"""Summarize true actuator responses and material bounds against the pre-holdout table."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import csv

import numpy as np
from brake_start_trials import EDGES,read
from calibrate_tracking_envelope import save_json,sha
from j5_gazebo_calibration import LINKS,directory
from j5_native_stop_origins import cohorts,inventory
from j1_brake_holdout import motion_key


def distribution(values):
    if not values:
        return dict(n=0,min=None,p50=None,p90=None,max=None)
    values=np.asarray(values)
    return dict(n=len(values),min=float(values.min()),p50=float(np.median(values)),
                p90=float(np.quantile(values,.9)),max=float(values.max()))


def confirmed_source_witnesses(directory_path,model):
    witnesses=[]
    for f in sorted(directory_path.glob("*.json")):
        r=read(f)
        for w in r["overruns"]:
            link,b=w["link"],w["bin"]
            witnesses.append(dict(index=r["index"],kind=r["kind"],link=link,source_role=w["anchor"],
               speed_role=w["speed_role"],bin=b,source_stamp_ns=w["source_ns"],trigger_ns=w["trigger_ns"],
               measured_source_age_ms=(w["trigger_ns"]-w["source_ns"])*1e-6,
               measured_source_speed_mps=w["actual_source_mps"],measured_trigger_speed_mps=w["actual_at_trigger_mps"],
               measured_trigger_bin=int(np.searchsorted(EDGES,w["actual_at_trigger_mps"])),
               target_ns=w["target_ns"],target_side=w["target_side"],
               available_m=w["allowance_m"],observed_lower_m=w["surface_lower_m"],proved_upper_m=w["surface_upper_m"],
               actual_request_to_apply_s=r["hard_brake"]["trigger_to_actuator_s"],model_tau_s=model["links"][link]["tau_s"][b],
               material_source_sha256=sha(f),raw_control_sha256=r["raw_control_sha256"]))
    return witnesses


def analyze(pool,model,routes):
    delays=defaultdict(list);decelerations=defaultdict(list);overspeed=[];material=[];all_delays=[]
    summaries=[];by_kind=defaultdict(list)
    for record in pool:
        i=record["index"];kind=record["kind"];phys=record["physical"];hard=record["hard_brake"]
        keys=dict(index=i,kind=kind,owner=record["actual_owner_ns"],raw_control_sha256=record["raw_control_sha256"])
        if hard["qualified"]:
            all_delays.append(hard["trigger_to_actuator_s"])
            for link,v in phys["trigger_link_speed_mps"].items():
                b=int(np.searchsorted(EDGES,v));delays[link,b].append(hard["trigger_to_actuator_s"])
            for row in phys["joint_deceleration"]:
                a=row["mean_decel_rad_s2"];j=row["joint_index"]
                if a is None or row["real_applied_abs_rad_s"]<=.01:continue
                decelerations[j].append((a,a/row["watchdog_rad_s2"]))
        for row in record["domain"]:
            overspeed.append(dict(keys,**row,fraction_of_speed_cap=row["speed_mps"]/row["cap_mps"]))
        upper_max=lower_max=-float("inf")
        for c in record["cells"]:
            link,b=c["link"],c["bin"];t=model["links"][link]
            cap=t["s_m"][b] if c["source"].split("/")[0]=="measured_header" else t["r_m"][b]-model["hard_floor_m"]
            lower=c["observed_material_lower_m"]-cap;upper=c["proved_material_upper_m"]-cap
            upper_max=max(upper_max,upper);lower_max=max(lower_max,lower)
            if upper>1e-10:
                material.append(dict(keys,link=link,bin=b,source=c["source"],lower_excess_m=lower,upper_excess_m=upper,
                         confirmed=lower>1e-10,same_link_bin_used_by_offline_routes=[
                        target for target,route in routes.items() if b in route["actual_lookup_bins"][link]["indices"]]))
        trial=dict(keys,confirmed_material=lower_max>1e-10,
                   only_interval_unresolved=lower_max<=1e-10 and upper_max>1e-10,
                   outside=bool(record["domain"]),outside_1p05=any(c["beyond_fault_multiplier"] for c in record["domain"]),
                   controller_monitor_match=hard["qualified"],settled=phys["physical_rest_confirmed"],
                   contact=phys["any_post_stop_contact"])
        by_kind[kind].append(trial);summaries.append(trial)
    def counts(rr):
        return dict(n=len(rr),**{key:sum(bool(r[key]) for r in rr) for key in
              ("confirmed_material","only_interval_unresolved","outside","outside_1p05","controller_monitor_match","settled","contact")})
    return dict(counts=counts(summaries),by_kind={k:counts(v) for k,v in by_kind.items()},
                all_trigger_to_applied_s=distribution(all_delays),
                actual_trigger_to_applied_s=[dict(link=l,bin=b,speed_upper_mps=float(v),**distribution(delays[l,b]))
                    for l in LINKS for b,v in enumerate(EDGES)],
                actually_moving_axes=[dict(joint=j,mean_deceleration_rad_s2=distribution([r[0] for r in vs]),
                    fraction_of_configured_gazebo_acceleration_limit=distribution([r[1] for r in vs]))
                    for j,vs in sorted(decelerations.items())],
                all_domain_exceedances=overspeed,affected_material_cells=material,
                worst_domain_event=max(overspeed,key=lambda x:x["fraction_of_speed_cap"]) if overspeed else None,
                worst_material_event=max(material,key=lambda x:x["lower_excess_m"]) if material else None,
                by_trial=summaries)


def run(root):
    d=directory(root);routes=read(d.parent/"measured_routes.json")["routes"]
    path=d/"measured_brake_envelope.json";model=read(path)
    if sha(path)!=read(d/"independent/pre_exposure.json")["model_sha256"]:raise ValueError("A changed physical table")
    train_keys={motion_key(r) for c in cohorts(d,"main") for r in read(c/"design.json")["rows"]}
    holdout_keys={motion_key(r) for r in read(d/"independent/design.json")["rows"]}
    if train_keys&holdout_keys:raise ValueError("Holdout reuses a training motion")
    sources={"registered_training":(directory(d/"registered_scoring_root")/"main/material",600),
             "earlier_native_training":(d/"native_safeguard_material",read(d/"freeze.json")["additional_native_safeguards_audited"]),
             "independent":(d/"independent_causal_readout/independent/material",210)}
    groups={};control=set();owners=set()
    for name,(src,n) in sources.items():
        rows=[read(f) for f in sorted(src.glob("*.json"))]
        if len(rows)!=n:raise ValueError("Missing sources for "+name)
        for r in rows:
            key=r["session"],r["actual_owner_ns"]
            if r["raw_control_sha256"] in control or key in owners:raise ValueError("Reused physical acquisition")
            control.add(r["raw_control_sha256"]);owners.add(key)
        groups[name]=analyze(rows,model,routes)
    callbacks={}
    for cohort in ("main","independent"):
        counts=Counter()
        for item in inventory(d,cohort):
            rec=item["normalized"];owner=rec["execution_stamp_ns"]
            cause=next(r[4] for r in rec["tracker"] if r[1]==owner and r[2] in ("STOPPING","STOPPED_HOLD"))
            receipt=any(r[1].endswith("execution VBC stop token="+str(owner)) for r in rec["native_log"])
            counts[item["origin"],cause,receipt]+=1
        callbacks[cohort]=[dict(origin=k[0],tracker_stop_reason=k[1],native_vbc_callback=k[2],trials=n)
                           for k,n in sorted(counts.items())]
    result=dict(model_sha256=sha(path),unique_physical_sources=len(control),sources={k:str(v[0]) for k,v in sources.items()},
                unique_registered_training_motions=len(train_keys),unique_independent_motions=len(holdout_keys),
                shared_registered_motions=0,eligible_for_online_deployment=False,scoped_native_stop_receipts=callbacks,
                active_joint_threshold_rad_s=.01,scope="Start of stop through true measured settlement in the simulated plant. Each speed bin uses the trigger's true measured joint velocity; cap tests report the full measured/signed/issued roles.",
                groups=groups)
    witnesses=confirmed_source_witnesses(sources["independent"][0],model)
    result["independent_same_material_witnesses"]=witnesses
    if witnesses:
        with (d/"independent/failure_witnesses.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(witnesses[0]));writer.writeheader();writer.writerows(witnesses)
    save_json(d/"physical_summary.json",result)
    print({k:v["counts"] for k,v in groups.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True)
    run(p.parse_args().workspace.resolve())
