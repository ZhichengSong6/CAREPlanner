"""Freeze training-only phase bounds and score the separately registered physical holdout."""
import argparse
import csv
import math
from xml.etree import ElementTree
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from brake_start_trials import MODEL, STUDY, read
from calibrate_tracking_envelope import save_json, sha
from h2_phase_measurement import EDGES, LINKS, PHASES, W, measure, native_stop, phase_durations


def entries(root, h2, validation):
    old = root / STUDY / "612_round7/g1"
    cohorts = [h2/"independent",h2/"independent_long"] if validation else [old/name for name in
            ("main","external","domain_train","domain_validation")]+[h2/"training",h2/"training_long"]
    results=[]
    for cohort in cohorts:
        expected = read(cohort/"design.json")["rows"]
        paths=sorted((cohort/"trials").glob("*.json"))
        if len(paths)!=len(expected):
            raise ValueError(f"{cohort.name} has {len(paths)} of {len(expected)} registered trials")
        results.extend((cohort,p) for p in paths)
    return results


def measured(job):
    root,cohort,path,times,g1,out=job
    dst=out/"measurements"/cohort.name/path.name
    signature=sha(W/"experiments/online_handoff_612/h2_phase_measurement.py")
    if dst.exists():
        r=read(dst)
        if r["durations"]==times and r["input_sha256"]==sha(path):
            if r["method_sha256"]==signature and "stop_receipt" in r:
                return r
            receipt=native_stop(read(path))
            # The historical proof inputs are identical when the requested
            # intervention was the first physical stop. Preserve that evidence.
            if (not receipt["preempted_before_injection"] and "parent_g1_physical_checks" in r and
                r["method_sha256"] in (signature,"7a10c9cd605b5f840b44a93cb7d21723c0dc72f949532691b287e25b7b8ea198")):
                r.update(stop_receipt=receipt,method_sha256=signature)
                save_json(dst,r)
                return r
    r=measure((root,cohort,path,times,g1))
    r.update(method_sha256=signature,durations=times)
    save_json(dst,r)
    return r


def fit(g1, rows, durations):
    maxima={}
    for row in rows:
        for key, value in row["stats"].items():
            b=maxima.setdefault(key,dict(samples=0,trials=0,value=-1.))
            b["trials"]+=1
            b["samples"]+=value["n"]
            if value["value"]>b["value"]:
                b.update(value=value["value"],witness=dict(cohort=row["cohort"],index=row["index"],
                         role=value["role"],stamp_ns=value["stamp_ns"],speed_mps=value["v_mps"]))
    phase_result={}
    missing=[]
    for link in LINKS:
        bridge=g1["links"][link]
        groups={}
        for phase in PHASES:
            previous=[0.,0.]
            group=[]
            for b,edge in enumerate(EDGES):
                key=f"{link}/{phase}/{b}"
                ev,sv,tv=(maxima.get(key+"/"+m) for m in ("e","s","tau"))
                if (b and EDGES[b-1]>=bridge["max_calibrated_speed_mps"]) or (phase=="hold" and b):
                    group.append(None)
                    continue
                if not all((ev,sv,tv)):
                    group.append(None)
                    missing.append(dict(link=link,phase=phase,bin=b,missing=[m for m,v in
                            zip(("e","s","tau"),(ev,sv,tv)) if not v]))
                    continue
                e=max(previous[0],1.2*ev["value"])
                s=0. if phase=="hold" else max(previous[1],1.2*sv["value"])
                previous=[e,s]
                group.append(dict(e_m=e,s_m=s,r_m=(.005+e)+s,tau_s=1.2*tv["value"],
                                  tracking_samples=ev["samples"],brake_source_samples=sv["samples"],
                                  tracking_trials=ev["trials"],braking_trials=sv["trials"]))
            groups[phase]=group
        phase_result[link]=dict(lever_m=bridge["lever_m"],max_calibrated_speed_mps=bridge["max_calibrated_speed_mps"],
                                phases=groups)
    return dict(schema="care_phase_envelope_v1",hard_floor_m=.005,urdf_sha256=g1["urdf_sha256"],
                joint_names=g1["joint_names"],speed_upper_mps=EDGES.tolist(),links=phase_result,
                T_settle_s=durations["T_settle_s"],T_start_s=durations["T_start_s"],
                empirical_multiplier=1.2,missing_cells=missing),maxima


def score(table,rows):
    counts={p:dict(e_exceed=0,s_exceed=0,tau_exceed=0,unsupported=0,worst_excess_m=0.) for p in PHASES}
    cases=[]
    for row in rows:
        bad=[]
        for key, val in row["stats"].items():
            link,phase,bin_index,metric=key.split("/")
            b=int(bin_index)
            cell=table["links"][link]["phases"][phase][b]
            count=counts[phase]
            if cell is None:
                bad.append(dict(cell=key,issue="unsupported_role_bin",value=val["value"]))
                count["unsupported"]+=1
                continue
            bound=cell[metric+("_s" if metric=="tau" else "_m")]
            if val["value"]>bound+1e-10:
                bad.append(dict(cell=key,issue="empirical_bound_exceeded",bound=bound,**val))
                count[metric+"_exceed"]+=1
                if metric in ("e","s"):
                    count["worst_excess_m"]=max(count["worst_excess_m"],val["value"]-bound)
        cases.append(dict(cohort=row["cohort"],index=row["index"],kind=row["kind"],
                    physics_samples=row["physics_samples"],physical_over_cap_frames=row["physical_over_cap_frames"],
                    physical_over_1p05_cap_frames=row["physical_over_1p05_cap_frames"],
                    fixed_goal_hold_frames=row["fixed_goal_hold_frames"],
                    hold_rest_threshold_exceed_frames=row["hold_rest_threshold_exceed_frames"],
                    max_physical_mps=row["max_physical_mps"],signed_hold_material_error_m=row["signed_hold_material_error_m"],
                    command_caps=row.get("command_caps",{}),max_signed_cap_ratio=row.get("max_signed_cap_ratio"),
                    stop_receipt=row.get("stop_receipt"),
                    violations=bad))
    return dict(trials=len(rows),planned_endpoint_trials=sum(r["kind"]=="planned_stop" for r in rows),
                actual_over_cap_trials=sum(bool(r["physical_over_cap_frames"]) for r in rows),
                actual_over_cap_frames=sum(r["physical_over_cap_frames"] for r in rows),
                over_1p05_cap_trials=sum(bool(r["physical_over_1p05_cap_frames"]) for r in rows),
                bound_exceeding_trials=sum(any(v["issue"]=="empirical_bound_exceeded" for v in r["violations"]) for r in cases),
                unsupported_trials=sum(any(v["issue"]=="unsupported_role_bin" for v in r["violations"]) for r in cases),
                actual_hold_rest_exceeding_trials=sum(bool(r["hold_rest_threshold_exceed_frames"]) for r in rows),
                phases=counts,cases=cases)


def publish_capabilities(out,model,g1,training):
    total={}
    for link in LINKS:
        rows=model["links"][link]["phases"]
        maxima={p:max([row["r_m"] for row in rows[p] if row is not None] or [0.]) for p in PHASES}
        total[link]=dict(max_supported_r_m=max(maxima.values()),phase_max_r_m=maxima,
                g1_max_r_m=max(x for x in g1["links"][link]["r_m"] if x is not None),
                hold=rows["hold"][0],missing=[s for s in model["missing_cells"] if s["link"]==link])
    wrist=total["wrist_link3"]["hold"]
    starts=[]
    g5=out.parent/"h4/g5_global_speed_start.json"
    if g5.exists():
        for window in read(g5):
            starts.append(dict(tag=window["tag"],map_ns=window["map_ns"],grid_sha256=window["grid_sha256"],
                 measured_stamp_ns=window["measured_stamp_ns"],q0=window["measured_q"],
                 link_witnesses=[dict(link=r["link"],cell=r["cell"],raw_clearance_m=r["clearance_m"],
                     least_global_phase_radius_m=total[r["link"]]["max_supported_r_m"],
                     violates=r["clearance_m"]<total[r["link"]]["max_supported_r_m"]) for r in window["links"]],
                 source_table_sha256=sha(g5)))
    physical={}
    for f in sorted(out.glob("training*/sessions/*/provenance.json")):
        identity=read(f)
        path=f.parent/"arm_physics.urdf"
        if sha(path)!=identity["physics_without_sensors_sha256"]:
            raise ValueError("Changed physical calibration URDF")
        robot=ElementTree.parse(path).getroot()
        gravity={link:[g.findtext("gravity") for g in robot.findall("gazebo") if g.get("reference")==link
                 and g.find("gravity") is not None] for link in LINKS}
        physical[identity["session"]]=dict(physical_urdf_sha256=sha(path),
                gravity_per_moving_link=gravity,actuator_so_sha256=identity["controller_so_sha256"],
                tracking_config_sha256=identity["tracking_config_sha256"],tracker_sha256=identity["tracker_sha256"],
                limiter_sha256=identity["limiter_sha256"])
    save_json(out/"capabilities.json",dict(links=total,training_trials=len(training),g5_q0=starts,
        physical_plant=physical,physics_scope="These URDF links explicitly disable gravity. Fixed-goal errors include real controller tracking and dynamics of the enrolled simulation, without gravity sag.",
        original_goal_best_side_plate_distance_m=.015399655,
        wrist_terminal_scalar_margin_m=None if not wrist else .015399655-wrist["r_m"],
        endpoint_scalar_condition=bool(wrist and wrist["r_m"]<=.015399655),
        scope="scalar wrist constraint at held goal; approach independently audited by H4; no restart from the endpoint"))
    with (out/"phase_link_bins.csv").open("w") as f:
        writer=csv.writer(f);writer.writerow(["link","phase","bin","lower_mps","upper_mps","e_m","s_m","r_m","tau_s",
                                              "tracking_trials","braking_trials"])
        for link,data in model["links"].items():
            for phase,rs in data["phases"].items():
                for i,row in enumerate(rs):
                    lo=0. if not i else EDGES[i-1]
                    hi=min(EDGES[i],data["max_calibrated_speed_mps"])
                    if hi<lo or (phase=="hold" and i):
                        continue
                    writer.writerow([link,phase,i,lo,hi]+[row.get(k) if row else None
                            for k in ("e_m","s_m","r_m","tau_s","tracking_trials","braking_trials")])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--independent",action="store_true")
    args=p.parse_args();root=args.workspace.resolve()
    out=root/STUDY/"612_round8/h2"
    g1_path=root/STUDY/"612_round7/g1/v3_age50_brake_start.json"
    g1=read(g1_path)
    trials=entries(root,out,args.independent)
    model_path=out/"phase_envelope.json"
    if args.independent:
        if not model_path.exists() or not (out/"freeze.json").exists():
            raise ValueError("Training freeze must precede independent scoring")
        model=read(model_path);freeze=read(out/"freeze.json")
        if sha(model_path)!=freeze["model_sha256"]:
            raise ValueError("Changed table after freeze")
        durations=read(out/"phase_durations.json")
    else:
        durations=phase_durations(root,trials)
        save_json(out/"phase_durations.json",durations)
    jobs=((root,cohort,path,{k:durations[k] for k in ("T_start_s","T_settle_s")},g1,out) for cohort,path in trials)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(measured,jobs,chunksize=1))
    if not args.independent:
        model,witnesses=fit(g1,rows,durations)
        if model_path.exists() and model!=read(model_path):
            raise ValueError("Cannot change a frozen table")
        save_json(model_path,model)
        save_json(out/"physical_witnesses.json",witnesses)
        publish_capabilities(out,model,g1,rows)
        save_json(out/"freeze.json",dict(model_sha256=sha(model_path),parent_g1_sha256=sha(g1_path),
            training_registered_sha256=sha(out/"training/design.json"),
            registered_sha256={name:sha(out/name/"design.json") for name in
                 ("training","training_long","independent","independent_long")},
            training_trials=len(rows),fresh_training_trials=sum(r["cohort"].startswith("training") for r in rows),
            durations_sha256=sha(out/"phase_durations.json")))
    result=score(model,rows)
    result["model_sha256"]=sha(model_path)
    result["preempted_before_injection"]=[dict(cohort=r["cohort"],index=r["index"],kind=r["kind"],
            **r["stop_receipt"]) for r in rows if r["stop_receipt"]["preempted_before_injection"]]
    if args.independent:
        result["independent_seed"]=read(out/"independent/design.json")["seed"]
        old={k:sum(any(v[k] for v in r["parent_g1_physical_checks"].values()) for r in rows)
             for k in ("outside","exceeding")}
        result["original_g1_contract"]=dict(physical_trials=len(rows),trials_outside_domain=old["outside"],
            trials_with_old_bound_exceedance=old["exceeding"],roles="G1 control tick + measured/signed 0..50ms stop origins",
            violating_trials=[dict(cohort=r["cohort"],index=r["index"],checks={k:v for k,v in
                r["parent_g1_physical_checks"].items() if v["outside"] or v["exceeding"]}) for r in rows
                if any(v["outside"] or v["exceeding"] for v in r["parent_g1_physical_checks"].values())])
        result["K1"]=len(rows)>=100 and not (result["actual_over_cap_trials"] or old["outside"] or old["exceeding"])
        result["right_censored_training_short_endpoints"]=durations["censored"]
        result["long_hold_training_censored"]=sum(r["cohort"]=="training_long" for r in durations["censored"])
        result["long_hold_independent_with_settled_frames"]=sum(
            r["cohort"]=="independent_long" and bool(r["fixed_goal_hold_frames"]) for r in rows)
        result["K3"]=not (result["bound_exceeding_trials"] or result["unsupported_trials"]
            or result["actual_hold_rest_exceeding_trials"]) and not result[
            "long_hold_training_censored"] and result["long_hold_independent_with_settled_frames"]==len(
                        read(out/"independent_long/design.json")["rows"])
        result["physical_speeds_reaching_each_bin"]={l: [int(sum(
            min(r["max_physical_mps"][l],edge)>(EDGES[i-1] if i else -1) for r in rows)
            )
            for i,edge in enumerate(EDGES) if (i==0 or EDGES[i-1]<g1["links"][l]["max_calibrated_speed_mps"])]
            for l in LINKS}
        result["command_path_from_retained_actuator"]= {stream:dict(
            real_samples=sum(r["command_caps"][stream]["samples"] for r in rows),
            over_cap=sum(r["command_caps"][stream]["frames_above_cap"] for r in rows),
            affected_trials=sum(bool(r["command_caps"][stream]["frames_above_cap"]) for r in rows),
            largest_ratio=max(r["command_caps"][stream]["max_ratio"] for r in rows),
            max_rad_s_change_if_tracker_scaled_to_cap=max(r["command_caps"][stream][
                "max_rad_s_difference_if_joint_command_scaled_to_cap"] for r in rows))
            for stream in ("desired","limited","plugin")}
        result["signed_paths_over_cap"]=sum(r["max_signed_cap_ratio"]>1. for r in rows)
        evidence={}
        for cohort in ("independent","independent_long"):
            design=read(out/cohort/"design.json")
            assigned={r["index"]:r for r in design["rows"]}
            by_bin={}
            for r in rows:
                if r["cohort"]!=cohort:
                    continue
                tag=assigned[r["index"]];link=tag["target_link"];b=tag["target_link_bin"]
                key=f"{link}/{b}"
                found=by_bin.setdefault(key,dict(registered=0,physical_target_bin_reached=0,
                                    max_observed_mps=0.,target_cap_mps=g1["links"][link]["max_calibrated_speed_mps"]))
                target=r["max_physical_mps"][link]
                found["registered"]+=1;found["physical_target_bin_reached"]+=int(target>EDGES[b-1])
                found["max_observed_mps"]=max(target,found["max_observed_mps"])
            evidence[cohort]=by_bin
        result["enrolled_bin_coverage"]=evidence
        result["unreached_registered_strata"]=[k for k,v in evidence["independent"].items() if not v["physical_target_bin_reached"]]
        result["K1"]=result["K1"] and not result["signed_paths_over_cap"] and not result["unreached_registered_strata"]
        result["phase_observed_challenges_pass"]=bool(result["K3"])
        tested={cell for r in rows for cell in r["stats"]}
        result["unsupported_calibration_cells"]=model["missing_cells"]
        result["untested_phase_rows"]=[dict(link=l,phase=p,bin=i) for l,link in model["links"].items()
             for p,cells in link["phases"].items() for i,c in enumerate(cells) if c is not None
             and any(f"{l}/{p}/{i}/{metric}" not in tested for metric in ("e","s"))]
        result["K3"]=bool(result["phase_observed_challenges_pass"] and not model["missing_cells"] and
                         not result["untested_phase_rows"])
    save_json(out/("independent_validation.json" if args.independent else "training_score.json"),result)
    print({k:v for k,v in result.items() if k not in ("cases","phases","physical_speeds_reaching_each_bin")},flush=True)


if __name__=="__main__":
    main()
