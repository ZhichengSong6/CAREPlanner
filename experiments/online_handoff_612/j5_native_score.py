"""Run the unchanged material scorer on a provenance-linked native-origin view."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

from brake_start_trials import KINDS,read
from calibrate_tracking_envelope import sha,save_json
from j5_gazebo_calibration import assess,directory,immutable,physical_row
from j5_native_stop_origins import adjudicate,cohorts,inventory
from j1_brake_holdout import motion_key


def link(original,target):
    if target.exists():
        if target.resolve()!=original.resolve():raise ValueError("Nonmatching source in native view: "+str(target))
        return
    target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(original.resolve(),target_is_directory=original.is_dir())


def prepare(root,cohort):
    d=directory(root)
    prefix="independent_" if cohort=="independent" else ""
    view=d/(prefix+"causal_readout");proxy=d/(prefix+"scoring_root");folder=view/cohort
    view.mkdir(parents=True,exist_ok=True);link(view,directory(proxy))
    link(d/"registered.json",view/"registered.json")
    planned=read(d/cohort/"design.json");rows=inventory(d,cohort)
    if not rows:raise ValueError("Missing real exposure")
    for co in cohorts(d,cohort):
        if len(list((co/"trials").glob("*.json")))!=len(read(co/"design.json")["rows"]):
            raise ValueError("Incomplete registered trial set")
    if len({motion_key(r["design"]) for r in rows})!=len(rows):
        raise ValueError("The merged design reuses a motion stimulus")
    matched=Counter(x["design"]["kind"] for x in rows if x["origin"]=="registered_request")
    if cohort=="main" and any(matched[k]<200 for k in KINDS):
        raise ValueError("A declared training class still lacks its 200 registered stop events")
    if cohort=="independent":
        for fname in ("freeze.json","measured_brake_envelope.json"):link(d/fname,view/fname)
        link(d/cohort/"pre_exposure.json",folder/"pre_exposure.json")
    trials_dir=folder/"trials";trials_dir.mkdir(parents=True,exist_ok=True)
    annotated=[]
    for x in rows:
        raw=x["file"];record=x["normalized"];dest=trials_dir/raw.name
        if x["origin"]=="registered_request":
            link(raw,dest)
            cache=x["folder"]/"measured"/raw.name
            if cache.exists():link(cache,folder/"measured"/raw.name)
        else:
            immutable(dest,dict(record,source_registered_trial_sha256=sha(raw)))
        link(raw.with_suffix(".npz"),dest.with_suffix(".npz"))
        sess=x["folder"]/"sessions"/record["session"];link(sess,folder/"sessions"/sess.name)
        annotated.append(dict(index=x["index"],kind=x["design"]["kind"],origin=x["origin"],session=record["session"],
                              registered_trial_sha256=sha(raw),scoring_trial_sha256=sha(dest),
                              raw_control_sha256=record["raw_npz_sha256"],registered_stop_ns=read(raw)["trigger_ros_ns"],
                              causal_trigger_ns=record["trigger_ros_ns"],owner=record["execution_stamp_ns"]))
    immutable(folder/"design.json",dict(planned,rows=[x["design"] for x in rows],
              original_immutable_sha256=sha(d/cohort/"design.json"),
              registration_parts={str(c/"design.json"):sha(c/"design.json") for c in cohorts(d,cohort)}))
    immutable(folder/"origin_ledger.json",annotated)
    if cohort=="main":
        amendment=dict(
            original_method_sha256=sha(d/"method_preregistration.json"),
            original_registration_sha256=sha(d/"registered.json"),
            native_origin_source_sha256=sha(Path(__file__).with_name("j5_native_stop_origins.py")),
            registered_trigger_counts=dict(matched),unchanged_physics_trial_count=len(rows),
            supplement_registrations={str(c.parent/"enrollment.json"):sha(c.parent/"enrollment.json")
                                      for c in cohorts(d,"main") if c!=d/"main"},
            earlier_native_events=[x for x in annotated if x["origin"]!="registered_request"],
            criterion="Retain each same-owner physically applied earlier native stop and score it from its verified trigger. Require 200 actual registered stops in each class before freezing.")
        if not (d/"native_trigger_amendment.json").exists() and any((d/"independent/trials").glob("*.json")):
            raise ValueError("Unregistered adjudication after independent exposure")
        immutable(d/"native_trigger_amendment.json",amendment)
    return d,proxy,rows,matched


def scheduled_training_view(d,source,rows):
    proxy=d/"registered_scoring_root";dest=directory(proxy);folder=dest/"main"
    folder.mkdir(parents=True,exist_ok=True);link(d/"registered.json",dest/"registered.json")
    represented=[x for x in rows if x["origin"]=="registered_request"]
    schema=read(source/"main/design.json")
    immutable(folder/"design.json",dict(schema,rows=[x["design"] for x in represented]))
    for x in represented:
        name=x["file"].name;original=source/"main"
        for f in ((Path("trials")/name),(Path("trials")/name).with_suffix(".npz"),
                  Path("sessions")/x["normalized"]["session"]):
            link(original/f,folder/f)
        if (original/"measured"/name).exists():
            link(original/"measured"/name,folder/"measured"/name)
    return proxy


def run(root,cohort):
    d,proxy,rows,matched=prepare(root,cohort);origin=directory(proxy)
    if cohort=="main":proxy=scheduled_training_view(d,origin,rows)
    view=directory(proxy)
    assess(proxy,cohort)
    lower=read(view/cohort/"assessment.json")
    lower.update(total_registration_sources=len(rows),original_enrolled_sources=len(read(d/cohort/"design.json")["rows"]),
                 actual_registered_requests_by_class=dict(matched),
                 trigger_origins=dict(Counter(x["origin"] for x in rows)),
                 scope_ledger_sha256=sha(origin/cohort/"origin_ledger.json"),
                 original_method_sha256=sha(d/"method_preregistration.json"))
    if cohort=="main":
        model=read(view/"measured_brake_envelope.json")
        safeguards=[]
        for x in rows:
            if x["origin"]!="registered_request":
                folder=origin/cohort
                material=physical_row((folder,folder/"trials"/x["file"].name,model))
                save_json(d/"native_safeguard_material"/x["file"].name,material)
                safeguards.append(dict(index=x["index"],native_cause=x["origin"],
                         matched=material["hard_brake"]["qualified"],overruns=len(material["overruns"]),
                         uncertain=len(material["uncertain"]),domain=len(material["domain"]),
                         contact=material["physical"]["any_post_stop_contact"],
                         settled=material["physical"]["physical_rest_confirmed"]))
        lower["separately_measured_earlier_native_safeguards"]=safeguards
        lower["qualified_including_earlier_safeguards"]=lower["qualified"] and all(
                r["matched"] and r["settled"] and not any(r[k] for k in ("overruns","uncertain","domain","contact"))
                for r in safeguards)
        model["empirical_hard_brake"].update(calibration_sources=sum(matched.values()),registered_actual_counts=dict(matched),
                                             additional_native_safeguards_audited=len(safeguards),
                                             origin_ledger_sha256=lower["scope_ledger_sha256"])
        immutable(d/"measured_brake_envelope.json",model)
        freeze=read(view/"freeze.json");freeze.update(sha256=sha(d/"measured_brake_envelope.json"),
             training_trials=sum(matched.values()),all_training_exposures=len(rows),registered_actual_counts=dict(matched),
             physical_training_sha256=sorted(x["normalized"]["raw_npz_sha256"] for x in rows),
             additional_native_safeguards_audited=len(safeguards),
             partial_research_only=lower["missed_controller_or_tracker_receipts"]!=0,
             origin_ledger_sha256=lower["scope_ledger_sha256"],material_method_sha256=sha(d/"method_preregistration.json"))
        immutable(d/"freeze.json",freeze)
    for name in ("actual_joint_response.csv","reaction_by_link_speed.csv"):
        shutil.copy2(view/cohort/name,d/cohort/name)
    immutable(d/cohort/"origin_ledger.json",read(origin/cohort/"origin_ledger.json"))
    save_json(d/cohort/"assessment.json",lower);print("native origins",lower["trigger_origins"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--cohort",choices=["main","independent"],required=True)
    a=p.parse_args();run(a.workspace.resolve(),a.cohort)
