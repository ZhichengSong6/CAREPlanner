"""Run one prespecified, arm-confirmed I3-a case after the independent I1 qualification."""
import argparse
import copy
from collections import Counter
import re
from zipfile import ZipFile
from pathlib import Path

from slow_motion_attribution import messages
from run_baseline import checked_snapshot, round3_switches
from run_round8_regression import STUDY, digest, immutable, load, run_pair, save

BASE="00f9004"
ACTIVE=("CARE_REPLACEMENT_DEDICATED_TICK","CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT",
        "CARE_REPLACEMENT_BUDGET_V3","CARE_REPLACEMENT_SNAPSHOT_COMPUTE","CARE_FINAL_FAILURE_RECOVERY")
OFF=("CARE_CERTIFIED_PATH_EXEC","CARE_PHASE_ENVELOPE","CARE_STOP_SWEEP_REFINEMENT","CARE_ORACLE_STEP")
I1_FILE="CARE_BRAKE_START_ENVELOPE_FILE"


def approved_table(workspace,gate_file):
    gate=load(gate_file)
    if gate.get("qualified") is not True:raise ValueError("I1 is not qualified")
    if not gate.get("approved_model_path"):raise ValueError("I1 has no approved model")
    source=Path(gate["approved_model_path"])
    if not source.is_absolute():
        options={p.resolve() for p in (workspace/source,workspace/STUDY/source,gate_file.parent/source) if p.is_file()}
        if len(options)!=1:raise ValueError("missing or ambiguous relative I1 path")
        source=options.pop()
    if digest(source)!=gate.get("sha256"):raise ValueError("I1 model differs from qualification receipt")
    return source


def freeze(workspace):
    study=workspace/STUDY;output=study/"612_round9/i3a";gate=output.parent/"i1/gate.json"
    model=approved_table(workspace,gate)
    prior=study/"612_round8/h6";config=copy.deepcopy(load(prior/"deployment.json"))
    calibration=study/"612_round7/g1/brake_start_envelope.json"
    base_model=load(calibration);approved=load(model)
    if (approved["calibration_control_identity"]!=base_model["calibration_control_identity"]
            or set(base_model["links"])!=set(approved["links"])):
        raise ValueError("I1 changed the physical control identity or calibrated link scope")
    for info in config["groups"].values():
        paths=info["identifiers"];tree=Path(info["source"]);native=Path(info["native"])
        checked_snapshot(tree,native,digest)
        safety=Path(info["safety_native"])/"build.json"
        if (digest(safety)!=paths["safety_build"] or digest(native)!=paths["planner"]
                or digest(tree/"round3_sources.json")!=paths["source_manifest"]):
            raise ValueError("H1/unified or F2 baseline deployment changed")
        for name,sha in load(safety)["binaries"].items():
            if digest(safety.parent/name)!=sha:raise ValueError("Incorrect safety executable "+name)
    runner=load(prior/"runner.json")
    if any(digest(Path(runner["root"])/p)!=s for p,s in runner["files"].items()):
        raise ValueError("Original paired-control launcher changed")
    config.update(research_base=BASE,approved_unified_file=str(model),approved_unified_sha256=digest(model),
                  I1_gate_sha256=digest(gate),baseline_calibration_unchanged=digest(calibration),
                  historical_H6_harness_sha256=digest(prior/"runner.json"))
    immutable(output/"deployment.json",config);immutable(output/"runner.json",runner)
    return config


def observed_model_receipts(runtime,tag,expected):
    roles={}
    archive,=runtime.glob("*live_"+tag+".zip")
    with ZipFile(archive) as z:
        for stream in ("candidate_vbc_summary","execution_vbc_summary","verification_outcome"):
            values=Counter(r["unified_envelope_sha256"] for _,r in messages(z,stream)
                if re.fullmatch("[a-f0-9]{64}",r.get("unified_envelope_sha256","")))
            if set(values)-{expected}:raise ValueError("Different live unified SHA on "+stream)
            roles[stream]=dict(values)
    patterns={"continuity":re.compile(r"\[UNIFIED_VERIFICATION\] table_sha256=([a-f0-9]{64})"),
              "execution_manager_stop":re.compile(r"\[TRACKING_STOP_SWEEP\].*?unified_envelope_sha256=([a-f0-9]{64})")}
    counts={key:Counter() for key in patterns}
    for file in (runtime/"outputs/cdf_model_ab"/(tag+"_ros_logs")/"latest").glob("rosout.log*"):
        with file.open(errors="replace") as fh:
            for line in fh:
                for key,pattern in patterns.items():
                    match=pattern.search(line)
                    if match:counts[key][match.group(1)]+=1
    for key,vals in counts.items():
        if set(vals)-{expected}:raise ValueError("Different live unified SHA in "+key)
        roles[key]=dict(vals)
    return roles


def verify_deployed(workspace,folder,entry,config):
    tag=entry["tag"];trial=workspace/".runtime_tmp"/tag
    metadata=load(trial/"baseline/runs"/(tag+".json"))
    env=metadata["actual_environment"];stage=config["groups"][entry["group"]]
    required=round3_switches(stage["stage"])
    for key in ACTIVE:
        if required.get(key)!="true" or env.get(key)!="true":raise ValueError("Missing I3-a stage "+key)
    if any(env.get(key,"false")!="false" for key in OFF):raise ValueError("An unregistered stage ran")
    applied=load(trial/"deployment.json")["handoff_612_changes"]
    live_model={}
    if entry["group"]=="g2":
        if env.get("CARE_UNIFIED_MARGIN")!="true" or float(env["CARE_UNKNOWN_HARD_FLOOR_M"])!=.005:
            raise ValueError("Incorrect certified hard floor")
        table=Path(env[I1_FILE])
        if digest(table)!=config["approved_unified_sha256"] or digest(table) not in applied.values():
            raise ValueError("The planner, continuity and execution did not receive the approved shared file")
        live_model=observed_model_receipts(trial/"baseline/fixed/runtime",tag,config["approved_unified_sha256"])
    else:
        table=Path(env["CARE_SPEED_ENVELOPE_FILE"])
        if env.get("CARE_UNIFIED_MARGIN","false")!="false" or digest(table)!=config["old_speed_table_sha256"]:
            raise ValueError("Historical F2 control changed")
    save(folder/"identities"/(tag+".json"),dict(
        tag=tag,archive=entry["archive_sha256"],valid_full_physics=entry["valid"],controller_armed=True,
        approved_I1_sha256=config["approved_unified_sha256"],actual_deployed_table_sha256=digest(table),
        live_model_sha_receipts=live_model,sha_in_installed_deployment=digest(table) in applied.values(),stage_switches=required,group=entry["group"]))


def run(workspace,group,scene,repeat):
    data=freeze(workspace);folder=workspace/STUDY/"612_round9/i3a"
    entry=run_pair(workspace,group,scene,repeat,output=folder,tag_prefix="c619a",
                   unified_file=Path(data["approved_unified_file"]))
    if entry["valid"]:verify_deployed(workspace,folder,entry,data)
    return entry


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--group",choices=("baseline","g2"))
    parser.add_argument("--scene",choices=("clutter","empty"))
    parser.add_argument("--repeat",type=int,choices=(1,2,3))
    a=parser.parse_args();workspace=a.workspace.resolve()
    if a.freeze:freeze(workspace)
    else:
        if None in (a.group,a.scene,a.repeat):parser.error("specify configuration, scene and repeat")
        run(workspace,a.group,a.scene,a.repeat)
