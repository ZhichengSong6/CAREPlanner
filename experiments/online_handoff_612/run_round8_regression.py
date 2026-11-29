"""Freeze and run the case014 H6 paired control, retaining every launch attempt."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_baseline import checked_snapshot, verify_calibration_controller
from score_world_contacts import contacts_reader, score as score_contacts


STUDY=Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
TOOLS=Path(__file__).resolve().parent
REVISION="65337ed"
RUNNER_REVISION="b0f7a45"
SWITCHES=("CARE_REPLAN_LADDER","CARE_LIVENESS_WATCHDOG","CARE_SPEED_CAP_FROM_ENVELOPE")
OTHER_STAGES=("CARE_PHASE_ENVELOPE","CARE_CERTIFIED_PATH_EXEC","CARE_ORACLE_STEP","CARE_MONITOR_DUPLICATE_REPLAN")
PLANNER="local_sparse_scp_planner_node"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".temporary")
    tmp.write_text(json.dumps(record,indent=2)+"\n")
    tmp.replace(path)


def immutable(path,data):
    if path.exists() and load(path)!=data:
        raise ValueError("H6 frozen input changed: "+str(path))
    if not path.exists():save(path,data)


def freeze(workspace):
    tmp=workspace/".runtime_tmp";study=workspace/STUDY
    output=study/"612_round8/h6"
    old=tmp/"c617_g2_snapshot";new=tmp/"c618_h6_snapshot"
    previous=load(old/"round3_sources.json")
    legacy=tmp/"c616_f2_snapshot";b_plan=tmp/"c616_f1_native"/PLANNER
    checked_snapshot(legacy,b_plan,digest)
    safety=tmp/"c618_h6_safety_native";new_plan=tmp/"c618_h6_planner"/PLANNER
    code=TOOLS.parents[1]
    revision=subprocess.check_output(["git","rev-parse",REVISION],cwd=code,text=True).strip()
    pkg="src/egocentric_arm_planner/"
    header=pkg+"include/egocentric_arm_planner/"
    code_files=[pkg+"src/local_sparse_scp_planner.cpp",header+"local_sparse_scp_planner.hpp",
        header+"replan_ladder.hpp",header+"replan_input_digest.hpp",pkg+"scripts/replan_failure_detail.py",
        pkg+"scripts/optimized_trajectory_continuity_node.py",pkg+"scripts/unified_verification.py",
        pkg+"scripts/phase_envelope.py"]
    safety_sources=load(safety/"build.json")["sources"]
    extra=set(previous["additional_files"])|set(code_files)|set(safety_sources)
    # The R1, replacement and live handoff stack remain the original G2 release.
    for file,expected in previous["files"].items():
        if digest(old/file)!=expected:raise ValueError("G2 frozen source changed: "+file)
    if not new.exists():shutil.copytree(old,new)
    for rel in sorted(set(code_files)|set(safety_sources)):
        data=subprocess.check_output(["git","show",revision+":"+rel],cwd=code)
        p=new/rel
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(data)
        if rel in safety_sources and digest(p)!=safety_sources[rel]:
            raise ValueError("H6 native safety build differs from source revision: "+rel)
    paths=sorted(set(previous["files"])|extra)
    new_record=dict(revision=revision,files={p:digest(new/p) for p in paths},additional_files=sorted(extra),
                    native_sha256=digest(new_plan))
    save(new/"round3_sources.json",new_record)
    checked_snapshot(new,new_plan,digest)
    # build() retains the translated source used by the compiler in the native directory.
    if digest(new_plan.parent/"local_sparse_scp_planner.cpp")!=new_record["files"][code_files[0]]:
        raise ValueError("Planner binary's retained translation unit differs")
    common=dict(case="014",seed=2026112620,h_m=.005,world_plugin_sha256=digest(tmp/"libc618_contact_journal.so"),
        tracking_table_sha256=digest(study/"612_round5/e1/tracking_envelope.json"),
        old_speed_table_sha256=digest(study/"612_round6/f2/tracking_speed_envelope.json"),
        G1_table_sha256=digest(study/"612_round7/g1/brake_start_envelope.json"))
    roles={}
    for group,stage,source,plan,safe in (("baseline","speed_margin",legacy,b_plan,tmp/"c616_f2_native"),
                                         ("g2","unified_margin",new,new_plan,safety)):
        roles[group]=dict(stage=stage,source=str(source),native=str(plan),safety_native=str(safe),
            stage_switches={k:group=="g2" for k in SWITCHES},
            identifiers=dict(source_manifest=digest(source/"round3_sources.json"),planner=digest(plan),
                             safety_build=digest(safe/"build.json"),**load(safe/"build.json")["binaries"]))
    immutable(output/"deployment.json",dict(**common,groups=roles))
    # Keep later H3/G5 deployment work out of both H6 arms. The benchmark's
    # prepare_control function still verifies every file of the archived 611.
    runner=tmp/"c618_h6_runner"
    runner_files=["scripts/phase_e_actuator_readiness.py"]+["experiments/online_handoff_612/"+f for f in
        ("run_baseline.py","private_runtime.py","tracking_deployment.py","install_contact_journal.py","check_live_ros_node.py")]
    for rel in runner_files:
        blob=subprocess.check_output(["git","show",RUNNER_REVISION+":"+rel],cwd=code)
        target=runner/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=blob:raise ValueError("Frozen H6 launcher changed: "+rel)
        target.write_bytes(blob)
    immutable(output/"runner.json",dict(revision=RUNNER_REVISION,root=str(runner),files={p:digest(runner/p) for p in runner_files}))
    return load(output/"deployment.json")


def verify_window(workspace,output,config,group,tag):
    trial=workspace/".runtime_tmp"/tag
    p=trial/"baseline/runs"/(tag+".json")
    receipt=load(p) if p.is_file() else {}
    win=receipt.get("result",{}).get("benchmark_window",{})
    native_goal=list((trial/"baseline/fixed/runtime/outputs").glob("c5_5_vbc_gcdf_regime/*/run/goal_stop_status.json"))
    armed=bool(win.get("arm_token")) or any(load(g).get("benchmark_window",{}).get("arm_token") for g in native_goal)
    if receipt.get("status")!="COMPLETE" or not win.get("valid") or not win.get("arm_token"):
        return dict(tag=tag,valid=False,armed=armed,stage_status=receipt.get("status"),reason="armed_incomplete" if armed else "not_armed")
    verify_calibration_controller(receipt)
    comp=load(trial/"comparison.json")
    if int(comp["seed"])!=config["seed"] or str(comp["case"]).lstrip("0")!="14":
        raise ValueError("H6 received a different seed or case")
    env=receipt["actual_environment"];expected=config["groups"][group]
    for key,on in expected["stage_switches"].items():
        if env.get(key,"false")!=str(on).lower():raise ValueError("H6 stage drift "+tag+" "+key)
    if any(env.get(k)=="true" for k in OTHER_STAGES):
        raise ValueError("Another experiment entered the H6 control")
    if env.get("CARE_FULL_WORLD_CONTACTS")!="true" or env.get("CARE_VBC_UNKNOWN_POLICY")!="enforce":
        raise ValueError("Missing H6 contact journal or UNKNOWN enforcement")
    deployed=load(trial/"deployment.json")["handoff_612_changes"]
    for binary,expected_sha in [(PLANNER,expected["identifiers"]["planner"]),
        *[(n,v) for n,v in expected["identifiers"].items() if n.endswith("_node")]]:
        if not any(key.startswith("devel/lib/") and key.endswith("/"+binary) and sha==expected_sha
                   for key,sha in deployed.items()):
            raise ValueError("H6 binary deployment differs: "+binary)
    contact=output.parent/"contacts";msg,schema=contacts_reader(contact)
    record=score_contacts(workspace,contact,tag,msg,schema)
    save(contact/tag/"window.json",record)
    complete=(record["whole_window_source_verified"] and record["missing_ticks"]==0)
    return dict(tag=tag,valid=bool(complete),reason="complete" if complete else "incomplete_physics_contact_capture",
        armed=True,archive_sha256=receipt["result"]["archive_sha256"],physics_ticks=record["observed_ticks"],
        expected_ticks=record["expected_ticks"],missing_ticks=record["missing_ticks"],
        moving_contact_frames=record["moving_robot_contact_frames"],source_world_receipt_sha256=digest(contact/tag/"window.json"))


def run_pair(workspace,group,scene,repeat,*,output=None,tag_prefix="c618h6",unified_file=None):
    output=output or workspace/STUDY/"612_round8/h6"
    config=load(output/"deployment.json")
    settings=config["groups"][group]
    record_path=output/"attempts"/(group+"_"+scene+str(repeat)+".json")
    attempts=load(record_path) if record_path.exists() else []
    if attempts and attempts[-1]["valid"]:return attempts[-1]
    attempt=len(attempts)+1
    tag=tag_prefix+("b" if group=="baseline" else "g")+scene+str(repeat)+("retry"+str(attempt-1) if attempt>1 else "")
    study=workspace/STUDY
    calibration=study/"612_round7/g1/brake_start_envelope.json"
    unified=unified_file or calibration
    env=os.environ.copy()
    env.update({k:"false" for k in OTHER_STAGES})
    env.update({k:str(v).lower() for k,v in settings["stage_switches"].items()})
    env.update(CARE_CALIBRATION_CONTROLLER="true",CARE_CALIBRATION_CONTROLLER_RECORD=str(unified if group=="g2" else calibration),
        CARE_FULL_WORLD_CONTACTS="true",CARE_WORLD_CONTACT_ROOT=str(output.parent/"contacts"),
        CARE_WORLD_CONTACT_PLUGIN=str(workspace/".runtime_tmp/libc618_contact_journal.so"),OPENBLAS_NUM_THREADS="1")
    control=load(output/"runner.json");source=Path(control["root"])
    if any(digest(source/p)!=v for p,v in control["files"].items()):raise ValueError("Frozen H6 launcher changed")
    args=[sys.executable,"-B",str(source/"experiments/online_handoff_612/run_baseline.py"),"--workspace",str(workspace),"--scene",scene,"--tag",tag,
          "--stage",settings["stage"],"--source-tree",settings["source"],"--native",settings["native"],
          "--safety-native",settings["safety_native"],"--tracking-envelope",str(study/"612_round5/e1/tracking_envelope.json")]
    args+=["--speed-envelope",str(study/"612_round6/f2/tracking_speed_envelope.json")] if group=="baseline" else ["--unified-envelope",str(unified)]
    dest=output/group;dest.mkdir(parents=True,exist_ok=True)
    with (dest/(tag+".run.log")).open("a") as log:
        rc=subprocess.run(args,cwd=workspace,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    entry=verify_window(workspace,output,config,group,tag)
    entry.update(group=group,scene=scene,repeat=repeat,runner_exit_code=rc)
    attempts.append(entry);save(record_path,attempts)
    print(json.dumps(entry),flush=True)
    # An armed interrupted motion must be inspected before another trial. A positive
    # recorded contact remains a measured safety outcome in its fully covered window.
    if entry["reason"]=="armed_incomplete":
        raise RuntimeError("An armed run ended early, preserve its physical evidence: "+tag)
    return entry


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--group",choices=["baseline","g2"])
    p.add_argument("--scene",choices=["clutter","empty"])
    p.add_argument("--repeat",type=int,choices=[1,2,3])
    a=p.parse_args();r=a.workspace.resolve()
    if a.freeze:freeze(r)
    else:
        if None in (a.group,a.scene,a.repeat):p.error("a group, scene and replicate are required")
        run_pair(r,a.group,a.scene,a.repeat)
