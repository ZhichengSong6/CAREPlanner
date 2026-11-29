"""Extract Round 7's two zero-commit windows and seven delayed decisions for H1."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID, states_from_grid
from replay_observation_wait import rows, latest, original_state, flatten
from slow_motion_attribution import messages
from slow_motion_solves import trajectories
from run_disposition_component import build, exercise


CASES = {
    "c617g2empty1retry1": (1,),
    "c617g2empty3retry2": (1,),
    "c617g2cleanclutter1": (105,),
    "c617g2clutter2": (101,),
    "c617g2clutter3retry1": (67, 77),
    "c617g2empty2retry1": (81, 83, 87),
}
ZERO = {"c617g2empty1retry1", "c617g2empty3retry2"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def trajectory_hash(values):
    return sha(np.asarray(values, dtype="<f8").tobytes(order="C"))


def native_records(runtime, tag, label):
    lines = []
    files = (runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs") / "latest").glob("rosout.log*")
    for path in files:
        for line in path.open(errors="replace"):
            suffix = line.partition("] [" + label + "] ")[2]
            if suffix:
                lines.append(dict(re.findall(r"(\w+)=([^\s]+)", suffix)))
    return lines


def original_grids(archive, requested):
    raw = archive.read("run/geometry_observations.bag")
    result = {}
    with open_bag(raw) as bag:
        for _, message, _ in bag.read_messages(topics=[GRID]):
            ns = message.header.stamp.to_nsec()
            if ns in requested:
                state = states_from_grid(message)
                # Grid payload may appear more than once; do not overwrite another map version.
                record = dict(stamp_ns=ns, seq=message.header.seq,
                              state_sha256=sha(state.tobytes()), wire_data_sha256=sha(message.data),
                              blocker_state=int(state.reshape((message.height,message.width,
                                   message.fields[4].count))[18,17,4]))
                result.setdefault(ns, []).append(record)
    return result, sha(raw)


def fixture_settings(root, cases, output):
    source={}
    text=[]
    profile="src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml"
    recording="scripts/run_phase_c4_4_verified_regime_smoke.sh"
    for tag in CASES:
        rt=root/".runtime_tmp"/tag/"baseline/fixed/runtime"
        argv=next((f for f in sorted((rt/"outputs/cdf_model_ab"/(tag+"_ros_logs")/"latest").glob("roslaunch*.log"))
                  if "config_file:="+str(rt/profile) in f.read_text(errors="replace") and
                     "phaseC4_4_verified_regime_planner.launch" in f.read_text(errors="replace")),None)
        if argv is None:raise ValueError("no original launch proof for "+tag)
        parsed=yaml.safe_load((rt/profile).read_bytes());cfg=parsed["mpc"];local=parsed["local_planner"];joints=parsed["joint_names"]
        if local["executed_command_topic"]!="/care_arm/arm_group_velocity_controller/command":raise ValueError("changed original command source")
        bounds=dict(q_min_rad=[cfg["joint_position_limits"][j]["lower"] for j in joints],
            q_max_rad=[cfg["joint_position_limits"][j]["upper"] for j in joints],
            dq_max_rad_s=[cfg["joint_velocity_limits"][j] for j in joints],
            ddq_max_rad_s2=[cfg["joint_acceleration_limits"][j] for j in joints])
        archive,=rt.glob("*live_"+tag+".zip")
        with ZipFile(archive) as z:commands=rows(z,"actuator_command")
        source[tag]=dict(yaml_sha256=sha((rt/profile).read_bytes()),launch_args_sha256=sha(argv.read_bytes()),
            original_execution_command_topic=local["executed_command_topic"],recording_script_sha256=sha((rt/recording).read_bytes()),
            nominal_intervals=local["num_intervals"],horizon_s=local["horizon_duration"],joint_names=joints,limits=bounds,incidents=[])
        for incident in [r for r in cases if r["tag"]==tag]:
            stamp=int(incident["native_failure"]["ros_ns"]);r=latest(commands,stamp)
            command=[float(r["field.data"+str(j)]) for j in range(len(joints))]
            source[tag]["incidents"].append(dict(seq=incident["seq"],native_failure_ns=stamp,command_recorded_ns=int(r["%time"]),stream_command=command))
            text.append(flatten([tag,incident["seq"],local["num_intervals"],local["horizon_duration"],*bounds["q_min_rad"],
                *bounds["q_max_rad"],*bounds["dq_max_rad_s"],*bounds["ddq_max_rad_s2"],*command]))
    output.mkdir(parents=True,exist_ok=True)
    (output/"native_case_settings.txt").write_text("\n".join(text)+"\n")
    (output/"archived_fixture_context.json").write_text(json.dumps(source,indent=2)+"\n")
    return output/"native_case_settings.txt"


def extract(root, output):
    historic = root / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round7"
    output.mkdir(parents=True, exist_ok=True)
    incidents = []
    zero_traces = []
    component = []
    wrist_events = []
    for tag, cases in CASES.items():
        score = json.loads((historic / "g3/windows" / (tag + ".json")).read_bytes())
        byseq = {f["seq"]: f for f in score["final_failures"]}
        extended = json.loads((historic / "g3/late_recovery_chains" / (tag + ".json")).read_bytes())
        chains = {f["failure"]["seq"]: f for f in extended["chains"]}
        runtime = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
        archive, = runtime.glob("*RESULT*.zip")
        archive_sha = sha(archive.read_bytes())
        if not archive_sha == score["archive_sha256"] == extended["archive_sha256"]:
            raise ValueError(tag + " source mismatch")
        native = native_records(runtime, tag, "F1_FINAL_FAILURE")
        observation = runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
        with ZipFile(archive) as z:
            wire = {int(f["seq"]): (t, f) for t, f in messages(z, "verification_outcome")
                    if f.get("execution_stamp_ns") == "0" and f.get("committed") == "0"}
            prefix = rows(z, "repair_prefix_selection")
            projections = [json.loads(line) for line in observation.read_text().splitlines()]
            raw_paths = trajectories(z, "raw_candidate_trajectory")
            references = trajectories(z, "task_trajectory")
            summaries = list(messages(z, "local_planner_summary"))
            if tag in ZERO:
                zero_trace = extract_zero(tag, runtime, z, raw_paths, summaries, score, wire)
                zero_traces.append(zero_trace)
            if tag == "c617g2cleanclutter1":
                for seq, (received, f) in wire.items():
                    if f["safety_gate"] != "state_evidence":
                        continue
                    detail = json.loads(f["wrist_evidence"])
                    wrist_events.append(dict(seq=seq, received_ns=received, raw_ns=int(f["raw_candidate_stamp_ns"]),
                        audit_ns=int(f["audited_trajectory_stamp_ns"]), source="candidate_final_wrist",
                        reason=detail["reason"], detail=detail, archive_sha256=archive_sha))
            for seq in cases:
                stamp, f = wire[seq]
                event = byseq[seq]
                native_event, = [v for v in native if v["seq"] == str(seq) and v["raw"] == str(event["raw"])]
                chain = chains.get(seq, {})
                start = next((s for s in score["actual_starts"]
                              if event.get("next_plan") and int(s["plan"]) == event["next_plan"]), None)
                measured = original_state(z, int(native_event["ros_ns"]))
                if tag in ZERO:
                    assert f["safety_gate"]=="monitor_infeasible" and f["blocker_cell"]=="18,17,4"
                detail = dict(tag=tag,seq=seq,source_archive_sha256=archive_sha,
                    native_failure=native_event, historical_interval=event, historical_next_first_cdf=start,
                    physical_planner_states=chain.get("physical_and_planning_states", []),
                    blocked_states=chain.get("native_blocked_states", []),
                    observation_owner_at_receipt=chain.get("r1_at_receipt"),
                    historical_joined_replacements=chain.get("replacement_owned_by_this_refusal"),
                    confirmed_witness=chain.get("audited_frontier", []), measured=measured,
                    included_reason="zero_commit_initial_refusal" if tag in ZERO else "official_clean_L2_outside_2s")
                incidents.append(detail)
                r1token=(chain.get("r1_at_receipt") or {}).get("token","none")
                selected=next((o["fields"] for o in reversed(projections)
                             if o.get("stage")=="scheduled" and o["ros_s"]<=stamp/1e9 and
                             o["fields"].get("observation_token")==r1token),{})
                bound=latest(prefix,stamp)
                peak=float(np.max(np.abs(raw_paths[event["raw"]][:6,7:14])))
                source_mode=next((field.get("repair_mode") for _,field in reversed(summaries)
                       if field.get("event")=="plan_started" and field.get("plan_seq")==native_event["owner_plan"]),None)
                repair=0 if tag in ZERO else 1
                component.extend(["CASE "+flatten((tag,seq,native_event["ros_ns"],event["raw"],event["audit"],
                    native_event["owner_plan"],native_event["owner_epoch"],repair,measured["measured_stamp_ns"],
                    measured["reference_stamp_ns"],peak,r1token,native_event["running"])),
                    flatten(measured["q"]+measured["dq"]+measured["goal_q"]+measured["goal_xyz"]+measured["goal_quat"]),
                    flatten([int(bool(selected)),*selected.get("q_vis",[0.]*7),*selected.get("q_vis_joint_mask",[0.]*7)]),
                    flatten([bound["field."+key] for key in ("session","revision","prefix_s","brake_dt_s","brake_steps")]
                            +[bound["field.acceleration"+str(j)] for j in range(7)]),
                    " ".join(k+"="+v for k,v in f.items())])
                ref=references[measured["reference_stamp_ns"]]
                component.append(str(len(ref)))
                component.extend(flatten(r) for r in ref)
                p=raw_paths[event["raw"]];component.append(str(len(p)))
                component.extend(flatten(r) for r in p)
                if source_mode is not None and int(source_mode)!=repair:
                    raise ValueError("Incorrect mode")
    physical=json.loads((historic/"online/execution_floor/c617g2cleanclutter1_state_evidence.json").read_bytes())
    assert len(wrist_events)==2 and len(incidents)==9
    for name,payload in (("zero_commit",zero_traces),("receipts",incidents),
                         ("state_evidence",{"final_candidate":wrist_events,"execution":physical})):
        (output/(name+".json")).write_text(json.dumps(payload,indent=2)+"\n")
    (output/"native_case_inputs.txt").write_text("\n".join(component)+"\n")


def extract_zero(tag,runtime,z,raws,summaries,score,wire):
    attempts=score["actual_starts"]
    committed=trajectories(z,"committed_trajectory")
    assert len(attempts)==2 and not committed and len(raws)==1 and len(wire)==1
    actual_queries=trajectories(z,"local_gcdf_query")
    refused,=[e for e in native_records(runtime,tag,"MONITOR_REFUSAL") if e.get("action")=="raw_not_resubmitted"]
    admission=list(messages(z,"candidate_admission_status"))
    first=wire[1][1]
    assert int(refused["raw_candidate_stamp_ns"]) not in raws and first["safety_gate"]=="monitor_infeasible"
    assert {f.get("raw_candidate_stamp_ns") for _,f in admission if f.get("raw_candidate_stamp_ns")}==set(map(str,raws))
    grid_stamp=int(first["map_stamp_ns"])
    wanted={grid_stamp}
    grids,bag_sha=original_grids(z,wanted)
    assert grid_stamp in grids
    rounds=[]
    for start in attempts:
        plan=start["plan"];query=int(start["query"])
        ref=original_state(z,query)
        s=next(f for _,f in summaries if f.get("event")=="plan_started" and f.get("plan_seq")==plan)
        rounds.append(dict(plan=int(plan),first_query_ns=query,first_query_numeric_sha256=trajectory_hash(actual_queries[query]),
            first_query_q=actual_queries[query][0,:7].tolist(), init=s["init"], measured_and_goal=ref,
            warm_start_evidence="published CDF seed", qp_solver_input_sha256=None,
            planner_published_raw_numeric_sha256=trajectory_hash(next(iter(raws.values()))) if plan=="1" else None,
            planner_unpublished_output_sha256=None, final_selector_map_stamp_ns=grid_stamp if plan=="1" else None))
    return dict(tag=tag,archive_sha256=score["archive_sha256"],geometry_bag_sha256=bag_sha,
        original_refused_grid=grids[grid_stamp],last_signed=None,last_possible_execution=None,
        initial_negative_final=first,raw_suppression=refused,actual_starts=rounds,
        admission_ids=sorted({f["raw_candidate_stamp_ns"] for _,f in admission if f.get("raw_candidate_stamp_ns")}),
        observed_following_starts=0,measured_L1_s=score["L1_confirmed_s"],
        equal_interpreted_shape="Native duplicate branch compared relative p, v, a, time, prefix and start(<1mrad).",
        input_identity="The full PIQP matrix/solver warm state, exact selector maps at each PIQP solve and bytes of the second withheld output were not recorded. No exact same-input/same-output SHA claim.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--native-build",type=Path)
    parser.add_argument("--source-checkout",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--scratch",type=Path)
    parser.add_argument("--reuse-extracted",action="store_true")
    parser.add_argument("--run-only",action="store_true")
    opts=parser.parse_args()
    root=opts.workspace.resolve();out=opts.output.resolve()
    if not opts.reuse_extracted:extract(root,out)
    if opts.native_build:
        if not opts.scratch:parser.error("--scratch is required for the native component")
        scratch=opts.scratch.resolve();scratch.mkdir(parents=True,exist_ok=True)
        runtime=root/"outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
        src=opts.source_checkout.resolve()
        fixture=src/"scripts/test_phase_e_replan_ladder_component.cpp"
        env=[str(src/"src/care_confidence_map/include"),str(runtime/"devel/include")]
        if os.environ.get("CPLUS_INCLUDE_PATH"):env.append(os.environ["CPLUS_INCLUDE_PATH"])
        os.environ["CPLUS_INCLUDE_PATH"]=":".join(env)
        if not opts.run_only:build(src,opts.native_build.resolve(),runtime,scratch,fixture)
        cases_source=out/"receipts.json"
        if not cases_source.exists():cases_source=out.parent/"receipts.json"
        original_settings=fixture_settings(root,json.loads(cases_source.read_bytes()),out)
        os.environ.update(CARE_H1_INPUT=str(out/"native_case_inputs.txt"),CARE_H1_CASE_SETTINGS=str(original_settings),
            CARE_H1_GEOMETRY=str(runtime/"src/arm_description/urdf"),CARE_ROLLING_TASK_OBSERVATION="true")
        receipt=out/"native_component.json"
        exercise(scratch/"disposition_fixture",opts.native_build.resolve(),fixture,receipt,[
            "Two real zero-commit initial states, nominal curves, authentic monitor refusals and changed native CDF proposals",
            "Seven individual original L2 failures, including incumbent work and two open replacement triggers",
            "No prior shape or unreviewed path ever signed by this component"])
        data=json.loads(receipt.read_bytes())
        log=(scratch/"fixture.log").read_text().splitlines()
        stages=[dict(token.split("=",1) for token in row.split()[1:]) for row in log if row.startswith("LADDER_STAGES ")]
        watchdog=[dict(token.split("=",1) for token in row.split()[1:]) for row in log if row.startswith("LADDER_WATCHDOG ")]
        if len(stages)!=2 or len(watchdog)!=1 or len(data["observed"])!=9:
            raise ValueError("incomplete actual-state and tier coverage")
        cases={row["tag"]+":"+row["seq"] for row in data["observed"]}
        if cases!={tag+":"+str(seq) for tag,seqs in CASES.items() for seq in seqs}:
            raise ValueError("wrong incident identity in native receipt")
        data.update(archive_input_sha256=sha((out/"native_case_inputs.txt").read_bytes()),
            archived_native_settings_sha256=sha(original_settings.read_bytes()),
            named_and_actual_query_9=len(cases), controlled_later_tiers=stages, controlled_idle_watchdog=watchdog,
            explicit_scope="Private master, production scheduling and first CDF query, frozen actual inputs. The complete historical GCDF worker replies and internal incumbent were not recorded. No new signature, physical motion or field L2 denominator is asserted.")
        receipt.write_text(json.dumps(data,indent=2)+"\n")
