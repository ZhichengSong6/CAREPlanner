"""Audit actual F1 starts, liveness and the retained execution-owner regressions."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from compute_fixed_mount_mask import RobotGeometry
from historical_liveness import Clock, goals, intersection, recorded_state_runs, subtract, union
from slow_motion_attribution import messages

STUDY = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
SOURCES = Path(__file__).resolve().parents[2]
FIELDS = re.compile(r"([^\s=]+)=([^\s]*)")
PLANS = re.compile(rb"\[([0-9]+\.[0-9]+),\s*([0-9]+\.[0-9]+)\]: \[LocalSparseSCPPlanner\] plan (\d+) started reason=(\S+)")
NATIVE = re.compile(r'\[(F1_\w+|LIVENESS_SAMPLE|LIVENESS_STALL|TASK_DISPOSITION)\] (.*)')
FAILED = {"unsafe","timeout","protocol_invalid"}


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def numpy_scalar(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f"Unexpected JSON value: {type(value).__name__}")


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=numpy_scalar)+"\n")


def paths(root, stage, tag):
    case = stage / "window_inputs" / tag
    if not case.exists():
        case = root / ".runtime_tmp" / tag
    runtime = case / "baseline/fixed/runtime"
    archive = next(runtime.glob("*live_"+tag+".zip"))
    bounds = json.loads((case/"baseline/runs"/(tag+".json")).read_bytes())["result"]["benchmark_window"]
    return runtime, archive, bounds


def markers(runtime, tag, z, w):
    # The raw rosout record is not interleaved. Some pre-F1 retention projections
    # did not retain F1 names, so also read the independent stdout and deduplicate.
    logs = list((runtime/"outputs/cdf_model_ab"/(tag+"_ros_logs")).glob("*/rosout.log*"))
    chunks=[]
    for path in logs:
        with path.open(errors="replace") as stream:
            for line in stream:
                if "] [topics: " in line:
                    chunks.append(line.partition("] [topics: ")[2].partition("] ")[2])
    chunks.extend(z.read("logs/controlled.log").decode(errors="replace").splitlines())
    required={"F1_LIVENESS":"silent","F1_FINAL_FAILURE":"recovery",
              "F1_PLAN_STARTED":"query","F1_FINAL_RESOLVED":"outcome",
              "LIVENESS_SAMPLE":"terminal_reason","LIVENESS_STALL":"terminal_reason"}
    out={}
    for line in chunks:
        m=NATIVE.search(line)
        if not m:
            continue
        event=m[1]
        f=dict(FIELDS.findall(m[2]))
        if required.get(event) and required[event] not in f:
            continue
        if event=="F1_FINAL_RESOLVED" and not {"elapsed_wall_s","elapsed_sim_s"}.intersection(f):
            continue
        if not f.get("wall_ns","").isdigit():
            continue
        wall=int(f["wall_ns"])*1e-9-w["start_wall_unix_s"]
        out.setdefault((event,int(f["wall_ns"])),dict(f,event=event,wall=wall))
    return sorted(out.values(),key=lambda x:x["wall"])


def identity(row):
    return tuple(int(row[k]) for k in ("raw_candidate_stamp_ns","audited_trajectory_stamp_ns","seq"))


def native_recovery_wall_seconds(receipt, resolved):
    if "elapsed_wall_s" in resolved:
        return float(resolved["elapsed_wall_s"])
    if receipt is None:
        return None
    delay_ns = int(resolved["wall_ns"]) - int(receipt["wall_ns"])
    if delay_ns < 0:
        raise ValueError("Recovery precedes its own failure receipt on the wall clock")
    return delay_ns * 1e-9


def physical_hold(state,source):
    return "HOLD" in state or source.endswith("_hold")


def silent_coverage(clock, starts, terminals, definite_eligible, possible_eligible):
    # A request, solve already running, or queued replacement does not reset age.
    live=[r for r in starts if r<=clock.duration]
    recent_work=union([(s,s+2.) for s in live]+[(0.,2.)] if not any(t<=0 for t in live)
                      else [(s,s+2.) for s in live])
    recent_work=union(recent_work+terminals)
    return (subtract(definite_eligible,recent_work),subtract(possible_eligible,recent_work))


def score(root,stage,tag,out):
    clock_module = str(root / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup")
    if clock_module not in sys.path:
        sys.path.insert(0, clock_module)
    runtime,archive,w=paths(root,stage,tag)
    model=root/STUDY/"612_round2/replay_runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    trace=runtime/"outputs/cdf_model_ab"/(tag+"_observation.jsonl")
    with ZipFile(archive) as z:
        events=markers(runtime,tag,z,w)
        native=defaultdict(list)
        for e in events: native[e["event"]].append(e)
        clock=Clock(z,map(json.loads,trace.read_text().splitlines()),w,[])
        duration=clock.duration
        def within(row):return 0<=row["wall"]<=duration
        starts=native["F1_PLAN_STARTED"]
        gated=bool(starts or native["F1_LIVENESS"])
        source="first_published_CDF_query" if gated else "legacy_solver_start"
        if not starts and not gated:
            starts=[dict(wall=(float(wa)-w["start_wall_unix_s"])*clock.scale,
                         plan=int(plan),ros_ns=round(float(ros)*1e9),trigger=why.decode())
                    for wa,ros,plan,why in PLANS.findall(z.read("logs/controlled.log"))]
            # Fill possible stdout omissions with the original per-plan armed message.
            have={int(x["plan"]) for x in starts}
            for t,f in messages(z,"local_planner_summary"):
                plan=int(f["plan_seq"])
                if f.get("event")=="plan_started" and plan not in have:
                    lo,hi=clock.bracket(t*1e-9);have.add(plan)
                    starts.append(dict(wall=(lo+hi)/2,wall_bound_s=[lo,hi],plan=plan,ros_ns=t,trigger=f.get("request_reason")))
        starts.sort(key=lambda e:e["wall"])
        tracker=[(int(f["sample_ros_ns"])*1e-9,physical_hold(f["execution_state"],f["source"])) for _,f in messages(z,"tracker_summary")]
        held,maybe_held=recorded_state_runs(clock,*zip(*tracker),.5)
        outside,maybe_out,goal_info=goals(z,RobotGeometry(model),w,clock)
        named=[]
        for e in native["TASK_DISPOSITION"]:
            if e.get("stage")!="intent":
                continue
            if e.get("state","").startswith("task_terminal_"):
                named.append([e["wall"],duration])
            elif named:
                named[-1][1]=min(named[-1][1],e["wall"])
        # In diagnostic builds these samples also see the existing software-fault terminal.
        for group in zip(native["F1_LIVENESS"],native["F1_LIVENESS"][1:]):
            a,b=group
            if a.get("terminal")=="1" and b.get("terminal")=="1" and b["wall"]-a["wall"]<=.65:
                named.append([a["wall"],b["wall"]])
        low,high=silent_coverage(clock,[e["wall"] for e in starts],named,
                                 intersection(held,outside),intersection(maybe_held,maybe_out))
        sample=[x for x in native["F1_LIVENESS"] if within(x)]
        legacy=[x for x in native["LIVENESS_SAMPLE"]+native["LIVENESS_STALL"] if within(x)]
        rec={ (int(x["raw"]),int(x["audit"]),int(x["seq"])):x for x in native["F1_FINAL_FAILURE"] }
        resolved={ (int(x["raw"]),int(x["audit"]),int(x["seq"])):x for x in native["F1_FINAL_RESOLVED"] }
        start_times=[r["wall"] for r in starts]
        plan_by_id={int(r["plan"]):r for r in starts}
        failures=[]
        for t,f in messages(z,"verification_outcome"):
            if not w["start_ros_ns"]<=t<=w["end_ros_ns"] or f["committed"]!="0" or f["result"] not in FAILED:
                continue
            key=identity(f)
            lo,hi=clock.bracket(t*1e-9)
            receipt=rec.get(key)
            pair=resolved.get(key)
            accepted="not_instrumented"
            outcome="censored_window"
            wait=None;next_plan=None
            if gated:
                accepted=receipt["recovery"] if receipt else "missing_identity"
                if pair and within(pair) and pair["outcome"]=="actual_plan":
                    real=plan_by_id.get(int(pair["next_plan"]))
                    if not real or not within(real) or not receipt or (int(receipt["goal"])!=int(real["goal"])):
                        raise ValueError(f"{tag}: inconsistent native next-plan identity {key}")
                    outcome="actual_plan";wait=native_recovery_wall_seconds(receipt,pair);next_plan=int(pair["next_plan"])
                elif pair and within(pair) and pair["outcome"]=="named_terminal":
                    if pair.get("terminal_reason","none")=="none":raise ValueError("anonymous terminal")
                    outcome="named_terminal";wait=native_recovery_wall_seconds(receipt,pair)
            else:
                # At a tied ROS clock do not promote a start that preceded the receipt.
                i=bisect_left(start_times,hi)
                if i<len(starts) and starts[i]["wall"]<=duration:
                    next_plan=int(starts[i]["plan"]);outcome="actual_plan"
                    wait=starts[i]["wall"]-(lo+hi)*.5
            case=dict(raw=key[0],audit=key[1],seq=key[2],result=f["result"],gate=f["safety_gate"],
                      kind=f.get("failure_kind"),subreason=f.get("state_evidence_subreason"),ros_ns=t,
                      receipt_wall_bounds_s=[float(lo),float(hi)],route=accepted,outcome=outcome,
                      next_plan=next_plan,wait_wall_s=wait,censor_lower_wall_s=None if wait is not None else max(0,duration-hi),
                      within_2s=wait is not None and wait<=2.)
            failures.append(case)
        quiet=sum(e.get("silent")=="1" for e in sample)
        lengths=lambda spans:sum(max(0.,b-a) for a,b in spans)
        result=dict(tag=tag,archive_sha256=sha(archive),goal_geometry_sha256=sha(model),window_wall_s=duration,
                    actual_start_source=source,actual_starts=[x for x in starts if within(x)],
                    L1_confirmed_s=float(lengths(low)),L1_possible_s=float(lengths(high)),
                    L1_confirmed_spans_s=low,L1_possible_spans_s=high,goal_samples=goal_info,
                    L1_native=summarize_samples(sample,quiet),legacy_C1_counts=dict(Counter(x["event"] for x in legacy)),
                    L2_total=len(failures),L2_within_2s=sum(e["within_2s"] for e in failures),
                    final_failures=failures,old_execution_negatives_not_in_denominator=True,
                    max_clock_bracket_ms=1000*float(np.diff(clock.wall).max()))
        if tag=="c615e1rempty1":
            failure=next(f for f in failures if f["raw"]==40651000000 and f["audit"]==40708000000)
            after=[e for e in legacy if e["wall"]>=failure["receipt_wall_bounds_s"][1]]
            fields=("event","tracker_state","tracker_source","plan_requested","plan_running","outside_goal","terminal_reason","candidate_replacement_pending","state_evidence_retry_pending")
            counts=Counter(tuple(e.get(k) for k in fields) for e in after)
            result["incident_C1_postfailure"]=[dict(zip(fields,vals),samples=n) for vals,n in counts.items()]
            tracker_modes=[]
            for stamp,f in messages(z,"tracker_summary"):
                if not failure["ros_ns"] < stamp <= w["end_ros_ns"]:
                    continue
                state=(f["execution_state"],f["source"])
                if not tracker_modes or state!=tuple(tracker_modes[-1]["state_and_source"]):
                    tracker_modes.append(dict(ros_ns=stamp,state_and_source=state))
            result["incident_tracker_transitions"]=tracker_modes
            result["incident_unreset"]="After tracking_stop_replan_measured consumed the tracker stop-edge, the rejected candidate left no pending new task and no terminal. The existing one-shot remains attached to its stopped execution. Replan restores task demand without changing that safety latch."
    save(out/"windows"/(tag+".json"),result)
    return result


def summarize_samples(sample,quiet):
    return dict(samples=len(sample),silent_samples=quiet,unmeasured=sum(x.get("measured")!="1" for x in sample),
                stale_tracker=sum(x.get("tracker_fresh")!="1" for x in sample))


def execution_regression(root,out,exe):
    stages=root/STUDY/"612_round5"
    result=[]
    with tempfile.TemporaryDirectory() as tmp:
        payload=Path(tmp)/"negative.log"
        with payload.open("wb") as sink:
            for stage in ["e1","e1r"]:
                for d in sorted((stages/stage/"window_inputs").glob("c615*")):
                    tag=d.name;runtime,archive,w=paths(root,stages/stage,tag)
                    window_audits=Counter();stages_at_alarm=Counter();by_owner=Counter()
                    with ZipFile(archive) as z:
                        owners=defaultdict(set)
                        for _,f in messages(z,"execution_audit_identity"):
                            owners[int(f["audit_trajectory_stamp_ns"])].add(int(f["execution_stamp_ns"]))
                        with z.open("run/execution_vbc_summary.csv") as stream:
                            for line in stream:
                                if line[:1].isdigit():
                                    t,msg=line.split(b",",1)
                                    if w["start_ros_ns"]<=int(t)<=w["end_ros_ns"] and b"has_violation=1 " in msg:
                                        sink.write(msg.rstrip()+b"\n")
                                        f=dict(FIELDS.findall(msg.decode()))
                                        audit=int(f["trajectory_stamp_ns"])
                                        if len(owners[audit])!=1:raise ValueError("Execution owner ambiguous")
                                        owner=next(iter(owners[audit]))
                                        by_owner[owner]+=1;window_audits[audit]+=1
                    if window_audits:
                        previous=stages/stage/"execution_rechecks"/(tag+".csv")
                        with previous.open() as stream:
                            historical=list(csv.DictReader(stream))
                        if Counter(int(r["audit_trajectory_stamp_ns"]) for r in historical)!=window_audits:
                            raise ValueError("Disagrees with the complete archived execution rechecks")
                        stages_at_alarm.update(r["tracker_state_at_recheck"] for r in historical)
                    result.append(dict(stage=stage,tag=tag,archive_sha256=sha(archive),
                                       negative_execution_receipts=sum(by_owner.values()),
                                       audit_identities=len(window_audits),owners=by_owner,tracker_states=stages_at_alarm))
        native=subprocess.check_output([str(exe.resolve()),str(payload)],text=True).strip()
        n=sum(r["negative_execution_receipts"] for r in result)
        if f"retired_execution_negative_count={n} " not in native or n!=1993:
            raise ValueError("Recorded historical negative audit counts changed")
    receipt=dict(native_result=native,negative_payload_count=n,rows=result,native_test_sha256=sha(exe))
    save(out/"historical_execution_identity.json",receipt)
    return receipt


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace",type=Path,required=True);ap.add_argument("--stage",type=Path)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--tags",nargs="*",default=[])
    ap.add_argument("--execution-regression",type=Path)
    a=ap.parse_args();root=a.workspace.resolve()
    if a.execution_regression:print(execution_regression(root,a.output,a.execution_regression)["native_result"],flush=True)
    for t in a.tags:
        r=score(root,a.stage,t,a.output)
        print(t,r["L1_confirmed_s"],r["L1_possible_s"],r["L2_within_2s"],r["L2_total"],flush=True)
