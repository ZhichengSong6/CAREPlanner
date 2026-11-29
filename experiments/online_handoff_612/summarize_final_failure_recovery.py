"""Expose the actual outstanding gate and its release for nonzero L1 and late L2 intervals."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

from audit_final_failure_recovery import STUDY, paths, save, sha

PREFIX = re.compile(r"\[(\d{10}\.\d+),\s*(\d+\.\d+)\]:\s*(.*)")
START = re.compile(r"\[LocalSparseSCPPlanner\] plan (\d+) started reason=(\S+)")
FIELDS = re.compile(r"([^\s=]+)=([^\s]+)")


def recorded_start_reasons(runtime, tag):
    # Other nodes share the stdout pipe and may overwrite half of a trigger name.
    projection = runtime.parents[2] / "native_tracker_events.log"
    rosout = runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs")
    sources = [projection] if projection.is_file() else sorted(rosout.glob("*/rosout.log*"))
    reasons = {}
    for source in sources:
        with source.open("rb") as lines:
            for line in lines:
                if b"[LocalSparseSCPPlanner] plan " not in line:
                    continue
                text = line.decode(errors="replace")
                m = START.search(text)
                if m and text.split(" ", 1)[0].replace(".", "", 1).isdigit():
                    reasons[int(m[1])] = (float(text.split(" ", 1)[0]), m[2])
    return reasons


def trace(z,w,starts):
    out=[]
    for line in z.read("logs/controlled.log").decode(errors="replace").splitlines():
        m=PREFIX.search(line)
        if not m:continue
        t=float(m[1])-w["start_wall_unix_s"];s=m[3]
        start=START.match(s)
        if start:
            plan = int(start[1])
            ros = float(m[2])
            measured = starts.get(plan)
            reason = measured[1] if measured and abs(measured[0] - ros) < .05 else start[2]
            out.append(dict(wall_s=t,ros_s=ros,event="START",plan=plan,reason=reason));continue
        mr=re.match(r"^\[(PLAN_START_FAILED|PLAN_BLOCKED|F1_LIVENESS|F1_FINAL_FAILURE|F1_FINAL_RESOLVED|REPLACEMENT_RESULT|TASK_DISPOSITION)\]",s)
        if not mr:continue
        f=dict(FIELDS.findall(s))
        keep=("plan","plan_seq","gate","raw","seq","outcome","next_plan","reason","duration_s","state","stage","recovery",
              "request_id","generation_result","mode_epoch","new_token","query_stamp_ns","remaining",
              "plan_request_reason","terminal_reason","tracker_source","plan_requested","plan_running","candidate_replacement_pending","replacement_trigger_pending","state_retry_pending")
        out.append(dict(wall_s=t,ros_s=float(m[2]),event=mr[1],**{k:f[k] for k in keep if k in f}))
    return sorted(out,key=lambda x:x["wall_s"])


def finish(tag,clock_start,clock_end,rows,actual):
    nearest=lambda x:abs(x["wall"]-clock_end)
    support=sorted(actual,key=nearest)
    resolution=support[0] if support and nearest(support[0])<=.05 else None
    records=[x for x in rows if clock_start-.01<=x["wall_s"]<=clock_end+.035]
    plan=next((x for x in records if x["event"]=="START" and resolution and int(x["plan"])==int(resolution["plan"])),None)
    failed=Counter(x["reason"] for x in records if x["event"]=="PLAN_START_FAILED" and x.get("reason"))
    flags=Counter(x["plan_request_reason"] for x in records if x["event"]=="F1_LIVENESS" and x.get("plan_request_reason"))
    gated=Counter(x["reason"] for x in records if x["event"]=="PLAN_BLOCKED" and x.get("reason"))
    if failed.get("waiting_visibility_obligation"):
        cause="waiting_for_observation_waypoint"
    elif (any(gated.get(k) for k in ["safe_frontier_blocked","final_vbc_no_progress_blocked","repair_no_progress_blocked"]) or
          any("no_progress_hold" in key for key in flags)):
        cause="documented_no_progress_then_plan" if resolution else "documented_no_progress_to_window_end"
    elif any("replacement" in k for k in list(gated)+list(flags)):
        cause="replacement_lease_or_trigger"
    elif any("state_evidence" in k for k in list(gated)+list(flags)):
        cause="fresh_state_or_evidence_wait"
    elif not resolution:
        cause="unresolved_or_window_end"
    else:
        cause="other_identified_events_in_timeline"
    return dict(tag=tag,from_wall_s=clock_start,to_wall_s=clock_end,cause=cause,
                actual_plan_at_end=None if not resolution else resolution["plan"],
                observed_start_trigger=None if not plan else plan["reason"],native_block_intervals_ending_in_range=gated,
                startPlan_early_returns=failed,watchdog_gate_samples=flags,timeline=records)


def analyze(root,stage,out):
    rows=[];intervals=[];bad=[];branches=Counter()
    for tag in sorted(p.stem for p in (out/"windows").glob("*.json")):
        result=json.loads((out/"windows"/(tag+".json")).read_bytes())
        if tag.startswith("c615"):phase=root/STUDY/"612_round5/e1r"
        elif tag.startswith("c616b"):phase=stage/"base"
        elif tag.startswith("c616f1"):phase=stage/"f1"
        elif tag.startswith("c616f2"):phase=stage/"f2"
        elif tag.startswith("c616f3"):phase=stage/"f3"
        else:continue
        runtime,archive,w=paths(root,phase,tag)
        with ZipFile(archive) as z:ev=trace(z,w,recorded_start_reasons(runtime,tag))
        for a,b in result["L1_confirmed_spans_s"]:
            context=finish(tag,max(0,a-2.),b,ev,result["actual_starts"])
            context.update(silent_from_wall_s=a,silent_s=b-a)
            intervals.append(context)
        counted=Counter()
        for f in result["final_failures"]:
            if f["within_2s"]:
                outcome="confirmed_within_2s"
            elif f["wait_wall_s"] is not None:
                outcome="confirmed_late"
            elif f["censor_lower_wall_s"]>=2.:
                outcome="no_start_or_terminal_within_2s"
            else:
                outcome="censored_before_2s"
            counted[outcome]+=1;branches[(tag,f["result"],f["gate"],f.get("kind") or "none",f["route"],outcome)]+=1
            if not f["within_2s"]:
                a=f["receipt_wall_bounds_s"][0]
                end=next((float(x["wall"]) for x in result["actual_starts"] if x.get("plan") and
                          str(x["plan"])==str(f["next_plan"])),result["window_wall_s"])
                bad.append(dict(failure=f,disposition=outcome,**finish(tag,a,end,ev,result["actual_starts"])))
        rows.append(dict(tag=tag,L1_wall_s=result["L1_confirmed_s"],L1_possible_wall_s=result["L1_possible_s"],
            L1_native_silent_ticks=result["L1_native"]["silent_samples"],L2_pass=result["L2_within_2s"],
            L2_total=result["L2_total"],L2_missed_with_2s_observed=counted["confirmed_late"]+counted["no_start_or_terminal_within_2s"],
            L2_right_censored_before_2s=counted["censored_before_2s"],archive_sha256=result["archive_sha256"]))
    for p,r in [(out/"per_window.csv",rows),(out/"failure_branches.csv",[
        dict(tag=k[0],result=k[1],gate=k[2],failure_kind=k[3],recovery=k[4],measured_outcome=k[5],count=v)
        for k,v in sorted(branches.items())])]:
        if not r:continue
        with p.open("w") as stream:
            wr=csv.DictWriter(stream,fieldnames=list(r[0]));wr.writeheader();wr.writerows(r)
    save(out/"silent_intervals_and_releases.json",intervals)
    save(out/"all_unmet_or_censored_final_receipts.json",bad)
    grouped=defaultdict(list)
    for row in rows:
        match=re.fullmatch(r"c616(b|f1|f2|f3)r?(clutter|empty)[1-3]",row["tag"])
        if match:
            grouped[match.groups()].append(row)
    summary=[]
    for (phase,scene),group in sorted(grouped.items()):
        spans=[r["L1_wall_s"] for r in group]
        numer=sum(r["L2_pass"] for r in group);denom=sum(r["L2_total"] for r in group)
        censored=sum(r["L2_right_censored_before_2s"] for r in group)
        summary.append(dict(stage=phase,scene=scene,tags=[r["tag"] for r in group],
             l1_s_median=median(spans),l1_s_range=[min(spans),max(spans)],l1_zero_windows=spans.count(0),
             l2_timely=numer,l2_all=denom,l2_censored_before_two_seconds=censored,
             l2_confirmed_missed=denom-numer-censored,
             l2_fraction_bounds=[numer/denom,(numer+censored)/denom] if denom else None))
    save(out/"stage_comparison.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True);p.add_argument("--round",type=Path,required=True)
    args=p.parse_args();analyze(args.workspace,args.round,args.round/"f1")
