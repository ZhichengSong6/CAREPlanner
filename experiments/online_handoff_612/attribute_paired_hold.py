"""Partition the already measured M2 hold time using independent scheduling and actuator receipts."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from audit_final_failure_recovery import markers, paths
from historical_liveness import Clock, recorded_state_runs
from report_round7_online import table
from run_round8_regression import STUDY, digest, load, save
from slow_motion_attribution import messages, rows


CATEGORIES=("actuator_braking_or_latched","duplicate_shape","state_evidence","replacement_observation",
            "safety_or_no_progress","min_replan_interval","other_native_block","gcdf_review","vbc_review","admission_before_review",
            "actual_local_solve","request_queued","ready_without_request","unresolved")


def block_reason(reason):
    if reason=="min_replan_interval":return "min_replan_interval"
    if reason=="running_plan":return "actual_local_solve"
    if "duplicate" in reason:return "duplicate_shape"
    if "state_evidence" in reason:return "state_evidence"
    if "replacement" in reason or "observation" in reason:return "replacement_observation"
    if any(x in reason for x in ("vbc","gcdf","no_progress","frontier","execution_response","monitor_infeasible")):
        return "safety_or_no_progress"
    return "other_native_block"


def native_state(row):
    raw=row.get("plan_block_reason","none")
    if raw not in ("","none"):return block_reason(raw),raw
    if row.get("state_evidence_retry_pending","none") not in ("none",""):return "state_evidence","retry_pending"
    for key in ("candidate_replacement_pending","replacement_trigger_pending"):
        if row.get(key)=="1":return "replacement_observation",key
    if row.get("plan_running")=="1":return "actual_local_solve","native_running_samples"
    if row.get("plan_requested")=="1":return "request_queued","native_requested_samples"
    if row.get("plan_running")==row.get("plan_requested")=="0":return "ready_without_request","native_idle_samples"
    return None


def add_span(spans,source,kind,left,right,receipt):
    if right>left:spans.append((source,kind,float(left),float(right),str(receipt)))


def cover(hold,observations):
    """Split at every evidence edge. Priority is declared; joint exposure stays visible."""
    sums=Counter();exposure=Counter();events=[]
    for a,b in hold:
        spans=[(i,k,max(a,u),min(b,v),s) for i,k,u,v,s in observations if v>a and u<b]
        edges=sorted({a,b}|{x for row in spans for x in row[2:4]})
        for u,v in zip(edges,edges[1:]):
            active=sorted([r for r in spans if r[2]<=u and r[3]>=v],key=lambda r:(r[0],CATEGORIES.index(r[1]),r[4]))
            label=active[0][1] if active else "unresolved";sums[label]+=v-u
            for k in {r[1] for r in active}:exposure[k]+=v-u
            signature=(label,tuple((r[1],r[4]) for r in active))
            if events and events[-1]["end"]==u and events[-1]["signature"]==signature:
                events[-1]["end"]=v
            else:events.append(dict(start=u,end=v,signature=signature))
    if abs(sum(sums.values())-sum(b-a for a,b in hold))>1e-6:raise ValueError("nonexclusive hold decomposition")
    return dict(sums),dict(exposure),events


def original_paths(root,stage,tag):
    retained,archive,bounds=paths(root,stage,tag)
    live=root/".runtime_tmp"/tag/"baseline/fixed/runtime"
    log=live/"outputs/cdf_model_ab"/(tag+"_ros_logs")/"latest"
    if list(log.glob("rosout.log*")):
        actual,=live.glob("*live_"+tag+".zip")
        if actual.resolve()!=archive.resolve() and digest(actual)!=digest(archive):
            raise ValueError("Retained and original archive differ for "+tag)
        return live,actual,bounds
    return retained,archive,bounds


def summarize_window(root,stage,tag,dest):
    runtime,archive,bounds=original_paths(root,stage,tag)
    trace=runtime/"outputs/cdf_model_ab"/(tag+"_observation.jsonl")
    origin=bounds["start_wall_unix_s"]
    timed=sorted((runtime/"outputs/cdf_model_ab"/(tag+"_ros_logs")/"latest").glob("rosout.log*"))
    spells=stage/(tag+"_near_static_intervals.csv")
    with spells.open() as fh:hold=[(float(r["start_wall_s"]),float(r["end_wall_s"])) for r in csv.DictReader(fh) if r["category"]=="hold"]
    obs=[]
    with ZipFile(archive) as z:
        clock=Clock(z,map(json.loads,trace.open()),bounds,[])
        native=markers(runtime,tag,z,bounds)
        physical=list(rows(z,"actuator_watchdog_state"))
        yes,_=recorded_state_runs(clock,[int(r["field.header.stamp"])*1.e-9 for r in physical],
            [r["field.mode"] in ("2","3") for r in physical],.15,ros_freshness=True)
        for a,b in yes:add_span(obs,0,CATEGORIES[0],a,b,"native_command_status")
        for file in timed:
            with file.open(errors="replace") as fh:
                for n,line in enumerate(fh,1):
                    if "] [PLAN_BLOCKED] " not in line:continue
                    f=dict(re.findall(r"(\w+)=([^\s]+)",line.rsplit("] [PLAN_BLOCKED] ",1)[1]))
                    if not all(k in f for k in ("reason","wall_s_start","wall_s_end")):continue
                    a,b=((float(f[k])-origin)*clock.scale for k in ("wall_s_start","wall_s_end"))
                    add_span(obs,1,block_reason(f["reason"]),a,b,file.name+":"+str(n)+":"+f["reason"])
        samples=sorted((r for r in native if r["event"] in ("LIVENESS_SAMPLE","LIVENESS_STALL")),key=lambda r:int(r["wall_ns"]))
        for e,n in zip(samples,samples[1:]):
            l,r=(int(q["wall_ns"])*1e-9-origin for q in (e,n));s=native_state(e)
            if r-l>.75 or s is None or s!=native_state(n) or e.get("mode_epoch")!=n.get("mode_epoch"):continue
            priority=2 if s[0] in CATEGORIES[1:7] else 7
            add_span(obs,priority,s[0],l*clock.scale,r*clock.scale,s[1]+":"+e["wall_ns"]+"-"+n["wall_ns"])
        def inner(a,b):return clock.inner(a*1e-9,b*1e-9)
        grants={(r.get("request_id"),r.get("mode_epoch"),r.get("query_stamp_ns")):t
            for t,r in messages(z,"candidate_replacement_grant") if r.get("granted")=="1"}
        for n,r in messages(z,"candidate_replacement_request"):
            key=tuple(r.get(k) for k in ("request_id","mode_epoch","query_stamp_ns"))
            if r.get("action")=="finish" and key in grants:
                add_span(obs,3,"replacement_observation",*inner(grants[key],n),"grant/finish:"+"/".join(key))
        active={};stage_names={"offered":"admission_before_review","received":"admission_before_review",
                              "gcdf":"gcdf_review","vbc":"vbc_review"}
        for n,r in messages(z,"candidate_admission_status"):
            stage_name=r.get("admission_stage")
            key=tuple(r.get(k) for k in ("session","sequence","raw_candidate_stamp_ns"))
            if not stage_name or not all(key):continue
            if key in active:
                a,previous=active.pop(key)
                add_span(obs,4,stage_names[previous],*inner(a,n),key[1]+"/"+key[2]+":"+previous)
            if stage_name in stage_names:active[key]=(n,stage_name)
        started={}
        for at,r in messages(z,"local_planner_summary"):
            pid=r.get("plan_seq");state=r.get("event","")
            if state=="plan_started":started[pid]=at
            elif pid in started and state.endswith("candidate_published"):
                add_span(obs,5,"actual_local_solve",*inner(started.pop(pid),at),"plan_to_publication:"+pid)
    summed,exposure,events=cover(hold,obs)
    result=dict(window=tag,archive_sha256=digest(archive),hold_file_sha256=digest(spells),
                hold_s=sum(b-a for a,b in hold),exclusive_s=summed,overlap_inclusive_s=exposure,
                segments=events)
    save(dest/(tag+".json"),result)
    return result


def cohort(root,source,selection,dest):
    sys.path.insert(0,str(root/"experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"))
    results=[]
    for row in selection:
        stage=row["stage"];tag=row["tag"]
        value=summarize_window(root,source/stage,tag,dest/"holds")
        results.append(dict(tag=tag,stage=stage,scene=row["scene"],repeat=int(row["repeat"]),archive_sha256=value["archive_sha256"],
            hold_s=value["hold_s"],**{k:value["exclusive_s"].get(k,0.) for k in CATEGORIES}))
    table(dest/"hold_by_window.csv",results)
    pairs=[]
    for sc in ("clutter","empty"):
        by_stage={(r["stage"],r["repeat"]):r for r in results if r["scene"]==sc};group=[]
        for ix in (1,2,3):
            if not all((phase,ix) in by_stage for phase in ("baseline","g2")):continue
            a,b=(by_stage[stage,ix] for stage in ("baseline","g2"))
            delta={k:b[k]-a[k] for k in ("hold_s",)+CATEGORIES}
            if abs(delta["hold_s"]-sum(delta[k] for k in CATEGORIES))>1.e-6:raise ValueError("sum of paired causes")
            entry=dict(scene=sc,repeat=ix,baseline=a["tag"],current=b["tag"],**delta)
            group.append(entry);pairs.append(entry)
        if len(group)==3:
            pairs.append(dict(scene=sc,repeat="paired_mean",baseline="",current="",
                **{k:sum(x[k] for x in group)/3. for k in ("hold_s",)+CATEGORIES}))
    table(dest/"paired_hold_delta_s.csv",pairs)
    return results,pairs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",required=True,type=Path)
    p.add_argument("--historical",action="store_true",help="Rescore the 12 load-matched seventh-round windows.")
    args=p.parse_args();root=args.workspace.resolve();study=root/STUDY;new=study/"612_round9/i3a"
    if args.historical:
        source=study/"612_round7"
        selection=load(source/"online/clean_host/online_results.json")["windows"]
        cohort(root,source,selection,new/"historical")
    else:
        from score_round8_regression import accepted
        cohort(root,new,[dict(r,stage=r["group"]) for r in accepted(new) if (new/r["group"]/(r["tag"]+"_near_static_intervals.csv")).exists()],new)
