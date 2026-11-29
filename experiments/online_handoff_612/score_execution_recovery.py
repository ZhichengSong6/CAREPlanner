"""Z5 uses an actual successor's applied speed or an explicitly owned disposition after refusal."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from attribute_paired_hold import original_paths
from collect_replan_receipts import collect
from historical_liveness import Clock
from report_round7_online import table
from run_round8_regression import STUDY,digest,load,save
from score_round8_gates import raw_plan_witnesses
from score_start_motion import COMMAND_EPS
from slow_motion_attribution import messages,rows


def numeric(row,key):
    v=row.get(key,"0")
    return int(v) if str(v).isdigit() else 0


def max_abs(row,prefix):
    return max(abs(float(row[prefix+str(j)])) for j in range(7))


def physical_nonzero(z,owners):
    stamped={(int(s["field.header.stamp"]),int(s["field.header.seq"])):max_abs(s,"field.velocity")
        for s in rows(z,"actuator_stamped_request")}
    tracking=sorted(((int(s["sample_ros_ns"]),numeric(s,"execution_stamp_ns"),s.get("execution_state"),s.get("source"))
        for _,s in messages(z,"tracker_summary")),key=lambda r:r[0])
    tt=[x[0] for x in tracking]
    accepted=sorted(owners,key=lambda r:r["observed_begin_ns"]);starts=[r["observed_begin_ns"] for r in accepted]
    result={}
    for s in rows(z,"actuator_watchdog_state"):
        ros=int(s["field.header.stamp"]);stamp=int(s["field.command_stamp"]);seq=int(s["field.command_sequence"])
        if s["field.mode"]!="1" or s["field.clock_fault"]!="0" or not 0<=ros-stamp<=100000000:continue
        i=bisect_right(starts,stamp)-1;j=bisect_right(tt,stamp)-1
        if i<0 or j<0:continue
        owner=accepted[i];exe=owner["execution_stamp_ns"];t,idn,state,source=tracking[j]
        if (not owner["motion_reference"] or ros>=owner["observed_end_ns"] or exe in result or idn!=exe or
                state!="EXECUTING" or source!="active_trajectory" or stamp-t>50000000):continue
        applied=max_abs(s,"field.applied_velocity");request=stamped.get((stamp,seq))
        if applied>COMMAND_EPS and request is not None and request>COMMAND_EPS:
            result[exe]=dict(t_ns=ros,command_stamp_ns=stamp,command_sequence=seq,applied_rad_s=applied,
                requested_rad_s=request,tracking_sample_ns=t,execution_stamp_ns=exe)
    return result


def context_at(clock,times,speeds,brackets,start):
    """Diagnostic only. An unrelated actuator application cannot satisfy Z5."""
    left,right=brackets
    a,b=start
    # Include every frame that could fall between a refusal and its deadline.
    maybe=(right>=a) & (left<=b+1.)
    sure=(left>=b) & (right<=a+1.)
    observed=times[maybe]
    fresh=(len(observed)>1 and np.diff(observed).max()<=50000000
           and left[0]<=a and right[-1]>=b+1. and b+1.<=clock.duration)
    nonzero=(speeds>COMMAND_EPS)
    first_inside=np.flatnonzero(sure & nonzero)
    return dict(frames=int(np.sum(maybe)),full_bracketed_1s=bool(fresh),
        all_observed_physically_zero=bool(fresh and not np.any(maybe & nonzero)),
        native_nonzero_in_inner_interval=bool(len(first_inside)),
        first_nonzero_any_owner_ns=int(times[first_inside[0]]) if len(first_inside) else None)


def descendants(initial,edges):
    """Only producer-reported ownership edges lead to successor plans and raws."""
    found=set(initial);stack=list(initial)
    while stack:
        node=stack.pop()
        for other in edges.get(node,()):
            if other not in found:
                found.add(other);stack.append(other)
    return found


def native_order(event):
    name=event["log"]
    part=int(name.rsplit(".",1)[1]) if name.rsplit(".",1)[-1].isdigit() else 0
    return (-part,int(event["line"]))


def score(root,stage,tag,dest,gates_path=None):
    runtime,archive,bounds=original_paths(root,stage,tag);trace=runtime/"outputs/cdf_model_ab"/(tag+"_observation.jsonl")
    collection=collect(runtime.parents[2],tag,dest/"receipts")
    ev=collection["events"]
    with ZipFile(archive) as z:
        clk=Clock(z,map(json.loads,trace.open()),bounds,[])
        physical=physical_nonzero(z,load(stage/(tag+"_start_motion.json"))["owners"])
        status=sorted({int(r["field.header.stamp"]):max_abs(r,"field.applied_velocity")
                       for r in rows(z,"actuator_watchdog_state")}.items())
        phys_times=np.asarray([r[0] for r in status],dtype=np.int64)
        speeds=np.asarray([r[1] for r in status])
        if not len(phys_times):raise ValueError("Missing native actuator feedback")
        phys_brackets=clk.bracket(phys_times*1e-9)
        safe={numeric(r,"raw_candidate_stamp_ns"):numeric(r,"execution_stamp_ns") for _,r in messages(z,"verification_outcome")
              if r.get("result")=="safe" and r.get("committed")=="1"}
        denials={(numeric(r,"raw_candidate_stamp_ns"),numeric(r,"audited_trajectory_stamp_ns")):(at,r)
              for at,r in messages(z,"verification_outcome") if r.get("result") in ("unsafe","timeout","protocol_invalid","rejected","reject")}
    explicit_raw=raw_plan_witnesses(ev);edges=defaultdict(set);names=defaultdict(list)
    for raw,plans in explicit_raw.items():
        if len(plans)==1:edges[("plan",next(iter(plans)))].add(("raw",raw))
    actual={numeric(r,"plan"):r for r in ev.get("F1_PLAN_STARTED",[])}
    def instant(ns):return tuple(float(s) for s in clk.bracket(ns*1e-9))
    def clock(r):
        t=numeric(r,"wall_ns")
        if t:
            wall=(t*1e-9-clk.unix)*clk.scale;return (wall,wall)
        return instant(int(r["log_ros_ns"]))
    for r in ev.get("F1_FINAL_RESOLVED",[]):
        raw,audit,plan=(numeric(r,k) for k in ("raw","audit","next_plan"))
        if not raw or not audit or not numeric(r,"owner_goal") or r.get("goal")!=r.get("owner_goal"):continue
        node=("denial",(raw,audit));edges[("raw",raw)].add(node)
        if r.get("outcome")=="actual_plan" and plan in actual:edges[node].add(("plan",plan))
        if r.get("outcome")=="named_terminal" and r.get("terminal_reason") not in ("","none",None):
            names[node].append((clock(r),r["terminal_reason"],"F1_FINAL_RESOLVED"))
    # Link the named disposition to its exact refusal or solver revision. A
    # callback's own final log is emitted just after its nested ladder transition.
    # Require the opening/closing raw+audit+sequence in the same native critical section.
    all_rows=sorted([(native_order(r),k,r) for k,group in ev.items() for r in group if k in
      ("REPLAN_REJECTION","F1_FINAL_FAILURE","REPLAN_LADDER","REPLAN_OUTPUT","MONITOR_REFUSAL","SPEED_CAP_PLAN")],
      key=lambda x:x[0])
    active_final=None;inside=[];shape_raw=None;shape_names=[]
    for _,k,r in all_rows:
        if k=="REPLAN_REJECTION":
            active_final=tuple(numeric(r,key) for key in ("raw","audit","seq"));inside=[]
        elif k=="REPLAN_OUTPUT":shape_raw=numeric(r,"raw_ns");shape_names=[]
        elif k=="REPLAN_LADDER":
            if active_final:inside.append(r)
            if shape_raw and r.get("reason")=="raw_rejected_candidate_duplicate":shape_names.append(r)
            raw=numeric(r,"raw_candidate_stamp_ns");rev=numeric(r,"revision")
            if rev and raw:
                edges[("raw",raw)].add(("revision",rev))
                names[("raw",raw)].append((clock(r),r.get("state"),"REPLAN_LADDER_origin"))
            if r.get("reason")=="speed_envelope_rejected" and shape_raw:
                edges[("raw",shape_raw)].add(("revision",rev))
                names[("raw",shape_raw)].append((clock(r),r.get("state"),"SPEED_CAP_PLAN_source"))
        elif k=="F1_FINAL_FAILURE":
            identity=tuple(numeric(r,key) for key in ("raw","audit","seq"))
            if active_final==identity:
                node=("denial",identity[:2]);edges[("raw",identity[0])].add(node)
                for s in inside:
                    if not s.get("reason","").startswith("final_failure_"):continue
                    edges[node].add(("revision",numeric(s,"revision")))
                    names[node].append((clock(s),s.get("state"),"same_verified_failure_callback"))
            active_final=None;inside=[]
        elif k=="MONITOR_REFUSAL":
            raw=numeric(r,"raw_candidate_stamp_ns")
            if r.get("action")=="raw_not_resubmitted" and raw and shape_raw==raw:
                for s in shape_names:
                    edges[("raw",raw)].add(("revision",numeric(s,"revision")))
                    names[("raw",raw)].append((clock(s),s.get("state"),"same_solver_output_callback"))
                shape_raw=None;shape_names=[]
            if r.get("action")=="start_refused_hold" and raw:
                names[("raw",raw)].append((clock(r),"start_refused_hold","MONITOR_REFUSAL"))
    for x in ev.get("TASK_DISPOSITION",[]):
        state=x.get("state","");raw=numeric(x,"proof_raw_candidate_stamp_ns")
        audit=numeric(x,"proof_audited_trajectory_stamp_ns")
        if (x.get("stage")=="intent" and raw and
                (state=="task_continue_known_space" or state.startswith("task_terminal_"))):
            target=("denial",(raw,audit)) if audit else ("raw",raw)
            if audit:edges[("raw",raw)].add(target)
            names[target].append((clock(x),state,"TASK_DISPOSITION_scoped_proof"))
    for x in ev.get("REPLAN_INPUT",[]):
        plan=numeric(x,"plan");rev=numeric(x,"revision")
        if rev and plan in actual and numeric(x,"step"):
            edges[("revision",rev)].add(("plan",plan))
    # A nonzero associated only with an already executing segment cannot deliver a
    # new solution. The physical command's sequence/stamp must have been accepted
    # after its own tracker reception, from an exclusively associated later plan.
    accepted_final={(numeric(r,"raw"),numeric(r,"audit"),numeric(r,"seq")) for r in ev.get("F1_FINAL_FAILURE",[])}
    ignored_final={(numeric(r,"raw"),numeric(r,"audit"),numeric(r,"seq")):r.get("identity")
                   for r in ev.get("F1_FINAL_IGNORED",[])}
    result=[];retired=[];gates=load(gates_path or dest.parent/"gates"/(tag+".json"))
    for reason in gates["Z4"]["rows"]:
        raw=reason["raw"];audit=reason["audit"];a,b=map(float,reason["at"])
        if reason["scope"]=="final_verification" and (raw,audit) in denials:
            _,f=denials[raw,audit]
            identity=(raw,audit,numeric(f,"seq"))
            exclusion=ignored_final.get(identity)
            if identity not in accepted_final and (exclusion in ("retired_committed_raw","retired_goal","not_final_failure","unowned_raw") or numeric(f,"execution_stamp_ns")):
                retired.append(dict(raw=raw,audit=audit,seq=identity[2],reason=exclusion or "existing_execution"))
                continue
        initial=[("raw",raw)] if raw else []
        denial=("denial",(raw,audit))
        if reason["scope"]=="final_verification" and (raw,audit) in denials:
            initial.append(denial)
            # The receiver may log its failure after the actual transition within
            # the same callback. Its wire event and the registered blocking raw both exist.
        linked=descendants(initial,edges);executable=[]
        for node,identity in linked:
            if node!="raw" or identity==raw:continue
            exe=safe.get(identity)
            if not exe or exe not in physical:continue
            evidence=physical[exe];ns=evidence["t_ns"];lo,hi=instant(ns)
            if hi<a or instant(exe)[1]<a:continue
            executable.append(((lo,hi),dict(successor_raw=identity,**evidence)))
        named=[]
        for node in linked:
            for bounds2,state,source in names.get(node,[]):
                if state in (None,"","task_planning"):continue
                lo,hi=bounds2
                same_callback=(source in ("same_verified_failure_callback","same_solver_output_callback") and node in initial)
                if hi<a and not (same_callback and a-hi<=.050):continue
                if same_callback and hi<a:lo,hi=a,a
                named.append(((lo,hi),dict(state=state,source=source)))
        def first(entries):
            if not entries:return None
            (lo,hi),data=min(entries,key=lambda item:(item[0][1],item[0][0]))
            return dict(delay_lower_s=max(0.,lo-b),delay_upper_s=max(0.,hi-a),**data)
        motion,name=first(executable),first(named)
        m=motion is not None and motion["delay_upper_s"]<=1.
        n=name is not None and name["delay_upper_s"]<=1.
        status=("owned_nonzero_and_name" if m and n else "owned_nonzero" if m else "name_only_within_1s" if n else
                "right_censored" if clk.duration-b<1. else "clock_boundary" if any(p and p["delay_lower_s"]<=1<p["delay_upper_s"] for p in (motion,name))
                else "late" if motion or name else "no_owned_response")
        successor_plans=sorted(v for kind,v in linked if kind=="plan")
        signed_successors=sorted({safe[k] for kind,k in linked if kind=="raw" and k!=raw and safe.get(k)})
        if status=="no_owned_response":
            status=("no_traceable_successor" if not successor_plans else "no_committed_successor"
                    if not signed_successors else "signed_without_owned_nonzero")
        context=context_at(clk,phys_times,speeds,phys_brackets,(a,b))
        result.append(dict(physical_context_only=context,scope=reason["scope"],block=reason["source"],raw=raw,audit=audit,source_plan=reason.get("plan"),at_wall_s=[a,b],
                           held_name=name,applied=motion,status=status,qualified=m or n,
                           descendant_plans=successor_plans,signed_successor_stamps=signed_successors))
    slots=Counter(r["status"] for r in result);delays=[r["applied"] for r in result if r["applied"]]
    quantiles={q:{"lower_s":float(np.percentile([v["delay_lower_s"] for v in delays],n)),"upper_s":float(np.percentile([v["delay_upper_s"] for v in delays],n))}
               for q,n in (("p50",50),("p90",90),("maximum",100))} if delays else {}
    report=dict(tag=tag,archive_sha256=digest(archive),threshold_rad_s=COMMAND_EPS,within_one_s=sum(r["qualified"] for r in result),
        denominator=len(result),confirmed_all_observed_applications_zero_next_s=sum(r["physical_context_only"]["all_observed_physically_zero"] for r in result),
        other_motion_observed_but_unowned_within_s=sum(r["physical_context_only"]["native_nonzero_in_inner_interval"] and not (r["applied"] and r["applied"]["delay_upper_s"]<=1.) for r in result),
        actual_CDF_plan_receipts=len(actual),identity_bound_raws=len(explicit_raw),
        native_physically_nonzero_owners=len(physical),excluded_retired_or_unowned_final=retired,within_one_s_owned_nonzero=sum(slots[k] for k in ("owned_nonzero","owned_nonzero_and_name")),
        within_one_s_only_named=slots["name_only_within_1s"],ever_associated_nonzero=len(delays),
        latency_distributions=quantiles,counts=dict(slots),rows=result)
    save(dest/"windows"/(tag+".json"),report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True);p.add_argument("--historical",action="store_true")
    a=p.parse_args();root=a.workspace.resolve();sys.path.insert(0,str(root/"experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"))
    shared=root/STUDY;dest=shared/"612_round9/i3a"
    if a.historical:
        source=shared/"612_round7";base_gate=shared/"612_round8/h6/historical_round7/gates";dest=dest/"historical"
        selected=load(source/"online/clean_host/online_results.json")["windows"]
    else:
        from score_round8_regression import accepted
        source=dest;base_gate=dest/"gates";selected=[dict(r,stage=r["group"]) for r in accepted(dest)]
    collected=[]
    for rr in selected:
        tag=rr["tag"];src=source/rr["stage"]
        if not (base_gate/(tag+".json")).is_file():continue
        val=score(root,src,tag,dest/"z5",base_gate/(tag+".json"))
        collected.append(dict(stage=rr["stage"],scene=rr["scene"],repeat=rr["repeat"],**{k:v for k,v in val.items() if k not in ("rows","counts","excluded_retired_or_unowned_final")}))
    table(dest/"z5/by_window.csv",collected)
