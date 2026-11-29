"""Measure H6 start liveness, changed-input recovery, decision evidence and calibrated-speed exposure."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from calibrate_tracking_envelope import MODEL
from compute_fixed_mount_mask import RobotGeometry
from historical_liveness import Clock, goals, intersection, recorded_state_runs, subtract, union
from run_round8_regression import STUDY, load, save
from slow_motion_attribution import messages, rows
from slow_motion_solves import trajectories


def command_ready(r):
    return bool(int(r["field.mode"])==1 and not int(r["field.clock_fault"]) and int(r["field.command_sequence"]))


def live_tracker(f):
    return bool(int(f.get("execution_stamp_ns") or 0) and f.get("execution_state") in ("EXECUTING","STOPPING")
                and f.get("complete")!="1")


def closure_spans(rows,clock):
    """A genuine post-grant stage has a published name until cancellation or a signed successor."""
    active=None;intervals=[]
    for wall,state in sorted(rows,key=lambda x:x[0]):
        if active is not None:
            intervals.append((active,wall));active=None
        if state:active=wall
    if active is not None:intervals.append((active,clock.duration))
    return union(intervals)


def speed_evidence(physical,tracker,table):
    # Same material-point Cartesian upper speed model as native UnifiedMargin::speed().
    links=sorted(table["links"])
    caps=np.array([table["links"][link]["max_calibrated_speed_mps"] for link in links])
    levers=np.array([table["links"][link]["lever_m"] for link in links])
    t=physical["t_ns"];dq=physical["dq"];speed=np.abs(dq)@levers.T
    ts=np.asarray([tick for tick,f in tracker],dtype=np.int64)
    owner=np.asarray([int(f.get("execution_stamp_ns") or 0) if live_tracker(f) else 0 for tick,f in tracker])
    idx=np.searchsorted(ts,t,side="right")-1
    valid=idx>=0
    idx=np.maximum(idx,0)
    valid &= t-ts[idx]<=150000000
    running=valid & (owner[idx]>0)
    ratio=np.divide(speed,caps,out=np.where(speed>0,np.inf,0.),where=caps>0)
    peak_index=np.unravel_index(np.argmax(np.where(running[:,None],ratio,-1.)),ratio.shape) if running.any() else None
    vv=ratio.max(axis=1)
    rounds=lambda flag: int(np.count_nonzero(running & flag))
    detail=[]
    for j,link in enumerate(links):
        active=ratio[running,j]
        detail.append(dict(link=link,coverage_mps=float(caps[j]),max_actual_mps=float(speed[running,j].max()) if len(active) else None,
                           gt_cap=int(np.count_nonzero(active>1.)),gt_105=int(np.count_nonzero(active>1.05))))
    maximum=None
    if peak_index:
        i,j=peak_index
        maximum=dict(t_ns=int(t[i]),execution_stamp_ns=int(owner[idx[i]]),link=links[j],
            dq=dq[i].tolist(),speed_mps=float(speed[i,j]),cap_mps=float(caps[j]),ratio=float(ratio[i,j]))
    return dict(executing_samples=int(running.sum()),all_measured_samples=len(t),unmatched_tracker_samples=int((~valid).sum()),
        over_coverage=rounds(vv>1.),over_coverage_through_105=rounds((vv>1.) & (vv<=1.05)),
        above_105=rounds(vv>1.05),max_ratio=float(vv[running].max()) if running.any() else None,
        maximum=maximum,per_link=detail,all_status_over_cap=int(np.count_nonzero(vv>1.)),
        verdict=("fail" if rounds(vv>1.) else "pass" if running.any() and valid.all() else "no_opportunity" if valid.all() else "unresolved"))


GENERIC={"","none","unknown","unknown_failure","state_evidence","unified_state_evidence_unavailable",
         "joint_state_age_unavailable","wrist_snapshot_age_unavailable","unified_audit_not_reached"}


def concrete_decision(f,execution=False):
    sub=f.get("native_state_subcondition" if execution else "failure_subcondition","")
    gate=f.get("unified_check" if execution else "safety_gate","")
    if gate in ("state_evidence","state_evidence_retry"):
        if sub and sub not in GENERIC:return sub
        try:wrist=json.loads(f.get("wrist_evidence","null")) or {}
        except ValueError:wrist={}
        what=wrist.get("reason")
        if what in ("snapshot_stale","measured_state_stale"):
            prefix,field=("wrist_snapshot","snapshot_age_s") if what=="snapshot_stale" else ("joint_state","measured_age_s")
            age=wrist.get(field)
            if isinstance(age,(int,float)) and np.isfinite(age):return prefix+("_future" if age<0 else "_too_old")
        if what in ("snapshot_service_error","snapshot_invalid","measured_state_missing_joint"):
            return what
        return None
    if sub and sub not in GENERIC and sub!=gate:return sub
    if gate in ("monitor_infeasible","tracking_clearance","vbc") and f.get("blocker") not in (None,"","none"):
        return str(f.get("unified_check") or gate)+":"+f["blocker"]+":"+str(f.get("blocker_cell"))
    kind=f.get("failure_kind","")
    if kind and kind not in GENERIC and kind!=gate:return kind
    if execution and f.get("has_violation")=="1" and f.get("reason") not in (None,"","none"):
        return f["reason"]
    return None


def coverage(rows):
    n=len(rows);known=sum(bool(x["condition"]) for x in rows)
    return dict(known=known,total=n,fraction=known/n if n else None,
        verdict="no_opportunity" if not n else "pass" if known==n else "fail",
        reasons=dict(Counter(q["condition"] or "unknown" for q in rows)),rows=rows)


def _owner(r,keys):
    return next((int(r[k]) for k in keys if r.get(k,"").isdigit() and int(r[k])>0),0)


def raw_plan_witnesses(events):
    """Read actual publication or solver receipts, retaining disagreements on an identity."""
    witnesses=defaultdict(lambda: defaultdict(set))
    for name,raw_key,plan_key in (("F1_FINAL_FAILURE","raw","owner_plan"),
            ("REPLAN_OUTPUT","raw_ns","plan"),("REPLACEMENT_DIRECTION_RAW","raw_candidate_stamp_ns","plan_seq"),
            ("SLOW_MOTION_RAW","raw_candidate_stamp_ns","plan_seq"),("OBSERVATION_WAIT_TASK","raw_candidate_stamp_ns","plan")):
        for row in events.get(name,[]):
            if name=="OBSERVATION_WAIT_TASK" and row.get("action")!="raw_published":continue
            raw,plan=_owner(row,(raw_key,)),_owner(row,(plan_key,))
            if raw and plan:witnesses[raw][plan].add(name)
    return {raw:{plan:sorted(names) for plan,names in plans.items()} for raw,plans in witnesses.items()}


def scored(root,folder,phase,tag,collection,phys,table):
    trial=root/".runtime_tmp"/tag;runtime=trial/"baseline/fixed/runtime"
    archive,=runtime.glob("*live_"+tag+".zip");metadata=load(trial/"baseline/runs"/(tag+".json"))
    w=metadata["result"]["benchmark_window"];lo,hi=w["start_ros_ns"],w["end_ros_ns"]
    sys.path.insert(0,str(root/"experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"))
    trace=runtime/"outputs/cdf_model_ab"/(tag+"_observation.jsonl")
    ev=collection["events"]
    with ZipFile(archive) as z:
        c=Clock(z,map(json.loads,trace.read_text().splitlines()),w,[])
        def bracket(ns):
            return tuple(map(float,c.bracket(int(ns)*1e-9)))
        def wall_event(f):
            if str(f.get("wall_ns","")).isdigit():
                value=(int(f["wall_ns"])*1e-9-c.unix)*c.scale
                return (value,value)
            return bracket(f["log_ros_ns"])
        tracker=sorted(((int(f["sample_ros_ns"]),f) for t,f in messages(z,"tracker_summary")),key=lambda row:row[0])
        actuator=[(int(r["field.header.stamp"])*1e-9,command_ready(r)) for r in rows(z,"actuator_watchdog_state")]
        yes_hw,maybe_hw=recorded_state_runs(c,*zip(*actuator),.15,ros_freshness=True)
        tracker_holds=[(tick*1e-9,not live_tracker(f)) for tick,f in tracker]
        held,maybe_held=recorded_state_runs(c,*zip(*tracker_holds),.5)
        out_goal,maybe_goal,_=goals(z,RobotGeometry(runtime/MODEL),w,c)
        final=[(t,f) for t,f in messages(z,"verification_outcome") if lo<=t<=hi]
        admitted=[(t,f) for t,f in messages(z,"candidate_admission_status") if lo<=t<=hi]
        exec_records=[(t,f) for t,f in messages(z,"execution_vbc_summary") if lo<=t<=hi]
        starts=ev.get("F1_PLAN_STARTED",[])
        seeds={stamp:hashlib.sha256(np.asarray(q,dtype="<f8").tobytes()).hexdigest() for stamp,q in trajectories(z,"local_gcdf_query").items()}
    current_issued=[(bracket(t),False) for t,f in final if f.get("committed")=="1"]
    # Only explicit task states are named. The initial watchdog name is reversible,
    # so the next certified arrival clears it. Every new task owns a separate name.
    named=[(wall_event(r),True) for r in ev.get("REPLAN_LADDER",[]) if r.get("state") not in ("","task_planning")]
    named.extend((wall_event(r),r.get("state") in ("task_continue_known_space","task_terminal_blocked_unobservable","task_terminal_software_fault")
                  or r.get("state","").startswith("task_terminal_")) for r in ev.get("TASK_DISPOSITION",[]) if r.get("stage")=="intent")
    named.extend((wall_event(r),True) for r in ev.get("MONITOR_REFUSAL",[]) if r.get("action")=="start_refused_hold")
    dispositions=named+current_issued
    low_named=closure_spans([(b if flag else a,flag) for (a,b),flag in dispositions],c)
    high_named=closure_spans([(a if flag else b,flag) for (a,b),flag in dispositions],c)
    only_task=[(0.,c.duration)]
    confirmed=subtract(intersection(intersection(yes_hw,held),intersection(out_goal,only_task)),high_named)
    possible=subtract(intersection(intersection(maybe_hw,maybe_held),intersection(maybe_goal,only_task)),low_named)
    lower=[p for p in confirmed if p[1]-p[0]>=1.]
    upper=[p for p in possible if p[1]-p[0]>=1.]
    z3=dict(confirmed_episodes=len(lower),possible_intervals=len(upper),confirmed=lower,possible=upper,
        verdict="fail" if lower else "unresolved" if upper else "pass",
        scope="Physically TRACKING with a nonzero receiver ACK, goal outside tolerance and no executing or stopping signed owner. Names are cleared by the next actual signature. Bounds use neighboring recorder clocks.")
    source_plans=raw_plan_witnesses(ev)
    input_sha={int(r["plan"]):r["strategy_input_sha256"] for r in ev.get("REPLAN_INPUT",[])}
    start_by_plan={int(r["plan"]):r for r in starts}
    final_s7=[];exec_s7=[];blocked={}
    def block(kind,raw,audit,witness,f,owner=None):
        key=(kind,raw,audit)
        if key not in blocked:
            identities=source_plans.get(raw,{})
            observed=owner or (next(iter(identities)) if len(identities)==1 else None)
            blocked[key]=dict(scope=kind,raw=raw,audit=audit,at=witness,plan=observed,source=f,
                              raw_plan_receipts=identities)
    for t,f in final:
        if f.get("result") not in ("unsafe","timeout","protocol_invalid","reject","rejected"):continue
        raw,audit=_owner(f,("raw_candidate_stamp_ns",)),_owner(f,("audited_trajectory_stamp_ns",))
        final_s7.append(dict(ros_ns=t,raw=raw,audit=audit,gate=f.get("safety_gate"),condition=concrete_decision(f)))
        # A native queue receipt uses the planner's actual callback wall time.
        native=next((r for r in ev.get("F1_FINAL_FAILURE",[]) if r.get("raw")==str(raw) and r.get("audit")==str(audit)),None)
        start=wall_event(native) if native else bracket(t)
        block("final_verification",raw,audit,start,f.get("safety_gate"))
    for t,f in exec_records:
        check=f.get("unified_check","none")
        if f.get("has_violation")=="1" or check not in ("pass","none",""):
            exec_s7.append(dict(ros_ns=t,audit=f.get("trajectory_stamp_ns"),gate=check,condition=concrete_decision(f,True)))
    for t,f in admitted:
        if f.get("admission_stage") not in ("rejected","expired"):continue
        raw=_owner(f,("raw_candidate_stamp_ns",));audit=_owner(f,("audited_trajectory_stamp_ns",))
        if any(raw==r["raw"] for r in final_s7):continue
        block("admission",raw,audit,bracket(t),f.get("reason") or f["admission_stage"])
    for name,events in (("native_shape",ev.get("MONITOR_REFUSAL",[])),("solver_speed_cap",ev.get("SPEED_CAP_PLAN",[])),
                        ("execution_start",ev.get("SPEED_CAP_TRACKER",[]))):
        for r in events:
            if name=="native_shape" and r.get("action") not in ("raw_not_resubmitted","execution_start_refused","start_refused","start_refused_hold"):continue
            typ="execution_start" if name=="native_shape" and r.get("action")!="raw_not_resubmitted" else name
            raw=_owner(r,("raw_candidate_stamp_ns","raw_ns","execution_stamp_ns"))
            audit=_owner(r,("audited_trajectory_stamp_ns",))
            block(typ,raw,audit,wall_event(r),r.get("reason") or r.get("action"),_owner(r,("plan_seq","plan")))
    waits=[]
    for r in ev.get("REPLAN_LADDER",[]):
        label=r.get("state")
        if label in ("replan_exhausted","waiting_for_signed_trajectory"):
            waits.append((wall_event(r),label,int(r.get("raw_candidate_stamp_ns",0))))
    for r in ev.get("TASK_DISPOSITION",[]):
        if r.get("stage")=="intent" and r.get("state","").startswith("task_terminal_"):
            waits.append((wall_event(r),r["state"],0))
    for r in ev.get("MONITOR_REFUSAL",[]):
        if r.get("action")=="start_refused_hold":waits.append((wall_event(r),r["action"],_owner(r,("raw_candidate_stamp_ns",))))
    z4rows=[]
    for reason in sorted(blocked.values(),key=lambda x:x["at"]):
        a,b=reason["at"];raw=reason["raw"];owner=reason["plan"];original=start_by_plan.get(owner,{})
        seed=seeds.get(int(original.get("query",0)));objective=input_sha.get(owner)
        changes=[(at,why) for at,why,r in waits if at[1]>=a and (not r or r==raw)]
        for r in starts:
            at=wall_event(r)
            if at[1]<a:continue
            plan=int(r["plan"]);next_obj=input_sha.get(plan);next_seed=seeds.get(int(r.get("query",0)))
            source="changed_numeric_strategy_and_actual_CDF" if objective and next_obj and next_obj!=objective else (
                "changed_first_CDF_seed" if seed and next_seed and seed!=next_seed else None)
            if source:changes.append((at,source))
        choice=next(iter(sorted((v for v in changes if v[0][0]>=a-1e-7),key=lambda item:item[0])),None)
        left=right=None
        if choice:
            (u,v),label=choice;left=max(0.,u-b);right=max(0.,v-a)
        else:label=None
        if not choice and not objective and not seed and any(wall_event(r)[0]>=a for r in starts):
            outcome="unresolved_original_solver_input"
        else:
            outcome=("pass" if right is not None and right<=1. else "late" if left is not None and left>1. else
                     "uncertain_clock" if choice else "no_verified_change" if c.duration-b>=1. else "right_censored")
        z4rows.append(dict(**reason,response=label,delay_lower_s=left,delay_upper_s=right,outcome=outcome))
    n=len(z4rows);ok=sum(r["outcome"]=="pass" for r in z4rows)
    z4=dict(verified=ok,denominator=n,fraction=ok/n if n else None,
        verdict="no_opportunity" if not n else "pass" if ok==n else "fail" if any(r["outcome"] in ("late","no_verified_change") for r in z4rows) else "unresolved",
        evidence_by_response=dict(Counter(r["outcome"] for r in z4rows)),rows=z4rows)
    with np.load(phys) as physical:k1=speed_evidence(physical,tracker,load(table))
    both=coverage(final_s7+exec_s7)
    result=dict(tag=tag,archive_sha256=metadata["result"]["archive_sha256"],Z3=z3,Z4=z4,K1_online=k1,
        S7=dict(global_coverage={k:v for k,v in both.items() if k!="rows"},candidate=coverage(final_s7),execution=coverage(exec_s7)))
    save(folder/"gates"/(tag+".json"),result)
    return result
