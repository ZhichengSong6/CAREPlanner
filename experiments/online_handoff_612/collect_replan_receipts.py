"""Retain numerical QP identities, named dispositions and exact final-rejection predicates."""

from collections import Counter, defaultdict
import re
from zipfile import ZipFile

from run_round8_regression import digest, load, save
from slow_motion_attribution import messages


MARK=re.compile(r"\] \[(REPLAN_INPUT|REPLAN_QP_INPUT|REPLAN_OUTPUT|REPLAN_LADDER|REPLAN_REJECTION|REPLAN_SUPERSEDED|F1_PLAN_STARTED|F1_FINAL_FAILURE|F1_FINAL_RESOLVED|F1_FINAL_IGNORED|REPLACEMENT_DIRECTION_RAW|SLOW_MOTION_RAW|OBSERVATION_WAIT_TASK|MONITOR_REFUSAL|MONITOR_ALTERNATE|SPEED_CAP_PLAN|SPEED_CAP_TRACKER|SPEED_CAP_EXCEEDED|SPEED_CAP_FAULT|TASK_DISPOSITION)\] (.*)")
KV=re.compile(r"(\w+)=([^\s]+)")


def collect(trial,tag,dest):
    receipt=load(trial/"baseline/runs"/(tag+".json"))
    w=receipt["result"]["benchmark_window"]
    lo,hi=w["start_ros_ns"],w["end_ros_ns"]
    rt=trial/"baseline/fixed/runtime"
    roots=rt/"outputs/cdf_model_ab"/(tag+"_ros_logs")/"latest"
    files=sorted(roots.glob("rosout.log*"),key=lambda p:-int(p.suffix.lstrip(".") or 0) if p.suffix.lstrip(".").isdigit() else 0)
    logs=[];events=defaultdict(list)
    for file in files:
        kept=0
        with file.open(errors="replace") as source:
            for n,line in enumerate(source,1):
                hit=MARK.search(line)
                if not hit:continue
                kind=hit.group(1);fields=dict(KV.findall(hit.group(2)))
                clock=line.split(" ",1)[0].split(".")
                if len(clock)!=2 or not all(part.isdigit() for part in clock):raise ValueError("unidentified ROS log clock")
                stamp=int(clock[0])*10**9+int(clock[1].ljust(9,"0")[:9])
                if not lo<=stamp<=hi:continue
                events[kind].append(dict(log=file.name,line=n,log_ros_ns=stamp,**fields))
                kept+=1
        logs.append(dict(file=file.name,sha256=digest(file),matching_rows=kept))
    archive,=rt.glob("*live_"+tag+".zip")
    decisions=[]
    with ZipFile(archive) as z:
        for stamp,record in messages(z,"verification_outcome"):
            if not lo<=stamp<=hi or record.get("result") not in ("unsafe","timeout","protocol_invalid","reject","rejected"):continue
            fields=("seq","raw_candidate_stamp_ns","audited_trajectory_stamp_ns","execution_stamp_ns","result","safety_gate",
                    "failure_kind","failure_subcondition","native_state_check_ns","native_joint_stamp_ns","native_grid_stamp_ns",
                    "unified_check","blocker","blocker_cell","map_stamp_ns","path_signature")
            decisions.append(dict(stamp_ns=stamp,**{k:record.get(k) for k in fields}))
    qp_by_query=defaultdict(list)
    for row in events["REPLAN_QP_INPUT"]:
        qp_by_query[row["query_ns"]].append(row["input_sha256"])
    joins=[]
    for row in events["REPLAN_OUTPUT"]:
        matrices=qp_by_query.get(row["query_ns"],[])
        joins.append(dict(plan=row["plan"],query_ns=row["query_ns"],raw=row["raw_ns"],output_sha256=row["trajectory_sha256"],
                          numeric_solve_input_sequence=matrices,ambiguous_single_solve=len(matrices)!=1))
    record=dict(tag=tag,archive_sha256=receipt["result"]["archive_sha256"],logs=logs,ros_window=[lo,hi],
        events=events,negative_verification_reports=decisions,joined_outputs=joins,
        stages=dict(Counter(r["state"] for r in events["REPLAN_LADDER"])),
        rejection_subconditions=dict(Counter(r["failure_subcondition"] or "unavailable" for r in decisions)),
        processing_scope="The original rosout publication clock and verification-receipt clock are filtered to the official interval. A multi-QP query does not identify which sole matrix produced the final published trajectory.")
    save(dest/(tag+".json"),record)
    return record
