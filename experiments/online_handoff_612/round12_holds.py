"""Recover Round 11 request, QP, and measured execution failure evidence."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
import json
from pathlib import Path
import re

from c_plan_funnel import RET
from round11_host import save
from run_round8_regression import STUDY


DIMENSION = re.compile(r"sparse QP dimensions n=(\d+).*?\beq=(\d+) ineq=(\d+)")
RECEIPT = re.compile(r"\[REPLAN_QP_INPUT\] query_ns=(\d+) input_sha256=(\w+)")
RESIDUAL = re.compile(r"primal_res=([\d.eE+-]+).*?dual_res=([\d.eE+-]+)")


def qp_attempts(runtime, tag):
    rows = {}
    pending = None
    for logfile in sorted((runtime/"outputs/cdf_model_ab"/(tag+"_ros_logs")).rglob("rosout.log*")):
        with logfile.open(errors="replace") as stream:
            for line in stream:
                if " /local_sparse_scp_planner_node " not in line:
                    continue
                if match := DIMENSION.search(line):
                    pending = dict(variables=int(match[1]),equalities=int(match[2]),inequalities=int(match[3]))
                elif pending is not None and (match := RECEIPT.search(line)):
                    pending.update(query=int(match[1]),input_sha256=match[2])
                elif pending is not None and (match := RET.search(line)):
                    instant = int(Decimal(line.split(" ",1)[0])*1_000_000_000)
                    pending.update(status=match[1],duration_ms=float(match[2]),ros_ns=instant)
                    rows[instant]=pending
                elif pending is not None and "ros_ns" in pending and (match := RESIDUAL.search(line)):
                    instant = int(Decimal(line.split(" ",1)[0])*1_000_000_000)
                    # A separate SCP result is attributable only in the same
                    # ROS tick. Delayed results retain missing residuals.
                    if instant==pending["ros_ns"]:
                        pending.update(primal_residual=float(match[1]),dual_residual=float(match[2]))
    return rows


def disposition(condition):
    if condition == "stop_sweep_below_h":
        return "measured_state_predicted_stop_violates_floor"
    if condition in ("joint_state_future","grid_future","joint_state_stale","grid_stale"):
        return "signing_and_execution_state_evidence_differ"
    return condition or "missing_source_subcondition"


def build(workspace, out):
    old = workspace / STUDY / "612_round11"
    request_file=old/"c5r/c_metrics/request_followup/requests.csv"
    with request_file.open() as stream:
        requests=list(csv.DictReader(stream))
    causes=Counter(r["first_shared_reason"] or "no_callback" for r in requests)
    qp, audit, held = [], [], []
    for row in csv.DictReader((old/"c5r/registered_windows.csv").open()):
        tag=row["tag"]
        metrics=old/"c5r/metrics"/tag
        original=json.loads((old/"c/plan_funnel"/(tag+".json")).read_text())
        native=qp_attempts(workspace/".runtime_tmp"/tag/"baseline/fixed/runtime",tag)
        for record in original["records"]:
            if record["raw_stamps"] or not record["qp_returns"]:
                continue
            attempt=record["qp_returns"][-1]
            if "max iterations" not in attempt["status"].lower():
                continue
            proof=native.get(attempt["ros_ns"],{})
            proof=proof if proof.get("query")==attempt["query"] else {}
            qp.append(dict(tag=tag,plan=record["plan"],**attempt,holding_s=record["near_static_while_solving_sim_s"],
                           variables=proof.get("variables"),equalities=proof.get("equalities"),
                           inequalities=proof.get("inequalities"),primal_residual=proof.get("primal_residual"),
                           dual_residual=proof.get("dual_residual"),cause=record["no_raw_reason"]))
        held.append(dict(tag=tag, causes=original["held_sim_s_by_cause"],
                         named=original["named_stage_held_sim_s"]))
        evidence=json.loads((metrics/"review_latency_and_reasons.json").read_text())
        for e in evidence["conditions"]["execution"]["rows"]:
            audit.append(dict(tag=tag,**e,interpretation=disposition(e["condition"])))
    result=dict(requests_by_first_compatible_callback=dict(causes),requests=len(requests),held=held,
                qp=qp, qp_count=len(qp), qp_holding_s=sum(r["holding_s"] for r in qp),
                qp_count_without_native_supersession=sum(r["cause"]!="native_ladder_superseded_running_plan" for r in qp),
                qp_holding_without_native_supersession_s=sum(r["holding_s"] for r in qp
                       if r["cause"]!="native_ladder_superseded_running_plan"),
                qp_dimension_identified=sum(r["variables"] is not None for r in qp),
                qp_residual_identified=sum(r["primal_residual"] is not None for r in qp),
                execution=audit, execution_breakdown=dict(Counter(r["condition"] for r in audit)),
                timing_association="Round 11 request sender was not present in the shared Bool callback. Per-request matching remains temporally compatible.")
    out.mkdir(parents=True,exist_ok=True)
    save(out/"round11_hold_evidence.json",result)
    for filename, rows in (("iteration_caps.csv",qp),("negative_audits.csv",audit)):
        if not rows:
            continue
        with (out/filename).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    build(args.workspace,args.output)
