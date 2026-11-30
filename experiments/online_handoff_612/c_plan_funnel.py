"""Follow each actual first CDF query through native QP, raw wire, admission and signing."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path
import re

from c_stage_report import read, save
from c1_hold_timeline import fields
from c_intervention_provenance import file_hash


EVENTS = re.compile(
    r"\[(F1_PLAN_STARTED|SLOW_MOTION_QUERY|SLOW_MOTION_SOLVE|REPLAN_QP_INPUT|REPLAN_OUTPUT|REPLAN_SUPERSEDED|REPLAN_LADDER|SLOW_MOTION_RAW|REPLACEMENT_DIRECTION_RAW|MONITOR_REFUSAL|MONITOR_ALTERNATE|SPEED_CAP_PLAN)\] (.*)$"
)
RET = re.compile(
    r"\[LocalSparseSCPPlanner\] sparse PIQP solve returned status=(.*?) total_ms=([\d.]+)"
)


def native(logs):
    rows = []
    for path in logs:
        with path.open(errors="replace") as f:
            for s in f:
                if " /local_sparse_scp_planner_node " not in s:
                    continue
                m = EVENTS.search(s)
                ret = RET.search(s)
                if not m and not ret:
                    continue
                t = int(Decimal(s.split(" ", 1)[0]) * 1_000_000_000)
                if ret:
                    rows.append(
                        (t, "qp_return", dict(status=ret[1], wall_ms=float(ret[2])))
                    )
                else:
                    data = fields(m[2])
                    reason = re.search(r" reason=(.+?) reversible=", m[2])
                    if reason:
                        data["reason"] = reason[1]
                    rows.append((t, m[1], data))
    return sorted(rows, key=lambda e: e[0])


def csv_messages(run, name):
    with (run / (name + ".csv")).open() as f:
        for line in f:
            if line[:1].isdigit():
                stamp, body = line.rstrip().split(",", 1)
                yield int(stamp), fields(body)


def summarize(events, summaries, admissions, wire_stamps, terminals, lo, hi):
    # All paired events come from one native process. If more than one QP is
    # concurrently pending, its untagged return remains explicitly unassigned.
    ledger = defaultdict(
        lambda: dict(
            queries=set(),
            raw=set(),
            output=[],
            qp=[],
            numeric=set(),
            summary=[],
            starts=[],
            superseded=[],
            named=[],
            qualified_solves=[],
        )
    )
    queries = {}
    inputs = []
    contended = False
    ambiguous = 0
    unmatched_returns = 0
    ladder_revision = None
    ordinary = defaultdict(list)
    withheld = defaultdict(list)
    written = defaultdict(list)
    for t, kind, d in events:
        if t >= hi:
            continue
        if kind == "F1_PLAN_STARTED":
            n = int(d["plan"])
            q = int(d["query"])
            queries[q] = n
            if lo <= int(d["ros_ns"]) < hi:
                ledger[n]["starts"].append(int(d["ros_ns"]))
        elif kind == "SLOW_MOTION_QUERY":
            q = int(d["query_stamp_ns"])
            n = int(d["plan_seq"])
            if q in queries and queries[q] != n:
                raise ValueError("Conflicting query owner")
            queries[q] = n
            ledger[n]["queries"].add(q)
        elif kind == "REPLAN_QP_INPUT":
            q = int(d["query_ns"])
            inputs.append(q)
            contended |= len(inputs) > 1
        elif kind == "qp_return":
            if not inputs:
                if lo <= t:
                    unmatched_returns += 1
                continue
            q = inputs.pop(0)
            if contended:
                if t >= lo:
                    ambiguous += 1
                contended = bool(inputs)
            elif q in queries:
                ledger[queries[q]]["qp"].append(dict(query=q, ros_ns=t, **d))
        elif kind == "SLOW_MOTION_SOLVE":
            q = int(d["query_stamp_ns"])
            if q in queries:
                ledger[queries[q]]["numeric"].add(int(d["solve_id"]))
        elif kind == "REPLAN_SUPERSEDED":
            ledger[int(d["plan"])]["superseded"].append(
                dict(ros_ns=t, revision=int(d["revision"]))
            )
        elif kind == "REPLAN_LADDER":
            ladder_revision = int(d["revision"])
            if d.get("reason", "").startswith("solver_"):
                # The native ladder clears its plan before publishing the next
                # revision. Only pair this with a same-stamp, identified QP return.
                for n in sorted(ledger.keys(), reverse=True):
                    candidate = ledger[n]["qp"]
                    if not candidate or candidate[-1]["ros_ns"] != t:
                        continue
                    if d["reason"] == "solver_" + candidate[-1]["status"]:
                        ordinary[t].append((n, d["reason"], d["state"]))
        elif kind == "REPLAN_OUTPUT":
            n = int(d["plan"])
            rev = int(d["revision"])
            raw = int(d["raw_ns"])
            ledger[n]["output"].append(
                dict(
                    ros_ns=t,
                    raw=raw,
                    query=int(d["query_ns"]),
                    revision=rev,
                    last_published_ladder_revision=ladder_revision,
                )
            )
        elif kind in ("REPLACEMENT_DIRECTION_RAW", "SLOW_MOTION_RAW"):
            n = int(d["plan_seq"])
            raw = int(d["raw_candidate_stamp_ns"])
            if raw in wire_stamps:
                ledger[n]["raw"].add(raw)
                written[raw].append(n)
        elif kind in ("MONITOR_REFUSAL", "MONITOR_ALTERNATE", "SPEED_CAP_PLAN"):
            n = d.get("plan", d.get("plan_seq"))
            if n and n.isdigit():
                withheld[int(n)].append(dict(ros_ns=t, native=kind, detail=d))
    for at, ties in ordinary.items():
        if len(ties) == 1:
            n, why, state = ties[0]
            ledger[n]["named"].append(dict(ros_ns=at, reason=why, next_state=state))
    for t, d in summaries:
        if not lo <= t < hi or not d.get("plan_seq", "").isdigit():
            continue
        n = int(d["plan_seq"])
        name = d["event"]
        ledger[n]["summary"].append(dict(ros_ns=t, event=name, status=d.get("status")))
        if name == "scp_solved" and d.get("status") == "solved":
            ledger[n]["qualified_solves"].append(t)
    transactions = defaultdict(dict)
    for t, d in admissions:
        if not lo <= t < hi:
            continue
        if (
            not d.get("raw_candidate_stamp_ns", "").isdigit()
            or not d.get("sequence", "").isdigit()
        ):
            continue
        raw = int(d["raw_candidate_stamp_ns"])
        key = (d.get("session"), int(d["sequence"]), raw)
        stage = d.get("admission_stage")
        if stage:
            transactions[raw].setdefault(key, set()).add(stage)
    term_by_plan = defaultdict(list)
    for t in terminals:
        if t["plan"] is not None:
            term_by_plan[t["plan"]].append(t)
    records = []
    for n, data in sorted(ledger.items()):
        if not data["starts"]:
            continue
        if len(data["starts"]) != 1:
            raise ValueError("Multiple first-query events for same plan")
        raw = sorted(data["raw"])
        events_ = [s["event"] for s in data["summary"]]
        qps = data["qp"]
        plans = term_by_plan[n]
        trials = [
            (k, sorted(s))
            for stamp in raw
            for k, s in transactions.get(stamp, {}).items()
        ]
        stale_before_send = [
            r
            for r in data["output"]
            if r["raw"] not in raw
            and r["revision"]
            and r["last_published_ladder_revision"] is not None
            and r["revision"] != r["last_published_ladder_revision"]
        ]
        if raw:
            reason = None
        elif data["superseded"]:
            reason = "native_ladder_superseded_running_plan"
        elif stale_before_send:
            reason = "bound_ladder_revision_changed_before_publish"
        elif withheld[n]:
            reason = "native_withheld/" + withheld[n][-1]["detail"].get(
                "reason", withheld[n][-1]["native"]
            )
        elif "candidate_withheld" in events_:
            reason = "native_withheld_subreason_unidentified"
        elif data["named"]:
            reason = "ladder_after/" + data["named"][-1]["reason"]
        elif "repair_qp_candidate_replacement_wait" in events_:
            reason = "failed_QP_to_replacement/" + (
                qps[-1]["status"] if qps else "unresolved_status"
            )
        elif qps and qps[-1]["status"] != "solved":
            reason = "last_returned_QP/" + qps[-1]["status"]
        elif data["qualified_solves"]:
            reason = "accepted_SCP_result_without_raw_or_identified_withhold"
        elif data["numeric"]:
            reason = "numeric_QP_solved_without_accepted_SCP_result"
        elif data["queries"]:
            reason = "issued_local_query_without_identified_final_disposition"
        else:
            reason = "started_without_recorded_solver_outcome"
        rec = dict(
            plan=n,
            first_native_cdf_query_ros_ns=data["starts"][0],
            queries=sorted(data["queries"]),
            qp_returns=qps,
            numeric_solve_ids=sorted(data["numeric"]),
            accepted_scp_solved_ros_ns=data["qualified_solves"],
            produced_before_wire=data["output"],
            raw_stamps=raw,
            admission=[
                dict(session=k[0], sequence=k[1], raw_ns=k[2], stages=s)
                for k, s in trials
            ],
            terminal_reviews=plans,
            no_raw_reason=reason,
            solver_ladder_transitions=data["named"],
            superseded=data["superseded"],
            native_withholds=withheld[n],
            native_summary_events=sorted(set(events_)),
        )
        records.append(rec)

    def number_plans(k):
        return sum(bool(r[k]) for r in records)

    total_signed = sum(t["class"] == "signed" for t in terminals)
    counts = dict(
        actual_first_cdf_query_starts=len(records),
        any_numerical_qp_solve_plans=number_plans("numeric_solve_ids"),
        any_accepted_scp_solve_plans=number_plans("accepted_scp_solved_ros_ns"),
        produced_prepublication_digest_plans=number_plans("produced_before_wire"),
        published_raw_plans=number_plans("raw_stamps"),
        raw_wire_stamps_in_window=len(wire_stamps),
        received_review_plans=sum(
            any(
                any(
                    y in a["stages"]
                    for y in (
                        "received",
                        "gcdf",
                        "vbc",
                        "terminal",
                        "accepted",
                        "result",
                        "committed",
                    )
                )
                for a in r["admission"]
            )
            for r in records
        ),
        gcdf_or_vbc_stage_plans=sum(
            any(any(y in a["stages"] for y in ("gcdf", "vbc")) for a in r["admission"])
            for r in records
        ),
        with_terminal_plans=number_plans("terminal_reviews"),
        terminal_reviews_in_window=len(terminals),
        safety_signed_plans=sum(
            any(t["class"] == "signed" for t in r["terminal_reviews"]) for r in records
        ),
        safe_commits_in_window=total_signed,
        no_raw_plan_count=sum(r["no_raw_reason"] is not None for r in records),
        source_qp_attempts_ambiguously_overlapping=ambiguous,
        source_qp_returns_without_start=unmatched_returns,
        distinct_raw_wires_without_native_publisher_link=len(
            wire_stamps - set(written)
        ),
    )
    return dict(
        counts=counts,
        no_raw_reason_counts=dict(
            Counter(r["no_raw_reason"] for r in records if r["no_raw_reason"])
        ),
        records=records,
        scope="Native first-published CDF query defines a start. Numeric PIQP success, SCP acceptance, calculated digest, actual raw wire, admission stages and signed terminal are distinct. Counts are unique plans unless labelled wire/commit/review. Plans starting before the window can still deliver an in-window raw or terminal. A last observed QP status lacks a causal cancellation identity unless separately reported.",
    )


def score(root, directory, tag):
    rt = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    run = next(rt.glob("outputs/*/*live_" + tag + "/run"))
    logs = sorted(
        (rt / "outputs/cdf_model_ab" / (tag + "_ros_logs")).rglob("rosout.log*")
    )
    c4 = read(directory / "c4" / (tag + ".json"))
    start, end = c4["armed_bounds_ros_ns"]
    with (run / "raw_candidate_trajectory.csv").open() as f:
        wires = {
            int(row[2])
            for row in csv.reader(f)
            if row[0].isdigit() and start <= int(row[2]) < end
        }
    result = summarize(
        native(logs),
        csv_messages(run, "local_planner_summary"),
        csv_messages(run, "candidate_admission_status"),
        wires,
        c4["terminal_records"],
        start,
        end,
    )
    by_plan = {r["plan"]: r for r in result["records"]}
    solving = Counter()
    named = Counter()
    causes = Counter()
    by_outcome = Counter()
    with gzip.open(directory / "c1" / tag / "ticks.csv.gz", "rt") as tickstream:
        for tick in csv.DictReader(tickstream):
            if tick["near_static_hold"] != "True":
                continue
            width = int(tick["end_ros_ns"]) - int(tick["start_ros_ns"])
            causes[tick["cause"]] += width
            if tick["cause"] == "named_state":
                named[tick["reason"]] += width
            if tick["cause"] != "solving":
                continue
            m = re.fullmatch(
                r"(?:native_plan_|local_cdf/|local_plan/)(\d+)", tick["reason"]
            )
            n = int(m[1]) if m else None
            solving[n] += width
            owner = by_plan.get(n, {})
            why = owner.get("no_raw_reason") or (
                "raw_published" if owner.get("raw_stamps") else "plan_source_unmatched"
            )
            by_outcome[why] += width
    for n, row in by_plan.items():
        row["near_static_while_solving_sim_s"] = solving[n] / 1e9
    result["held_sim_s_by_cause"] = {k: v / 1e9 for k, v in causes.items()}
    result["named_stage_held_sim_s"] = {k: v / 1e9 for k, v in named.items()}
    result["held_while_solving_sim_s_by_plan_outcome"] = {
        k: v / 1e9 for k, v in by_outcome.items()
    }
    result.update(
        tag=tag,
        window_ros_ns=[start, end],
        rosout_sha256={str(p): file_hash(p) for p in logs},
        terminal_classification_sha256=file_hash(directory / "c4" / (tag + ".json")),
        source_archive_sha256=read(directory / "inputs" / (tag + ".json"))[
            "archive_sha256"
        ],
    )
    dest = directory / "plan_funnel"
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / (tag + ".json"), result)
    return result
