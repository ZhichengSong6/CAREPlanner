"""Follow tracker start refusals back to the signed candidate and forward to actual task work."""

import json
import re
from zipfile import ZipFile

from audit_final_failure_recovery import paths
from audit_mount_envelope import open_bag
from slow_motion_attribution import messages


TOPIC = "/care_planner/execution/start_refused"
DIGEST = re.compile(r"[0-9a-f]{64}")
WALL = re.compile(r"\[([0-9]+\.[0-9]+),\s*([0-9]+\.[0-9]+)\]")
MARKERS = re.compile(r"\[(MONITOR_REFUSAL|EXECUTION_START_REFUSED|F1_LIVENESS)\] (.*)")


def fields(text):
    return dict(word.split("=", 1) for word in text.split() if "=" in word)


def join_refusals(decisions, signed, received, physical_times, starts, terminals, window):
    result = []
    beginning = window["start_wall_unix_s"]
    duration = window["end_monotonic_s"] - window["start_monotonic_s"]
    for execution, d in sorted(decisions.items(), key=lambda v: int(v[1]["decision_ns"])):
        if not window["start_ros_ns"] <= int(d["decision_ns"]) <= window["end_ros_ns"]:
            continue
        s, p = signed.get(execution), received.get(execution)
        row = dict(decision=d, tracker_wall_s=physical_times.get(execution),
                   signature=s, planner_receipt=p, same_signed_candidate=False,
                   next_work=None, tracker_to_work_wall_s=None, receipt_to_work_wall_s=None,
                   censored_after_receipt_s=None, outcome="missing_signed_candidate")
        result.append(row)
        if not s or not DIGEST.fullmatch(s.get("path_signature") or ""):
            continue
        row["outcome"] = "missing_planner_receipt"
        if not p:
            continue
        matched = all(s[k] == p[k] for k in ("execution_stamp_ns", "raw_candidate_stamp_ns",
                                               "audited_trajectory_stamp_ns"))
        row["same_signed_candidate"] = matched
        if not matched:
            row["outcome"] = "contradictory_planner_receipt"
            continue
        t = (int(p["wall_ns"]) * 1e-9) - beginning
        # The reversible hold is a receipt. Only fresh solver work or an explicitly
        # named terminal on the same task can close the recovery interval.
        candidates = sorted((a for a in starts + terminals if
                             str(a["goal"]) == str(p["goal"]) and
                             t <= a["wall"] <= duration), key=lambda a: a["wall"])
        if not candidates:
            row.update(outcome="window_censored", censored_after_receipt_s=max(0., duration - t))
            continue
        next_work = candidates[0]
        row.update(outcome=next_work["event"], next_work=next_work,
                   receipt_to_work_wall_s=next_work["wall"] - t)
        if row["tracker_wall_s"] is not None:
            row["tracker_to_work_wall_s"] = next_work["wall"] - row["tracker_wall_s"]
    return result


def score_onsets(root, stage, case, details, out):
    tag, win = case["tag"], case["win"]
    destination = out / "execution_start_refusals" / (tag + ".json")
    if destination.exists():
        cached = json.loads(destination.read_text())
        if cached.get("archive_sha256") == case["archive_sha256"]:
            return cached
    runtime, source, _ = paths(root, stage, tag)
    observed, signatures, ledger, terminals, physical_times = {}, {}, {}, {}, {}
    with ZipFile(source) as z:
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            for _, msg, _ in bag.read_messages(topics=[TOPIC]):
                f = fields(msg.data)
                key = f["execution_stamp_ns"]
                if key in observed and observed[key] != f:
                    raise ValueError("Conflicting tracker start refusals for " + key)
                observed[key] = f
        for _, f in messages(z, "verification_outcome"):
            if (f.get("committed"), f.get("result"), f.get("safety_gate")) == ("1", "safe", "vbc"):
                signatures[f["execution_stamp_ns"]] = {k: f.get(k) for k in
                    ("seq", "raw_candidate_stamp_ns", "audited_trajectory_stamp_ns",
                     "execution_stamp_ns", "path_signature")}
        # Direct node stdout carries native wall time. ROSOUT can independently
        # recover fully framed markers when the merged stdout has interleaved.
        def consume(line, tracker_stdout=False):
            match = MARKERS.search(line)
            if not match:
                return
            kind, f = match[1], fields(match[2])
            owner = f.get("execution_stamp_ns")
            if kind == "EXECUTION_START_REFUSED":
                if not owner or not f.get("decision_ns", "").isdigit():
                    return
                if win["start_ros_ns"] <= int(f["decision_ns"]) <= win["end_ros_ns"] and owner not in observed:
                    raise ValueError("Tracker logged a start refusal missing from the recorded ROS topic " + owner)
                original = observed.get(owner)
                literal = WALL.search(line) if tracker_stdout else None
                if literal and original and original["decision_ns"] == f["decision_ns"]:
                    physical_times[owner] = float(literal[1]) - win["start_wall_unix_s"]
            elif kind == "MONITOR_REFUSAL" and f.get("action") in ("execution_start_refused", "start_refused_hold"):
                if all(f.get(k, "").isdigit() for k in ("raw_candidate_stamp_ns",
                       "audited_trajectory_stamp_ns", "execution_stamp_ns", "goal", "wall_ns")):
                    ledger[owner] = f
            elif (kind == "F1_LIVENESS" and f.get("terminal") == "1" and
                  f.get("terminal_reason", "none") != "none" and f.get("wall_ns", "").isdigit() and f.get("goal")):
                t = int(f["wall_ns"]) * 1e-9 - win["start_wall_unix_s"]
                terminals[f["wall_ns"]] = dict(event="named_terminal", goal=f["goal"],
                                                 wall=t, reason=f["terminal_reason"])

        for member in ("logs/controlled.log", "logs/low_level_tracker.log"):
            with z.open(member) as stream:
                for line in stream:
                    if any(marker in line for marker in (b"[EXECUTION_START_REFUSED]", b"[MONITOR_REFUSAL]", b"[F1_LIVENESS]")):
                        consume(line.decode(errors="replace"), member.endswith("low_level_tracker.log"))
        rosout = runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs")
        for path in sorted(rosout.glob("*/rosout.log*")):
            if path.parent.name == "latest":
                continue
            with path.open("rb") as stream:
                for line in stream:
                    if b"[MONITOR_REFUSAL]" in line or b"[F1_LIVENESS]" in line or b"[EXECUTION_START_REFUSED]" in line:
                        consume(line.decode(errors="replace"))
    starts = [dict(event="actual_plan", goal=x["goal"], wall=x["wall"], plan=x["plan"],
                   ros_ns=x["ros_ns"]) for x in details["actual_starts"]]
    records = join_refusals(observed, signatures, ledger, physical_times, starts, list(terminals.values()), win)
    result = dict(tag=tag, archive_sha256=case["archive_sha256"], topic=TOPIC,
                  physical_refusals=len(records), matched=sum(r["same_signed_candidate"] for r in records),
                  resolved=sum(r["next_work"] is not None for r in records), records=records)
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    return result
