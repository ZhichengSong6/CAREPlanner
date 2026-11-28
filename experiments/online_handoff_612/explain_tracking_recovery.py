"""Join a native tracking stop to its recovery attempts through the next tracker acceptance."""


def stamp(row, name):
    value = row.get(name)
    return round(value * 1e9) if value is not None else None


def recovery_records(score, hold, stops):
    timeline = score["timeline"]
    window = score["summary"]["window"]
    window_end = stamp(window, "end_ros_s")
    trajectories = {x["exec_ns"]: x for x in timeline["trajectories"]}
    reports = []
    for stop in stops:
        owner, start = stop["execution_stamp_ns"], stop["stamp_ns"]
        traj = trajectories.get(owner)
        row = dict(
            execution_stamp_ns=owner,
            monitor_stamp_ns=start,
            native_reason=stop["reason"],
            owner_found_in_tracker_accept_receipts=traj is not None,
        )
        reports.append(row)
        if traj is None:
            continue
        next_accept = stamp(traj, "next_tracker_accept_ros_s")
        has_next = next_accept is not None and next_accept <= window_end
        end = next_accept if has_next else window_end
        if end < start:
            row["status"] = "monitor_timestamp_after_next_tracker_acceptance"
            continue
        attempts = []
        for p in timeline["plans"]:
            begin, finish, verdict = (
                stamp(p, "start_ros_s"),
                stamp(p, "finish_ros_s"),
                stamp(p, "verdict_ros_s"),
            )
            if not any(
                t is not None and start <= t <= end for t in (begin, finish, verdict)
            ):
                continue
            attempts.append(
                dict(
                    plan=p["plan"],
                    trigger=p["trigger"],
                    start_ros_ns=begin,
                    start_wall_s=p.get("start_wall_s"),
                    raw_candidate_stamp_ns=p.get("raw_ns"),
                    audit_tx=p.get("audit_tx"),
                    finish_ros_ns=finish,
                    verdict_ros_ns=verdict,
                    verdict_wall_s=p.get("verdict_wall_s"),
                    terminal_within_owner=verdict is not None
                    and start <= verdict <= end,
                    outcome=p.get("outcome"),
                    gate=p.get("gate"),
                    execution_stamp_ns=p.get("exec_ns"),
                )
            )
        measured_hold = 0.0
        after_terminal = 0.0
        for part in hold["all_hold_slices"]:
            if part["execution_stamp_ns"] != owner or not part["measured_near_static"]:
                continue
            a, b = part["from_ros_ns"], part["to_ros_ns"]
            lo, hi = max(a, start), min(b, end)
            if hi <= lo:
                continue
            seconds = (part["to_wall_s"] - part["from_wall_s"]) * (hi - lo) / (b - a)
            measured_hold += seconds
            labels = [part["category"] + "/" + part["reason"], *part["simultaneous"]]
            if any("/after_terminal_until_next_attempt/" in label for label in labels):
                after_terminal += seconds
        terminals = [p for p in attempts if p["terminal_within_owner"]]
        last = max(terminals, key=lambda p: p["verdict_ros_ns"], default=None)
        row.update(
            status="window_ended_with_owner"
            if not has_next
            else "next_execution_accepted",
            interval_end_ros_ns=end,
            next_execution_stamp_ns=traj.get("next_exec_ns") if has_next else None,
            interval_end_wall_s=traj.get("next_tracker_accept_wall_s")
            if has_next
            else window["wall_s"],
            near_static_hold_wall_s=measured_hold,
            near_static_hold_after_terminal_until_next_attempt_wall_s=after_terminal,
            plan_starts=sum(
                p["start_ros_ns"] is not None and start <= p["start_ros_ns"] <= end
                for p in attempts
            ),
            terminal_verdicts=len(terminals),
            last_terminal=last,
            plan_starts_after_last_terminal=(
                sum(
                    p["start_ros_ns"] is not None
                    and last["verdict_ros_ns"] < p["start_ros_ns"] <= end
                    for p in attempts
                )
                if last is not None
                else None
            ),
            attempts=attempts,
        )
    return reports
