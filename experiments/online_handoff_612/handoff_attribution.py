"""Apply the mutually exclusive 611 near-static attribution and preserve its overlap flags."""

from bisect import bisect_left, bisect_right
from collections import Counter as C
import json
import math
from zipfile import ZipFile
import numpy as np
from handoff_data import number, parse_ns, rows
from audit_original_window_time import REGULAR_HOLD

LABELS = ("A", "B", "C", "D", "E", "U")


def pct(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0, "p50": None, "p90": None}
    return {
        "n": len(vals),
        "p50": float(np.percentile(vals, 50)),
        "p90": float(np.percentile(vals, 90)),
    }


def lag(start, end):
    return end - start if end is not None and start is not None else None


def dd(d, n):
    wall = d["wall"]
    valid = d["inwin"]
    p = d["p"]
    sr = d["start"]
    end = d["end"]
    req = d["req"]
    byst = d["byst"]
    plans = d["plans"]
    edges = d["edges"]
    times = d["times"]
    lastref = d["lastref"]
    redges = d["redges"]
    local = d["ordered"]
    cts = d["commits"]
    cc = d["candidate_by_tx"]
    trk = d["tracker"]
    modes = d["regime"]
    out = {
        k: []
        for k in (
            "trajectories",
            "requests",
            "candidates",
            "plans",
            "per_second",
            "episodes",
            "replacement_windows",
            "replacement_events",
        )
    }
    summary = {
        "input": d["info"],
        "window": {
            "start_ros_s": sr,
            "end_ros_s": end,
            "wall_s": d["dur"],
            "reached": d["stat"]["goal_reached"],
        },
    }
    actual = {}
    for _, f in rows(p, "tracker_summary"):
        st = int(f["execution_stamp_ns"])
        ct = byst.get(st)
        if (
            ct
            and f["source"] == "active_trajectory"
            and float(f["phase_s"]) + 1e-8 >= ct["prefix"]
        ):
            actual.setdefault(st, parse_ns(f, "sample_ros_ns"))

    def xy(rec, key, v):
        rec[key + "_ros_s"] = v
        rec[key + "_wall_s"] = wall(v) if v is not None else None

    def firststage(c, name):
        return next((t for t, s in c["events"] if s == name), None)

    def target(pl):
        if not pl:
            return "unknown"
        if pl["cand"]:
            return pl["cand"]["result"]
        if pl.get("finish_kind") == "raw_not_resubmitted":
            return "raw_not_resubmitted"
        return (
            "raw_without_admission_record"
            if pl["raw"] is not None
            else "no_raw_candidate"
        )

    def it(x):
        return int(bool(x))

    def fn(x, y):
        return y.get(x) if y else None

    rate = d["speed"]
    dt = np.diff(edges)
    r1 = [
        (
            max(0.0, ev["monotonic_s"] - d["sm"] - ev["fields"]["compute_ms"] / 1000),
            ev["monotonic_s"] - d["sm"],
        )
        for ev in d["trace"]
        if ev.get("stage") == "local_r1_observation_direction"
        and number(ev["fields"], "compute_ms") is not None
    ]

    def overlap_r1(t0, t1):
        a, b = wall(t0), wall(t1)
        if a is None or b is None:
            return None
        spans = sorted((max(a, x), min(b, y)) for x, y in r1 if min(b, y) > max(a, x))
        total = 0.0
        last = -1.0
        for x, y in spans:
            total += max(0.0, y - max(x, last))
            last = max(last, y)
        return total

    for r in sorted(req.values(), key=lambda v: v["id"]):
        ct = byst[r["st"]]
        nx = ct["next"]
        pl = plans.get(r["own"])
        c = pl["cand"] if pl else None
        ownct = byst.get(c["st"]) if c else None
        pr = plans.get(r["inc"])
        nextplan = nx["c"]["plan"] if nx else None
        r["ownim"] = bool(nx and ownct is nx)
        r["nextin"] = bool(nx and valid(nx["t"]))
        signed = lag(wall(r["t"]), wall(nx["t"])) if nx else None
        r["lat_wall"] = max(0.0, signed) if signed is not None else None
        r["ownlat_wall"] = lag(wall(r["t"]), wall(ownct["t"])) if ownct else None
        r["late"] = bool(r["nextin"] and nx["t"] > ct["brake"] + 1e-7)
        r["lateend"] = bool(r["nextin"] and nx["t"] > ct["end"] + 1e-7)
        ro = dict(
            scene=n,
            req=r["id"],
            out_exec_ns=r["st"],
            out_track_seq=ct["seq"],
            disposition=r["kind"],
            phase_s=r["phase"],
            remaining_s=r["rem"],
            actual_prefix_s=ct["prefix"],
            lead_to_brake_ros_s=ct["prefix"] - r["phase"],
            remaining_total_ros_s=r["rem"],
            counter_snapshot_plan=r["seenplan"],
            counter_snapshot_event=r["seenevent"],
            own_plan=r["own"],
            own_reason=fn("reason", pl),
            own_result=target(pl) if pl else None,
            own_audit_tx=fn("tx", c),
            own_gate=fn("gate", c),
            own_exec_ns=fn("st", ownct),
            own_is_next=r["ownim"],
            next_exec_ns=fn("st", nx),
            next_plan=nextplan,
            next_in_window=r["nextin"],
            next_after_brake=r["late"] if r["nextin"] else None,
            next_after_end=r["lateend"] if r["nextin"] else None,
            req_to_next_wall_s=r["lat_wall"],
            req_to_next_ros_s=max(0.0, nx["t"] - r["t"]) if nx else None,
            signed_next_minus_req_ros_s=lag(r["t"], nx["t"]) if nx else None,
            req_to_own_wall_s=r["ownlat_wall"],
            req_to_own_ros_s=lag(r["t"], ownct["t"]) if ownct else None,
            inc_plan=fn("id", pr),
            inc_evidence=r["incquality"],
            inc_reason=fn("reason", pr),
            inc_result=target(pr) if pr else None,
            inc_exec_ns=pr["cand"]["st"] if pr and pr["cand"] else None,
            inc_is_next=(pr["id"] == nextplan if pr and nx else None),
            r1_overlap_to_own_wall_s=overlap_r1(r["t"], ownct["t"]) if ownct else None,
        )
        for key, v in [
            ("req", r["t"]),
            ("counter_seen", r["seen"]),
            ("old_brake", ct["brake"]),
            ("old_end", ct["end"]),
            ("own_start", fn("start", pl)),
            ("own_finish", fn("finish", pl)),
            ("own_audit_end", fn("ver", c)),
            ("own_commit", fn("t", ownct)),
            ("next_commit", fn("t", nx)),
            ("inc_start", fn("start", pr)),
            ("inc_finish", fn("finish", pr)),
        ]:
            xy(ro, key, v)
        ro["tracker_req_direct_wall_s"] = r["w"]
        if valid(r["t"]):
            out["requests"].append(ro)
    for ct in cts:
        c = ct["c"]
        pl = plans[c["plan"]]
        nx = ct["next"]
        nc = nx["c"] if nx else None
        np0 = plans[nc["plan"]] if nc else None
        r = req.get(ct["req"])
        own = plans.get(r["own"]) if r else None
        ownc = own["cand"] if own else None
        v = c["v"]
        firstcross = actual.get(ct["st"])
        ro = dict(
            scene=n,
            track_seq=ct["seq"],
            exec_ns=ct["st"],
            measured_phase_pause_ros_s=ct["pause"],
            stopped_before_active_sample=ct.get("stopped_before_active_sample",False),
            plan=pl["id"],
            trigger=pl["reason"],
            audit_tx=c["tx"],
            result=c["result"],
            gate=c["gate"],
            view=v["verification_view"],
            prefix_ros_s=ct["prefix"],
            brake_ramp_ros_s=number(v, "brake_duration_s"),
            duration_ros_s=ct["dur"],
            prefix_reached_in_tracker=firstcross is not None,
            next_replaced_before_brake=(
                nx["at"] < ct["brake"] - 1e-7 if nx and valid(nx["at"]) else None
            ),
            req=ct["req"],
            req_disposition=fn("kind", r),
            req_plan=fn("id", own),
            req_plan_result=target(own) if own else None,
            req_audit_gate=fn("gate", ownc),
            next_exec_ns=fn("st", nx),
            next_plan=fn("id", np0),
            next_trigger=fn("reason", np0),
            next_audit_tx=fn("tx", nc),
            next_audit_result=fn("result", nc),
            next_in_window=bool(nx and valid(nx["t"])),
            req_own_is_next=r["ownim"] if r else None,
            prefix_travel_inf_rad=ct["pfx_span"],
            first_velocity_inf_rad_s=ct["v0"],
            prefix_velocity_peak_inf_rad_s=ct["vpeak"],
        )
        for k in [
            "handoff_rebase_applied",
            "handoff_rebase_clamped",
            "handoff_rebase_shift_inf",
            "handoff_rebase_target_shift_inf",
            "handoff_rebuilds",
            "handoff_start_prediction",
            "precommit_suffix_phase_s",
            "precommit_suffix_start_shift_inf",
            "commit_start_measured_mismatch_inf",
            "dispatch_start_measured_mismatch_inf",
            "raw_start_measured_mismatch_inf_at_dispatch",
            "normal_nodal_motion",
            "repair_nodal_motion",
            "prefix_endpoint_max_abs_velocity",
        ]:
            ro[k] = number(v, k)
        ref_last = bisect_left(lastref[:, 0], ct["at"] - 1e-8) - 1
        ro["prev_ref_age_ros_s"] = None
        ro["old_to_new_start_velocity_inf_rad_s"] = None
        if ref_last >= 0:
            age = ct["at"] - lastref[ref_last, 0]
            ro["prev_ref_age_ros_s"] = age
            if age <= 0.03:
                ro["old_to_new_start_velocity_inf_rad_s"] = float(
                    max(abs(lastref[ref_last, 1:] - d["commitdata"][ct["st"]][0, 7:14]))
                )
        ro["old_completed_at_next_accept"] = (
            nx["at"] > ct["end"] + 1e-7 if nx and valid(nx["at"]) else None
        )
        for key, z in [
            ("plan_start", pl["start"]),
            ("plan_finish", pl["finish"]),
            ("audit_offer", firststage(c, "offered")),
            ("audit_end", c["ver"]),
            ("commit", ct["t"]),
            ("tracker_accept", ct["at"]),
            ("tracker_message", ct["tracker_log_t"]),
            ("brake", ct["brake"]),
            ("first_tracker_at_or_after_prefix", firstcross),
            ("end", ct["end"]),
            ("req", fn("t", r)),
            ("req_plan_start", fn("start", own)),
            ("req_plan_finish", fn("finish", own)),
            ("req_audit_end", fn("ver", ownc)),
            ("next_plan_start", fn("start", np0)),
            ("next_plan_finish", fn("finish", np0)),
            ("next_audit_offer", firststage(nc, "offered") if nc else None),
            ("next_audit_end", fn("ver", nc)),
            ("next_commit", fn("t", nx)),
            ("next_tracker_accept", fn("at", nx)),
        ]:
            xy(ro, key, z)
        if valid(ct["t"]):
            out["trajectories"].append(ro)
    for c in sorted(cc.values(), key=lambda c: c["tx"]):
        v = c["v"]
        pl = plans[c["plan"]]
        raw = c["raw"] * 1e-9
        ev = (
            None
            if v.get("vbc_evidence") in (None, "none")
            else json.loads(v["vbc_evidence"])
        )
        violations = ev.get("violations", []) if ev else []
        ro = dict(
            scene=n,
            audit_tx=c["tx"],
            session=c["session"],
            plan=c["plan"],
            trigger=pl["reason"],
            parent_req=pl["request"],
            raw_ns=c["raw"],
            exec_ns=c["st"],
            result=c["result"],
            gate=c["gate"],
            failure=v.get("failure_kind"),
            vbc_violations=len(violations) if ev is not None else None,
            initial_support_unknown_count=sum(
                x.get("initial_support_unknown") in (True, 1, "true", "1")
                for x in violations
            )
            if ev is not None
            else None,
            stage_trace_ros=" | ".join(f"{st}@{t:.3f}" for t, st in c["events"]),
            outcome_in_window=valid(c["ver"]),
            last_stage=c["events"][-1][1],
        )
        for k, t in [
            ("raw", raw),
            ("offer", firststage(c, "offered")),
            ("received", firststage(c, "received")),
            ("gcdf", firststage(c, "gcdf")),
            ("vbc", firststage(c, "vbc")),
            ("verdict", c["ver"]),
            ("terminal_record", c["term"]),
            ("admission_terminal_record", c.get("admission_terminal")),
            ("cancel", firststage(c, "cancelled")),
        ]:
            xy(ro, k, t)
        if valid(raw) or valid(c["ver"]):
            out["candidates"].append(ro)
    for pl in local:
        if not valid(pl["start"]):
            continue
        c = pl["cand"]
        ro = dict(
            scene=n,
            plan=pl["id"],
            trigger=pl["reason"],
            mode="PROBE" if pl["probe"] else "REPAIR" if pl["repair"] else "NORMAL",
            parent_req=pl["request"],
            raw_ns=pl["raw"],
            audit_tx=fn("tx", c),
            outcome=target(pl),
            gate=fn("gate", c),
            exec_ns=fn("st", c),
            finish_source=pl["finish_kind"],
            total_plan_reported_ms=pl.get("native_ms"),
        )
        for k, t in [
            ("start", pl["start"]),
            ("finish", pl["finish"]),
            ("verdict", fn("ver", c)),
        ]:
            xy(ro, k, t)
        out["plans"].append(ro)
    trackt = [t for t, _, _ in trk]
    rt = lastref[:, 0]
    mt = [t for t, _, _ in modes]
    ats = [ct["at"] for ct in cts]
    unsafe = sorted(
        (c["ver"], c["tx"])
        for c in cc.values()
        if c["result"] == "unsafe" and c["gate"] in ("vbc", "gcdf_mixed", "gcdf")
    )
    us = [t for t, _ in unsafe]
    committ = [ct["t"] for ct in cts]
    to = sorted((c["ver"], c["tx"]) for c in cc.values() if c["result"] == "timeout")
    tots = [t for t, _ in to]
    # Explicit replacement-pending state transitions, independent of verification result and smooth counters.
    spans = []
    opened = None
    for lt, lf in d["local"]:
        cur = (
            lf.get("candidate_replacement_pending") == "1"
            or lf.get("candidate_replacement_trigger_pending") == "1"
        )
        if cur and opened is None:
            opened = (lt, lf["event"])
        elif not cur and opened is not None:
            spans.append((opened[0], lt, opened[1], lf["event"]))
            opened = None
    if opened is not None and opened[0] < end:
        spans.append((opened[0], end, opened[1], "window_end_right_censored"))
    with ZipFile(d["info"]["archive"]) as z:
        from replacement_trace import records
        replacements=records(z)
    for ev in replacements:
        if not valid(ev["ros_s"]):
            continue
        ro = dict(
            scene=n,
            event=ev["event"],
            request_id=ev.get("request_id"),
            reason=ev.get("reason") or ev.get("trigger_reason"),
            ros_s=ev["ros_s"],
            wall_s=ev["monotonic_s"] - d["sm"],
            evidence=json.dumps(ev, ensure_ascii=False, separators=(",", ":")),
        )
        out["replacement_events"].append(ro)
    for j, (lo, hi, opened, closed) in enumerate(spans):
        if not valid(lo):
            continue
        ro = dict(
            scene=n,
            window=j + 1,
            opening_event=opened,
            closing_event=closed,
            seconds=lag(wall(lo), wall(hi)),
        )
        xy(ro, "from", lo)
        xy(ro, "to", hi)
        out["replacement_windows"].append(ro)
    vfast = np.max(abs(lastref[:, 1:]), axis=1)
    agg = C()
    ep = C()
    states = []
    over = C()
    breakdown = C()
    xref = C()
    each_sec = []
    for s in range(math.ceil(d["dur"])):
        l = min(1.0, d["dur"] - s)
        each_sec.append(
            dict(
                scene=n,
                wall_sec=s,
                wall_span_s=l,
                near_static_s=0.0,
                moving_s=0.0,
                **{k: 0.0 for k in LABELS},
                A_temporal_s=0.0,
                active_low_ref_s=0.0,
                regular_hold_s=0.0,
            )
        )
    lastcat = None
    for k, (t, wt, vmeas) in enumerate(zip(times, dt, rate)):
        # The tracked execution ID is preserved in the detailed rows, including samples already holding the last reference.
        ti = bisect_right(trackt, t) - 1
        mode = trk[ti][1] if ti >= 0 else "unknown"
        mi = bisect_right(mt, t) - 1
        mgr = modes[mi][2] if mi >= 0 else None
        ri = bisect_right(rt, t) - 1
        fresh = ri >= 0 and t - rt[ri] <= 0.0500001
        refslow = bool(fresh and vfast[ri] <= 0.01)
        ci = bisect_right(ats, t) - 1
        ct = cts[ci] if ci >= 0 else None
        r = req.get(ct["req"]) if ct else None
        nx = ct["next"] if ct else None
        # Stop counting a wait as soon as a fresh executable is committed, even if the old trajectory is still installed for transport.
        waiting = bool(ct and (not nx or t < nx["t"]) and t >= ct["brake"])
        outstanding = bool(waiting and r and t >= r["t"])
        aweak = bool(outstanding and r["kind"] == "accepted" and r["late"])
        astr = bool(aweak and r["ownim"])
        busy = bool(outstanding and r["kind"] == "busy")
        a_u = bisect_right(us, t) - 1
        lc = bisect_right(committ, t) - 1
        last_safe = committ[lc] if lc >= 0 else -math.inf
        rejected = a_u >= 0 and us[a_u] > last_safe
        timed = bisect_right(tots, t) - 1
        timeout = timed >= 0 and tots[timed] > last_safe
        chain = bool(
            (rejected and (waiting or mode != "active_trajectory"))
            or mode == "external_vbc_hold"
        )
        safety = bool(
            (
                rejected
                and (not timeout or us[a_u] >= tots[timed])
                and (waiting or mode != "active_trajectory")
            )
            or mode == "external_vbc_hold"
        )
        repwin = next(
            (j + 1 for j, (lo, hi, _, _) in enumerate(spans) if lo <= t < hi), None
        )
        no_req = bool(
            waiting
            and ct
            and t >= ct["end"]
            and (not r or r["t"] > ct["end"])
            and mode != "active_trajectory"
        )
        active_slow = mode == "active_trajectory" and refslow
        regular = mode in REGULAR_HOLD
        nonmoving = vmeas <= 0.01
        flags = (aweak, astr, busy, safety, no_req, active_slow, regular, timeout)
        if not nonmoving:
            cat = "motion"
            detail = "measured_above_threshold"
        elif safety:
            cat = "C"
            detail = (
                "external_vbc_hold"
                if mode == "external_vbc_hold"
                else "unsafe_before_next_safe"
            )
        elif astr:
            cat = "A"
            detail = "same_smooth_plan_next_commit"
        elif busy:
            cat = "B"
            detail = r["incquality"]
        elif active_slow:
            cat = "E"
            detail = (
                "low_reference_after_prefix"
                if ct and t >= ct["brake"]
                else "low_reference_in_prefix"
            )
        elif no_req:
            cat = "D"
            detail = "completed_without_request"
        else:
            cat = "U"
            if ct is None:
                detail = "startup_before_first_tracker_accept"
            elif nx and nx["t"] <= t < nx["at"]:
                detail = "committed_in_transit"
            elif timeout and waiting and (not rejected or tots[timed] > us[a_u]):
                detail = "state_evidence_timeout_since_last_commit"
            elif aweak and not astr and repwin is not None:
                detail = "accepted_replacement_pending"
            elif aweak and not astr:
                detail = (
                    "accepted_other_successor"
                    if r["own"]
                    else "accepted_no_matching_launch"
                )
            elif waiting and r and r["kind"] == "accepted" and not r["nextin"]:
                detail = "end_of_window_after_request"
            elif outstanding and r["kind"] == "no_counter_receipt":
                detail = "tracker_requested_without_counter_receipt"
            elif mode == "active_trajectory" and fresh:
                detail = "active_reference_above_threshold"
            elif mode == "active_trajectory":
                detail = "active_reference_age_over_50ms"
            elif ct and t < ct["brake"]:
                detail = "hold_before_nominal_brake"
            elif r and t < r["t"]:
                detail = "awaiting_request"
            else:
                detail = "other_hold_or_transition"
        if nonmoving:
            agg[cat] += wt
            breakdown[(cat, detail)] += wt
            xref[(cat, mode)] += wt
            for a, test in zip(
                (
                    "A_temporal",
                    "A_strict",
                    "B_flag",
                    "C_flag",
                    "D_flag",
                    "E_flag",
                    "regular_hold",
                    "state_timeout_window",
                ),
                flags,
            ):
                if test:
                    over[a] += wt
            if active_slow and aweak:
                over["A_temporal_and_E"] += wt
            if mode == "active_trajectory":
                over["active_trajectory"] += wt
            if aweak and safety:
                over["A_temporal_and_C"] += wt
            if chain:
                over["unsafe_to_next_safe_inclusive"] += wt
            if timeout and waiting and (not rejected or tots[timed] > us[a_u]):
                over["last_verdict_state_timeout_awaiting_commit"] += wt
            if repwin is not None:
                over["replacement_pending"] += wt
            if repwin is not None and aweak and not astr:
                over["replacement_pending_and_A_temporal_other"] += wt
            if aweak and r["own"] is None:
                over["accepted_no_matching_launch"] += wt
            if cat == "A" and active_slow:
                over["A_strict_primary_and_E"] += wt
            if aweak and regular:
                over["A_temporal_and_regular_hold"] += wt
            if astr and regular:
                over["A_strict_and_regular_hold"] += wt
        if cat != lastcat and nonmoving:
            ep[cat] += 1
        lastcat = cat
        flags_dict = dict(
            A_temporal=int(aweak),
            A_strict=int(astr),
            B_busy=int(busy),
            C_gate=int(safety),
            D_no_request=int(no_req),
            E_active_low_ref=int(active_slow),
            state_evidence_timeout=int(timeout),
            replacement_window=repwin,
            unsafe_to_next_safe=int(chain),
        )
        kstate = (
            cat,
            detail,
            ct["seq"] if ct else None,
            r["id"] if r else None,
            mode,
            mgr,
            tuple(flags_dict.values()),
            unsafe[a_u][1] if rejected else None,
        )
        if not states or states[-1][0] != kstate:
            states.append(
                [kstate, edges[k], edges[k + 1], redges[k], redges[k + 1], flags_dict]
            )
        else:
            states[-1][2] = edges[k + 1]
            states[-1][4] = redges[k + 1]
        for s in range(int(edges[k]), min(len(each_sec), math.ceil(edges[k + 1]))):
            span = min(edges[k + 1], s + 1) - max(edges[k], s)
            if span <= 0:
                continue
            es = each_sec[s]
            es["near_static_s" if nonmoving else "moving_s"] += span
            if nonmoving:
                es[cat] += span
                if aweak:
                    es["A_temporal_s"] += span
                if active_slow:
                    es["active_low_ref_s"] += span
                if regular:
                    es["regular_hold_s"] += span
    for st, a, b, ar, br, fd in states:
        cat, detail, seq, rid, mode, mgr, _, unsafe_tx = st
        if cat == "motion":
            continue
        out["episodes"].append(
            dict(
                scene=n,
                wall_from_s=a,
                wall_to_s=b,
                seconds=b - a,
                ros_from_s=ar,
                ros_to_s=br,
                category=cat,
                detail=detail,
                track_seq=seq,
                req=rid,
                tracker_source=mode,
                manager_reason=mgr,
                latest_unsafe_tx=unsafe_tx,
                **fd,
            )
        )
    out["per_second"] = each_sec
    if "near_still_s" in d["info"]:
        assert abs(sum(agg.values()) - d["info"]["near_still_s"]) < 0.0001
    if "near_still_controller_hold_s" in d["info"]:
        assert (
            abs(over["regular_hold"] - d["info"]["near_still_controller_hold_s"])
            < 0.0001
        )
    assert abs(sum(row["near_static_s"] for row in each_sec) - sum(agg.values())) < 1e-8
    for k in LABELS:
        assert abs(sum(row[k] for row in each_sec) - agg[k]) < 1e-8
        assert (
            abs(
                sum(row["seconds"] for row in out["episodes"] if row["category"] == k)
                - agg[k]
            )
            < 1e-8
        )
    summary["near_static_s"] = sum(agg.values())
    summary["by_category"] = {
        k: {
            "wall_s": agg[k],
            "episodes": ep[k],
            "trajectories": len(
                {
                    ro["track_seq"]
                    for ro in out["episodes"]
                    if ro["category"] == k and ro["track_seq"] is not None
                }
            ),
        }
        for k in LABELS
    }
    summary["overlap_seconds"] = dict(over)
    summary["subcategories_s"] = {" ".join(k): v for k, v in breakdown.items()}
    summary["tracker_by_category_s"] = {" ".join(k): v for k, v in xref.items()}
    rs = out["requests"]
    ac = [r for r in rs if r["disposition"] == "accepted"]
    bz = [r for r in rs if r["disposition"] == "busy"]
    cr = out["trajectories"]
    withnext = [r for r in ac if r["next_in_window"]]
    strict = [r for r in ac if r["own_is_next"] and r["next_in_window"]]
    same = [r for r in ac if r["req_to_own_wall_s"] is not None]
    late = [r for r in withnext if r["next_after_brake"]]
    strictlate = [r for r in strict if r["next_after_brake"]]

    def cnt(rr, key):
        return dict(C(str(r.get(key)) for r in rr))

    def pa(rr, key):
        return pct([r.get(key) for r in rr])

    summary["request_counts"] = {
        "all": len(rs),
        "accepted": len(ac),
        "busy": len(bz),
        "without_counter_receipt": sum(
            r["disposition"] == "no_counter_receipt" for r in rs
        ),
        "ambiguous_counter_receipt": sum(
            r["disposition"] == "ambiguous_counter_receipt" for r in rs
        ),
        "own_launch": sum(r["own_plan"] is not None for r in ac),
        "own_result": cnt([r for r in ac if r["own_plan"] is not None], "own_result"),
        "own_committed_in_window": len(same),
        "own_is_next_in_window": len(strict),
        "accepted_with_next_in_window": len(withnext),
        "late_vs_brake_any_next": len(late),
        "late_vs_brake_own_next": len(strictlate),
        "late_vs_end_any_next": sum(r["next_after_end"] for r in withnext),
        "late_vs_end_own_next": sum(r["next_after_end"] for r in strict),
        "requested_at_or_after_brake": sum(
            r["lead_to_brake_ros_s"] <= 1e-7 for r in ac
        ),
        "all_requested_at_or_after_brake": sum(
            r["lead_to_brake_ros_s"] <= 1e-7 for r in rs
        ),
    }
    summary["latency"] = {}
    for code, rr, key in [
        ("accepted_any_next", withnext, "req_to_next"),
        ("accepted_any_next_late", late, "req_to_next"),
        ("own_committed", same, "req_to_own"),
        ("own_immediate", strict, "req_to_own"),
        ("own_immediate_late", strictlate, "req_to_own"),
    ]:
        summary["latency"][code] = {
            unit: pa(rr, key + "_" + unit + "_s") for unit in ("wall", "ros")
        }
    summary["latency"]["accepted_with_next_preissued_count"] = sum(
        (r["signed_next_minus_req_ros_s"] or 0) < -1e-7 for r in withnext
    )
    summary["latency"]["accepted_with_next_same_tick_count"] = sum(
        abs(r["signed_next_minus_req_ros_s"]) <= 1e-7 for r in withnext
    )
    summary["lead_to_brake_accepted_ros_s"] = pa(ac, "lead_to_brake_ros_s")
    summary["remaining_accepted_ros_s"] = pa(ac, "remaining_s")
    summary["strict_own_components_wall_s"] = {}
    for k, a, b in [
        ("request_to_plan", "req", "own_start"),
        ("plan_to_raw", "own_start", "own_finish"),
        ("raw_to_release", "own_finish", "own_commit"),
    ]:
        summary["strict_own_components_wall_s"][k] = pct(
            [lag(r[a + "_wall_s"], r[b + "_wall_s"]) for r in same]
        )
    summary["replacement"] = {
        "windows": len(out["replacement_windows"]),
        "outcomes": dict(
            C(
                ev["reason"]
                for ev in out["replacement_events"]
                if ev["event"] == "qp_replacement_owner_released"
            )
        ),
    }
    for row in out["replacement_windows"]:
        row["near_static_s"] = sum(
            e["seconds"]
            for e in out["episodes"]
            if e["replacement_window"] == row["window"]
        )
    summary["r1"] = {
        "calls": len(r1),
        "own_commit_intervals_overlapped": sum(
            (r["r1_overlap_to_own_wall_s"] or 0) > 1e-7 for r in same
        ),
        "own_commit_intervals": len(same),
    }
    summary["busy"] = {}
    for qual in ("inside_running_interval", "counter_snapshot_only", "unresolved"):
        subset = [r for r in bz if r["inc_evidence"] == qual]
        summary["busy"][qual] = {
            "n": len(subset),
            "reason": cnt(subset, "inc_reason"),
            "outcome": cnt(subset, "inc_result"),
            "inc_is_next": sum(bool(r["inc_is_next"]) for r in subset),
        }
    summary["audit"] = dict(
        C(
            r["result"] + " " + str(r["gate"])
            for r in out["candidates"]
            if r["outcome_in_window"]
        )
    )
    summary["handoff"] = {
        "track_count": len(cr),
        "req_none": sum(r["req"] is None for r in cr),
        "actual_prefix_seen": sum(r["prefix_reached_in_tracker"] for r in cr),
        "preempted_before_brake": sum(
            bool(r["next_replaced_before_brake"]) for r in cr
        ),
        "rebase_applied": sum(bool(r["handoff_rebase_applied"]) for r in cr),
        "rebase_clamped": sum(bool(r["handoff_rebase_clamped"]) for r in cr),
        "nonzero_rebase_gt_1e-6": sum(r["handoff_rebase_shift_inf"] > 1e-6 for r in cr),
        "rebase_shift_rad": pa(cr, "handoff_rebase_shift_inf"),
        "max_rebase_shift_rad": max((r["handoff_rebase_shift_inf"] for r in cr), default=None),
        "precommit_suffix_shift_nonzero": sum(
            abs(r["precommit_suffix_start_shift_inf"] or 0) > 1e-6 for r in cr
        ),
        "prediction": sum(bool(r["handoff_start_prediction"]) for r in cr),
        "rebuilds": sum(int(r["handoff_rebuilds"] or 0) for r in cr),
        "velocity_step_rad_s": pa(cr, "old_to_new_start_velocity_inf_rad_s"),
        "zero_reference_entire_prefix": sum(
            r["prefix_velocity_peak_inf_rad_s"] <= 0.01 for r in cr
        ),
        "mismatch_commit_rad": pa(cr, "commit_start_measured_mismatch_inf"),
    }
    return summary, out
