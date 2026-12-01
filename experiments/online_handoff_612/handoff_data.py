"""Reconstruct 611-style trajectory, candidate, request and ROS/wall timelines."""

import os, sys, json, re, csv, math, collections
from pathlib import Path
from zipfile import ZipFile
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("CARE_612_WORKSPACE", Path.cwd())).resolve()
TMP = Path(os.environ["CARE_612_ANALYSIS_TMP"])
sys.path.insert(
    0,
    str(
        ROOT
        / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
    ),
)

C = collections.Counter

REPLAN_REQUEST = re.compile(
        r"smooth look-ahead replan requested execution_stamp_ns=(\d+) phase_s=([\d.]+) remaining_s=([\d.]+) count=(\d+)(?=\s|$|\x1b\[[0-9;]*m(?:\s|$))"
    )


def fields(s):
    return dict(w.split("=", 1) for w in s.split() if "=" in w)


def rows(p, k):
    with (p / (k + ".csv")).open() as f:
        for line in f:
            if line[0].isdigit():
                t, s = line.rstrip().split(",", 1)
                yield int(t) * 1e-9, fields(s)


def paths(p, k):
    data = {}
    with (p / (k + ".csv")).open() as f:
        for row in csv.reader(l for l in f if l[0].isdigit()):
            m = np.asarray(row[11:], float).reshape(-1, 22)
            stamp = int(row[2])
            assert stamp not in data
            data[stamp] = m
    return data


def parse_ns(r, k):
    return int(r.get(k, 0)) * 1e-9


def number(r, k, default=None):
    try:
        x = float(r[k])
        return x if math.isfinite(x) else default
    except (ValueError, KeyError):
        return default


def execution_prefix(verdict):
    view=verdict.get('verification_view')
    if view=='repair_prefix_brake_hold':return number(verdict,'cycle_recovery_prefix_s')
    if view=='probe_prefix_brake_hold':return number(verdict,'probe_effective_prefix_s')
    return number(verdict,'task_execution_prefix_s')


def tracker_duration(line, start, seq, previous):
    """A shutdown line can interrupt stdout in the middle of a decimal."""
    value = re.match(r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+s\b", line[start:])
    if value:
        seconds = float(value[1])
        if previous and (previous["seq"] != seq or previous["dur"] != seconds):
            raise ValueError("Tracker receipts disagree on the same signed execution")
        return seconds
    return previous["dur"] if previous and previous["seq"] == seq else None


def classify_unaccepted(signed,accepted,tracker_stamps,requests,stop_refusals):
    missing=set(signed)-set(accepted)
    if not missing:return {}
    if missing & (set(tracker_stamps)|{r["st"] for r in requests.values()}):
        raise ValueError("Missing receive receipt despite native tracker ownership")
    ordered=sorted(signed)
    evidence={}
    for stamp in missing:
        i=ordered.index(stamp)
        end=ordered[i+1] if i+1<len(ordered) else stamp+100000001
        # The tracker logs the previously stopping owner. Associate only one
        # native refusal before the next signed header, with the same prior owner.
        proof=[(t,owner) for t,owner in stop_refusals if stamp<=t<end and
               t-stamp<=100000000 and i and owner==ordered[i-1] and owner in tracker_stamps]
        if len(proof)!=1:raise ValueError(f"No unique tracker refusal for signed execution {stamp}")
        t,owner=proof[0]
        evidence[stamp]=dict(reason="refused_during_verified_braking",refusal_ros_ns=t,stopping_execution_ns=owner)
    return evidence


def match_raw_headers(publications, headers):
    """Match ordered single-publisher streams, rejecting loss, reordering and ambiguous neighbors."""
    stamps = sorted(headers)
    times = [t for t, _ in publications]
    raw_times = [st * 1e-9 for st in stamps]
    if len(times) != len(stamps) or any(t >= u for t, u in zip(times, times[1:])):
        raise ValueError(
            "Raw headers and planner publication receipts do not form ordered pairs"
        )
    for i, (receipt, stamp) in enumerate(zip(times, raw_times)):
        delta = abs(receipt - stamp)
        for neighbor in (i - 1, i + 1):
            if 0 <= neighbor < len(times) and (
                abs(receipt - raw_times[neighbor]) <= delta
                or abs(times[neighbor] - stamp) <= delta
            ):
                raise ValueError(
                    "Ambiguous raw header for planner publication %s"
                    % (publications[i],)
                )
    return [(plan, st) for (_, plan), st in zip(publications, stamps)]


def transmitted_publications(publications, headers, native_log):
    """The planner may finish a candidate, then inhibit the actual ROS publish."""
    refusals = {}
    for stamp, plan in re.findall(
        r"\[MONITOR_REFUSAL\] action=raw_not_resubmitted raw_candidate_stamp_ns=(\d+) plan=(\d+)(?=\s|$)",
        native_log,
    ):
        stamp, plan = int(stamp), int(plan)
        if stamp in headers:
            raise ValueError("Refused raw candidate was observed on the real wire")
        if plan in refusals and refusals[plan] != stamp:
            raise ValueError("Multiple raw refusals for the same plan")
        refusals[plan] = stamp
    for plan in refusals:
        if sum(i == plan for _, i in publications) > 1:
            raise ValueError("Ambiguous publication/refusal for one plan")
    return [(t, i) for t, i in publications if i not in refusals], refusals


def finish_request_counters(requests, counted, last_snapshot, window_end):
    """Keep in-window requests with no subsequent counter, without inferring a disposition."""
    if set(requests) != set(range(1, len(requests) + 1)) or counted > len(requests):
        raise ValueError("Tracker request counts are incomplete")
    for i in range(counted + 1, len(requests) + 1):
        request = requests[i]
        if request["t"] < last_snapshot:
            raise ValueError(
                "Missing planner disposition before the final counter receipt"
            )
        if request["t"] > window_end:
            del requests[i]
        else:
            request.update(
                kind="no_counter_receipt", seen=None, seenplan=None, seenevent=None
            )


def counter_dispositions(headers, new_accepted, new_busy, busy_execution_stamps, new_suppressed=0):
    if len(headers) != new_accepted + new_busy + new_suppressed or min(new_accepted, new_busy, new_suppressed) < 0:
        raise ValueError("Invalid request counter transition")
    if new_suppressed:
        # The third native counter also covers NORMAL reference refreshes,
        # without entering PROBE. Do not shift every subsequent request ID.
        # A mixed snapshot does not identify which request was suppressed.
        return (["suppressed"]*len(headers) if not new_accepted and not new_busy
                else ["ambiguous_counter_receipt"]*len(headers))
    if not new_busy or not new_accepted:
        return ["busy" if new_busy else "accepted"] * len(headers)
    choices = [
        "busy" if header in busy_execution_stamps else "accepted" for header in headers
    ]
    if choices.count("busy") != new_busy:
        return ["ambiguous_counter_receipt"] * len(headers)
    return choices


def rd(p):
    return json.loads(p.read_text())


def load(name):
    from audit_original_window_time import clock_anchors, joint_samples

    p = TMP / name
    info = rd(p / "input.json")
    stat = rd(p / "goal_stop_status.json")
    b = stat["benchmark_window"]
    start, end, sm, em = [
        b[k]
        for k in ["start_ros_s", "end_ros_s", "start_monotonic_s", "end_monotonic_s"]
    ]
    dur = em - sm
    inwin = lambda t: t is not None and start - 1e-7 <= t <= end + 1e-7
    trace = sorted(
        (
            e
            for e in map(json.loads, (ROOT / info["trace"]).read_text().splitlines())
            if sm <= e["monotonic_s"] <= em and start <= e["ros_s"] <= end
        ),
        key=lambda e: e["monotonic_s"],
    )
    with ZipFile(info["archive"]) as z:
        anchors, _ = clock_anchors(z, trace, b)
        joints = joint_samples(z)
    xs, once = np.unique(anchors[:, 1], return_index=True)

    def wall(t):
        if not inwin(t):
            return None
        return float(np.interp(t - start, xs, anchors[once, 0]))

    wallscale = dur / (b["end_wall_unix_s"] - b["start_wall_unix_s"])

    def directw(epoch):
        return (epoch - b["start_wall_unix_s"]) * wallscale

    edges = np.linspace(0, dur, 1 + int(np.ceil(dur / 0.01)))
    redges = start + np.interp(edges, anchors[:, 0], anchors[:, 1])
    times = (redges[1:] + redges[:-1]) / 2
    speed = np.max(
        [np.abs(np.interp(times, joints[:, 0], joints[:, j])) for j in range(8, 15)],
        axis=0,
    )
    tracker = sorted(
        (parse_ns(d, "sample_ros_ns"), d["source"], d["execution_stamp_ns"])
        for _, d in rows(p, "tracker_summary")
    )
    lastref = []
    with (p / "low_level_reference_state.csv").open() as f:
        for r in csv.DictReader(
            l for l in f if l[0].isdigit() or l.startswith("%time")
        ):
            lastref.append(
                [
                    int(r["field.header.stamp"]) * 1e-9,
                    *[float(r["field.velocity" + str(i)]) for i in range(7)],
                ]
            )
    lastref = np.array(sorted(lastref, key=lambda x: x[0]))
    regime = sorted(
        (t, d.get("state"), d.get("reason")) for t, d in rows(p, "regime_summary")
    )
    raw = paths(p, "raw_candidate_trajectory")
    commitdata = paths(p, "committed_trajectory")
    log = (p / "ros_filtered.log").read_text()
    busy_stamps = {
        int(m[1])
        for m in re.finditer(r"\[SMOOTH_BUSY\][^\n]*? execution_stamp_ns=(\d+)", log)
    }
    startp = re.compile(
        r"^([.\d]+) \[LocalSparseSCPPlanner\] plan (\d+) started reason=(\w+) repair=(\d) probe=(\d)",
        re.M,
    )
    plans = {
        int(i): dict(
            id=int(i),
            start=float(t),
            reason=r,
            repair=int(m),
            probe=int(pr),
            snap=[],
            raw=None,
            finish=None,
            finish_kind="absent",
            cand=None,
            request=None,
        )
        for t, i, r, m, pr in startp.findall(log)
    }
    accp = re.compile(
        r"accepted committed trajectory seq=(\d+) execution_stamp_ns=(\d+) duration="
    )
    dual = re.compile(r"\[([\d.]+),\s*([\d.]+)\]:")
    req = {}
    acc = {}
    for line in [
        *log.splitlines(),
        *(p / "low_level_tracker.log").read_text().splitlines(),
    ]:
        rr = REPLAN_REQUEST.search(line)
        aa = accp.search(line)
        if not (rr or aa):
            continue
        dualm = dual.search(line)
        if dualm:
            rt = float(dualm[2])
            w = directw(float(dualm[1]))
        else:
            # A truncated/interleaved stdout prefix cannot supply a clock. The independent rosout
            # subscription supplies the same keyed event with an intact ROS timestamp.
            if not re.fullmatch(r"[0-9]+\.[0-9]+", line.split()[0]):
                continue
            rt = float(line.split()[0])
            w = wall(rt)
        if rr:
            st, ph, rem, ii = rr.groups()
            i = int(ii)
            if i in req and req[i]["st"] != int(st):
                # The independent rosout record is read first. A split stdout
                # write can turn count=37 into a syntactically valid count=3.
                if dualm:
                    continue
                raise ValueError("Conflicting native replan identities for the same counter")
            req[i] = dict(
                id=i,
                st=int(st),
                t=rt,
                w=w,
                phase=float(ph),
                rem=float(rem),
                kind=None,
                own=None,
                inc=None,
                incquality=None,
            )
        if aa:
            seq, st = map(int, aa.groups())
            duration = tracker_duration(line, aa.end(), seq, acc.get(st))
            if duration is not None:
                acc[st] = dict(seq=seq, t=rt, w=w, dur=duration)
    local = list(rows(p, "local_planner_summary"))
    counters = (0, 0, 0)
    ordinal = 0
    ok_order = []
    pubs = []
    for t, d in local:
        ii = int(d["plan_seq"])
        ev = d["event"]
        cs = (
            int(d["smooth_handoff_replan_count"]),
            int(d["smooth_handoff_replan_suppressed_busy_count"]),
            int(d.get("smooth_handoff_replan_suppressed_probe_count",0)),
        )
        dif = [c - old for c, old in zip(cs, counters)]
        ids = range(ordinal + 1, ordinal + sum(dif) + 1)
        dispositions = counter_dispositions(
            [req[i]["st"] for i in ids], *dif[:2], busy_stamps, new_suppressed=dif[2]
        )
        for i, kind in zip(ids, dispositions):
            req[i].update(kind=kind, seen=t, seenplan=ii, seenevent=ev)
            if kind == "accepted":
                ok_order.append(i)
        if "ambiguous_counter_receipt" in dispositions:
            ok_order.extend([None] * dif[0])
        ordinal += sum(dif)
        counters = cs
        if ii not in plans:
            continue
        pl = plans[ii]
        pl["snap"].append((t, ev, int(d["running"])))
        if ev == "plan_started":
            pl.update(ok=cs[0], start_rec=t, counter_source="plan_started")
        elif "ok" not in pl and abs(t - pl["start"]) < 1e-7:
            # A plan can be invalidated between its start log and its summary. The native
            # sequence and the identical ROS tick still identify its first work snapshot.
            pl.update(ok=cs[0], start_rec=t, counter_source="same_plan_same_tick")
        if ev in (
            "candidate_published",
            "geometric_restore_candidate_published",
            "fixed_start_recovery_candidate_published",
        ):
            pubs.append((t, ii))
            pl["native_ms"] = number(d, "total_plan_ms")
    finish_request_counters(req, ordinal, local[-1][0], end)
    pubs, refusals = transmitted_publications(pubs, raw, log)
    for ii, stamp in refusals.items():
        if ii in plans:
            plans[ii].update(finish=stamp * 1e-9, finish_kind="raw_not_resubmitted",
                             refused_raw_header_ns=stamp)
    for ii, st in match_raw_headers(pubs, raw):
        plans[ii].update(raw=st, finish=st * 1e-9, finish_kind="raw_header")
    ordered = sorted(plans.values(), key=lambda a: a["start"])
    for idx, pl in enumerate(ordered):
        if pl["finish"] is None:
            for t, ev, run in pl["snap"]:
                if not run and t >= pl["start"] - 0.02:
                    pl.update(
                        finish=max(t, pl["start"]),
                        finish_kind="reported_inactive:" + ev,
                    )
                    break
        if pl["reason"].startswith("smooth_handoff_"):
            if not pl.get("ok"):
                continue
            r = req.get(ok_order[pl["ok"] - 1])
            if (
                r is None
                or r["kind"] != "accepted"
                or r["own"] is not None
                or r["t"] > pl["start"] + 0.023
            ):
                continue
            if idx and r["t"] < ordered[idx - 1]["start"] - 0.023:
                continue
            pl["request"] = r["id"]
            r["own"] = pl["id"]
    candidate_by_raw = {}
    candidate_by_tx = {}
    vouts = {}
    for t, d in rows(p, "verification_outcome"):
        key = (d["transfer_session"], int(d["transfer_sequence"]))
        assert key not in vouts
        vouts[key] = (t, d)
    for t, d in rows(p, "candidate_admission_status"):
        if "admission_stage" not in d:
            continue
        key = (d["session"], int(d["sequence"]))
        rawst = int(d["raw_candidate_stamp_ns"])
        c = candidate_by_tx.setdefault(
            key,
            dict(
                tx=key[1],
                session=key[0],
                raw=rawst,
                st=None,
                plan=None,
                result="no_terminal",
                gate=None,
                ver=None,
                term=None,
                events=[],
                v={},
            ),
        )
        assert c["raw"] == rawst
        c["events"].append((t, d["admission_stage"]))
        if key in vouts and not c["v"]:
            vt, v = vouts[key]
            st = int(v.get("execution_stamp_ns", 0))
            c.update(
                v=v,
                st=st if v["committed"] == "1" else None,
                result=v["result"],
                gate=v["safety_gate"],
                term=vt,
                ver=st * 1e-9 if v["committed"] == "1" else vt,
            )
        if d["admission_stage"] == "terminal":
            c["admission_terminal"] = t
        if rawst in candidate_by_raw:
            assert candidate_by_raw[rawst] is c
        candidate_by_raw[rawst] = c
    assert set(vouts) <= set(candidate_by_tx)
    if not set(candidate_by_raw) <= set(raw):
        raise ValueError("Admission receipt references a missing raw candidate")
    for pl in ordered:
        if pl["raw"] is None:
            continue
        c = candidate_by_raw.get(pl["raw"])
        if c is None:
            # The raw publisher can produce a candidate that never enters the
            # admission transfer. Keep the actual header and omit any verdict.
            continue
        pl["cand"] = c
        c["plan"] = pl["id"]
        if c["result"] == "no_terminal" and any(
            st == "cancelled" for _, st in c["events"]
        ):
            c["result"] = "cancelled"
    tracker_stamps={int(r["execution_stamp_ns"]) for _,r in rows(p,"tracker_summary")}
    stop_refusals=[(round(float(timestr)*1e9),int(owner)) for timestr,owner in re.findall(
        r",\s*([\d.]+)\]: Reject new execution while stopping token=(\d+)",(p/"low_level_tracker.log").read_text())]
    unaccepted=classify_unaccepted(commitdata,acc,tracker_stamps,req,stop_refusals)
    commits = []
    for c in candidate_by_tx.values():
        st = c["st"]
        if st is None:
            continue
        assert st in commitdata
        if st in unaccepted:
            c["tracker_received"]=False
            continue
        assert st in acc
        a = acc[st]
        v = c["v"]
        m = commitdata[st]
        pre = execution_prefix(v)
        assert pre is not None and abs(m[-1, 21] * 1e-9 - a["dur"]) < 1e-6
        ct = dict(
            st=st,
            t=st * 1e-9,
            at=a["t"],
            aw=a["w"],
            seq=a["seq"],
            dur=a["dur"],
            prefix=pre,
            brake=a["t"] + pre,
            end=a["t"] + a["dur"],
            c=c,
            req=None,
            next=None,
        )
        assert pre > 0 and pre <= a["dur"]
        ct["pfx_span"] = float(np.max(np.ptp(m[m[:, 21] <= pre * 1e9 + 1, :7], axis=0)))
        ct["v0"] = float(np.max(np.abs(m[0, 7:14])))
        ct["vpeak"] = float(np.max(np.abs(m[m[:, 21] <= pre * 1e9 + 1, 7:14])))
        commits.append(ct)
    phase_samples = collections.defaultdict(list)
    stopped_samples = collections.defaultdict(list)
    for _, rec in rows(p, "tracker_summary"):
        if rec.get("execution_aborted")=="1" and rec.get("execution_state") in ("STOPPING","STOPPED_HOLD") and rec.get("stop_execution_stamp_ns")==rec.get("execution_stamp_ns"):
            stopped_samples[int(rec["execution_stamp_ns"])].append((parse_ns(rec,"sample_ros_ns"),float(rec["phase_s"])))
        if rec.get("source") != "active_trajectory":
            continue
        phase = float(rec["phase_s"])
        tick = parse_ns(rec, "sample_ros_ns")
        phase_samples[int(rec["execution_stamp_ns"])].append((tick, phase))
    for ct in commits:
        samples = sorted(phase_samples[ct["st"]])
        ct["tracker_log_t"] = ct["at"]
        if not samples:
            # E1 can stop an accepted trajectory before the first active reference
            # is emitted. Use the measured stop sample and label that clock bound.
            stops=sorted(stopped_samples[ct["st"]])
            if not stops:raise ValueError(f"No active or aborted native sample for {ct['st']}")
            first,phase=stops[0]
            ct["at"]=round(first-phase,9)
            ct["brake"]=first
            ct["end"]=first
            ct["pause"]=None
            ct["stopped_before_active_sample"]=True
            continue
        ct["at"] = round(samples[0][0] - samples[0][1], 9)
        # The phase clock can pause during a VBC hold. Use the local epoch at the first observed prefix crossing, or the last recorded phase if superseded earlier.
        t, ph = next(
            ((t, ph) for t, ph in samples if ph + 1e-8 >= ct["prefix"]), samples[-1]
        )
        ct["brake"] = round(t - ph + ct["prefix"], 9)
        ct["end"] = round(samples[-1][0] - samples[-1][1] + ct["dur"], 9)
        ct["pause"] = round(samples[-1][0] - samples[-1][1] - ct["at"], 9)
    commits.sort(key=lambda ct: ct["at"])
    byst = {ct["st"]: ct for ct in commits}
    assert set(byst)==set(acc) and (set(byst)|set(unaccepted))==set(commitdata)
    for i, ct in enumerate(commits):
        if i + 1 < len(commits):
            ct["next"] = commits[i + 1]
    for r in req.values():
        ct = byst[r["st"]]
        assert ct["req"] is None
        ct["req"] = r["id"]
        if r["kind"] != "busy":
            continue
        running = [
            pl
            for pl in ordered
            if pl["start"] <= r["t"] + 1e-8
            and pl["finish"] is not None
            and pl["finish"] >= r["t"] - 1e-8
        ]
        # If the request-time sample is inside a started attempt without a recorded end, use its remaining running samples only.
        running += [
            pl
            for pl in ordered
            if pl["finish"] is None
            and pl["start"] <= r["t"]
            and any(t >= r["t"] and n == 1 for t, _, n in pl["snap"])
            and pl not in running
        ]
        if len(running) == 1:
            r.update(inc=running[0]["id"], incquality="inside_running_interval")
        else:
            recently = [
                pl
                for pl in ordered
                if pl["id"] == r["seenplan"] and pl["start"] <= r["seen"] + 0.025
            ]
            if recently:
                r.update(inc=recently[0]["id"], incquality="counter_snapshot_only")
            else:
                r["incquality"] = "unresolved"
    return locals()
