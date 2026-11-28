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
from audit_original_window_time import (
    clock_anchors,
    joint_samples,
    REGULAR_HOLD as REGULAR_HOLD,
)

C = collections.Counter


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


def rd(p):
    return json.loads(p.read_text())


def load(name):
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
    reqp = re.compile(
        r"smooth look-ahead replan requested execution_stamp_ns=(\d+) phase_s=([\d.]+) remaining_s=([\d.]+) count=(\d+)"
    )
    accp = re.compile(
        r"accepted committed trajectory seq=(\d+) execution_stamp_ns=(\d+) duration=([\d.]+)"
    )
    dual = re.compile(r"\[([\d.]+),\s*([\d.]+)\]:")
    req = {}
    acc = {}
    for line in [
        *log.splitlines(),
        *(p / "low_level_tracker.log").read_text().splitlines(),
    ]:
        rr = reqp.search(line)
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
            seq, st, tot = aa.groups()
            acc[int(st)] = dict(seq=int(seq), t=rt, w=w, dur=float(tot))
    local = list(rows(p, "local_planner_summary"))
    counters = (0, 0)
    ordinal = 0
    ok_order = []
    pubs = []
    for t, d in local:
        ii = int(d["plan_seq"])
        ev = d["event"]
        cs = (
            int(d["smooth_handoff_replan_count"]),
            int(d["smooth_handoff_replan_suppressed_busy_count"]),
        )
        dif = [c - old for c, old in zip(cs, counters)]
        assert min(dif) >= 0 and not all(dif)
        for kk, ds in zip(("accepted", "busy"), dif):
            for _ in range(ds):
                ordinal += 1
                r = req[ordinal]
                r.update(kind=kk, seen=t, seenplan=ii, seenevent=ev)
                if kk == "accepted":
                    ok_order.append(ordinal)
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
        if ev == "candidate_published":
            pubs.append((t, ii))
            pl["native_ms"] = number(d, "total_plan_ms")
    for i in sorted(list(req)):
        if i > ordinal and req[i]["t"] > end and req[i]["t"] >= local[-1][0]:
            del req[
                i
            ]  # Tracker kept publishing after the recorder's final planner counter.
    assert ordinal == len(req)
    rawsorted = sorted(raw)
    assert len(pubs) == len(rawsorted)
    for (t, ii), st in zip(pubs, rawsorted):
        assert sum(abs(k * 1e-9 - t) <= 0.040001 for k in rawsorted) == 1
        assert sum(abs(k - st * 1e-9) <= 0.040001 for k, _ in pubs) == 1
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
            r = req[ok_order[pl["ok"] - 1]]
            if (
                r["kind"] != "accepted"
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
    assert set(candidate_by_raw) == set(raw)
    for pl in ordered:
        if pl["raw"] is None:
            continue
        c = candidate_by_raw[pl["raw"]]
        pl["cand"] = c
        c["plan"] = pl["id"]
        if c["result"] == "no_terminal" and any(
            st == "cancelled" for _, st in c["events"]
        ):
            c["result"] = "cancelled"
    commits = []
    for c in candidate_by_tx.values():
        st = c["st"]
        if st is None:
            continue
        assert st in acc and st in commitdata
        a = acc[st]
        v = c["v"]
        m = commitdata[st]
        pre = (
            number(v, "cycle_recovery_prefix_s")
            if v["verification_view"] == "repair_prefix_brake_hold"
            else number(v, "task_execution_prefix_s")
        )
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
    for _, rec in rows(p, "tracker_summary"):
        if rec.get("source") != "active_trajectory":
            continue
        phase = float(rec["phase_s"])
        tick = parse_ns(rec, "sample_ros_ns")
        phase_samples[int(rec["execution_stamp_ns"])].append((tick, phase))
    for ct in commits:
        samples = sorted(phase_samples[ct["st"]])
        assert samples
        ct["tracker_log_t"] = ct["at"]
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
    assert set(byst) == set(acc) and set(byst) == set(commitdata)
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
