"""Replay the demand deadline against real case014 signed owners, feedback and measured FK."""

import argparse
import csv
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation
from audit_mount_envelope import open_bag
from c1_hold_timeline import (
    FRESH,
    STEP,
    Stream,
    fields,
    historical_solves,
    load_messages,
    read,
)
from historical_liveness import (
    Clock,
    native_grants,
    native_planner_evidence,
    work_by_sequence,
    intersection,
    union,
)
from compute_fixed_mount_mask import RobotGeometry
from slow_motion_attribution import rows

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / "src/egocentric_arm_planner/scripts"))
from request_invariant import RequestDeadline, Successors, actuator_ready, qualify


def moving_end(m):
    if len(m.points) < 2:
        return 0.0
    q = np.array([r.positions for r in m.points])
    v = np.array(
        [r.velocities if len(r.velocities) == 7 else [0.0] * 7 for r in m.points]
    )
    sel = np.flatnonzero(
        np.any(abs(np.diff(q, axis=0)) > 1e-10, axis=1)
        | np.any(np.maximum(abs(v[:-1]), abs(v[1:])) > 1e-9, axis=1)
    )
    return m.points[sel[-1] + 1].time_from_start.to_sec() if len(sel) else 0.0


def replay(root, stage, tag, dest):
    sys.path.insert(0, str(root / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"))
    case = stage / "window_inputs" / tag
    if not case.is_dir():
        case = root / ".runtime_tmp" / tag
    rt = case / "baseline/fixed/runtime"
    live = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    (archive,) = rt.glob("*live_" + tag + ".zip")
    receipt = read(case / "baseline/runs" / (tag + ".json"))
    win = receipt["result"]["benchmark_window"]
    lo, hi = int(win["start_ros_ns"]), int(win["end_ros_ns"])
    model = live / "src/arm_description/urdf/Arm.urdf"
    geo = RobotGeometry(model)
    with ZipFile(archive) as z:
        target = []
        for r in rows(z, "ee_target_pose"):
            if r["field.header.frame_id"] != "base_link":
                continue
            p = np.array([float(r["field.pose.position." + c]) for c in "xyz"])
            ori = Rotation.from_quat(
                [float(r["field.pose.orientation." + c]) for c in "xyzw"]
            ).as_matrix()
            target.append((int(r["field.header.stamp"]), (p, ori)))
        ctrl = Stream(
            (
                int(r["field.header.stamp"]),
                (
                    int(r["field.header.stamp"]),
                    int(r["field.mode"]),
                    int(r["field.clock_fault"]),
                ),
            )
            for r in rows(z, "actuator_watchdog_state")
        )
        joints = {}
        for row in rows(z, "joint_states"):
            ids = {row["field.name%d" % j]: j for j in range(7)}
            joints[int(row["field.header.stamp"])] = [
                float(row["field.position%d" % ids[k]]) for k in geo.joints
            ]
        jt = sorted(joints)
        poses = np.vstack(
            [
                geo.poses(["EE_link"], np.array([joints[i] for i in jt[j : j + 1000]]))[
                    "EE_link"
                ]
                for j in range(0, len(jt), 1000)
            ]
        )
        transforms = Stream(zip(jt, poses))
        goals = Stream(target)
        trackers = load_messages(z, "tracker_summary")
        tracker = Stream((int(r.get("sample_ros_ns", t)), r) for t, r in trackers)
        stages = load_messages(z, "candidate_admission_status")
        verdicts = load_messages(z, "verification_outcome")
        local = load_messages(z, "local_planner_summary")
        positives = historical_solves(local)
        projection = rt / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
        if not projection.exists():
            projection = live / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
        with projection.open() as fh:
            clk = Clock(z, map(json.loads, fh), win, [])
        old_score = read(stage / "window_scores" / (tag + ".json"))
        native_requested, repl, refused, ids, _ = native_planner_evidence(
            case, clk, old_score
        )
        native_local = [(n * 1e-9, row) for n, row in local]
        native_active, native_idle = work_by_sequence(native_local, clk, ids)
        native_reservations = native_grants(z, native_local, clk)
        no_work = union(
            repl
            + [(x["from_wall_s"], x["to_wall_s"]) for x in native_reservations]
            + intersection(native_idle, refused)
        )
        work = union(native_requested + native_active)
        samples = []
        with z.open("logs/controlled.log") as data:
            for b in data:
                if b"[F1_LIVENESS] " not in b:
                    continue
                f = fields(b.decode(errors="replace").split("[F1_LIVENESS] ", 1)[1])
                if f.get("ros_ns", "").isdigit() and "plan_requested" in f:
                    samples.append((int(f["ros_ns"]), f))
        latches = Stream(samples)
        transactions = [(t, 1, "admission", r) for t, r in stages] + [
            (t, 0, "verdict", r) for t, r in verdicts
        ]
        bagdata = z.read("run/geometry_observations.bag")
        with open_bag(bagdata) as bag:
            for _, message, at in bag.read_messages(
                topics=["/care_planner/committed_trajectory"]
            ):
                transactions.append(
                    (
                        at.to_nsec(),
                        2,
                        "signed",
                        (message.header.stamp.to_nsec(), moving_end(message)),
                    )
                )
    transactions.sort(key=lambda r: (r[0], r[1]))
    book = Successors()
    pos = 0
    uncertain = Counter()
    known = Counter()
    last = 0
    records = []
    cases = {
        k: RequestDeadline() for k in ("observed_only", "unseen_busy", "unseen_idle")
    }
    events = {k: [] for k in cases}
    for t in range(lo + STEP // 2, hi, STEP):
        while pos < len(transactions) and transactions[pos][0] <= t:
            stamp, _, kind, r = transactions[pos]
            pos += 1
            if kind == "admission":
                book.admission(r)
            elif kind == "verdict":
                book.verdict(stamp, r)
            else:
                book.trajectory(r[0], stamp, r[1])
        tr = tracker.at(t)
        c = ctrl.at(t)
        current = transforms.at(t)
        g = goals.at(t, 10**18)
        outside = None
        if current is not None and g is not None:
            cos = (np.trace(current[:3, :3].T @ g[1]) - 1.0) / 2.0
            outside = bool(
                np.linalg.norm(current[:3, 3] - g[0]) > 0.02
                or np.arccos(np.clip(cos, -1, 1)) > 0.2
            )
        after = None
        if tr:
            book.tracker(tr)
            after = book.after_brake(t, tr)
        rdy = actuator_ready(t, *c) if c else None
        eligible = qualify(rdy, after, outside)
        if eligible is not True:
            for dl in cases.values():
                dl.sample(t, 1, eligible, None, False)
            continue
        busy = None
        source = "unobserved_request_latch"
        if book.candidates:
            busy = True
            source = "identified_admission"
        elif any(a <= t < b for a, b, *_ in positives):
            busy = True
            source = "native_solver_interval"
        else:
            left, right = clk.bracket(t / 1e9)
            if any(a <= left and right <= b for a, b in work):
                busy = True
                source = "bracketed_native_queued_or_running_interval"
            elif any(a <= left and right <= b for a, b in no_work):
                busy = False
                source = "bracketed_native_zero_queue_and_no_running_plan"
            h = latches.at(t, STEP // 2)
            if h and busy is None:
                busy = h["plan_running"] == "1" or h["plan_requested"] == "1"
                source = "direct_native_latch_within_5ms"
        known[source] += 1
        if busy is None:
            uncertain["simulation_bins"] += 1
        for key, dl in cases.items():
            state = (
                busy
                if busy is not None
                else dict(observed_only=None, unseen_busy=True, unseen_idle=False)[key]
            )
            action = dl.sample(t, 1, True, state, False)
            if action:
                event = dict(
                    ros_ns=t,
                    absent_from_ros_ns=dl.begin,
                    tracker_owner=int(tr.get("execution_stamp_ns", "0")),
                    case=key,
                    source=source,
                )
                events[key].append(event)
        if len(records) < 128 and (not records or records[-1]["source"] != source):
            records.append(
                dict(
                    ros_ns=t,
                    source=source,
                    actuator_ready=rdy,
                    already_signed_beyond_brake=after,
                    measured_outside_goal=outside,
                    tracker_owner=int(tr.get("execution_stamp_ns", "0")),
                )
            )
    res = dict(
        tag=tag,
        stage=stage.name,
        archived_sha256=receipt["result"]["archive_sha256"],
        arm_urdf_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        start_ros_ns=lo,
        end_ros_ns=hi,
        signed_wire_trajectories=sum(r[2] == "signed" for r in transactions),
        probe_f1_samples=len(latches.times),
        attributed_eligible_sim_s={k: v * 0.01 for k, v in known.items()},
        deadline_counterfactuals=events,
        real_condition_transitions=records,
        interpretation="A native active solve / owned in-flight audit proves positive processing. Historical requested latches are observed only at F1 samples. Report the two extreme input assumptions separately; episode counts are scenario outputs, not bounds on the number of real episodes. No counterfactual request was transmitted. New armed windows have the dedicated source.",
    )
    dest.mkdir(parents=True, exist_ok=True)
    (dest / (tag + ".json")).write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--round10", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    rr = []
    for c in ("baseline", "g2"):
        for f in sorted((a.round10 / "j1/i3a" / c / "window_scores").glob("*.json")):
            row = replay(a.workspace, a.round10 / "j1/i3a" / c, f.stem, a.output)
            print(
                row["tag"],
                {k: len(v) for k, v in row["deadline_counterfactuals"].items()},
                flush=True,
            )
            rr.append(
                dict(
                    tag=row["tag"],
                    stage=c,
                    eligible_unaudited_sim_s=row["attributed_eligible_sim_s"].get(
                        "unobserved_request_latch", 0
                    ),
                    **{k: len(v) for k, v in row["deadline_counterfactuals"].items()},
                )
            )
    with (a.output / "summary.csv").open("w") as fh:
        out = csv.DictWriter(fh, fieldnames=list(rr[0]))
        out.writeheader()
        out.writerows(rr)
