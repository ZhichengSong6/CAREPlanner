"""Join the registered path executor, final reviewers, tracker and Gazebo controller by owner."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from audit_mount_envelope import open_bag
from round11_dual_clock import ClockPairs
from score_certified_observation import EVENT
from slow_motion_attribution import messages


STAGES = (
    "request",
    "review_start",
    "review_reply",
    "tracker_received",
    "first_applied_nonzero",
)


def point(clock, ros_ns, source, direct_ns=None):
    if ros_ns is None:
        return None
    ros_ns = int(ros_ns)
    if direct_ns is not None:
        return dict(
            ros_ns=ros_ns,
            monotonic_ns=int(direct_ns),
            source=source,
            clock_method="emitter",
            bracket_sim_ns=0,
        )
    try:
        stamp, bracket = clock.wall_ns(ros_ns)
    except ValueError:
        stamp, bracket = None, None
    return dict(
        ros_ns=ros_ns,
        monotonic_ns=stamp,
        source=source,
        clock_method="clock_subscriber_pair" if stamp is not None else "no_clock_pair",
        bracket_sim_ns=bracket,
    )


def difference(a, b):
    if a is None or b is None:
        return dict(sim_ms=None, wall_ms=None)
    w0, w1 = a["monotonic_ns"], b["monotonic_ns"]
    return dict(
        sim_ms=(b["ros_ns"] - a["ros_ns"]) * 1e-6,
        wall_ms=None if None in (w0, w1) else (w1 - w0) * 1e-6,
    )


def join(events, admissions, verdicts, tracker, owners, clock):
    starts, ends, sample_origins = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(set),
    )
    for t, row in admissions:
        if row.get("admission_stage") == "gcdf":
            starts[row.get("raw_candidate_stamp_ns")].append(t)
    for t, row in verdicts:
        ends[row.get("raw_candidate_stamp_ns")].append((t, row))
    for _, row in tracker:
        if (
            row.get("execution_state") == "EXECUTING"
            and row.get("source") == "active_trajectory"
        ):
            # phase_s uses a 1-ms Gazebo physics grid and the tracker prints six digits.
            owner = int(row["execution_stamp_ns"])
            origin = (
                int(row["sample_ros_ns"])
                - round(float(row["phase_s"]) * 1000) * 1000000
            )
            sample_origins[owner].add(origin)
    owned = {p["execution_stamp_ns"]: p for p in owners}
    if len(owned) != len(owners):
        raise ValueError("Ambiguous physical owner")
    committed = defaultdict(list)
    for e in events:
        if e.get("event") == "committed":
            committed[(e["token"], e["path_id"], e["segment"], e["raw_ns"])].append(e)
    issued = {}
    for key, es in committed.items():
        ids = {e["execution_ns"] for e in es}
        if len(ids) == 1:
            issued[key] = ids.pop()
    prefix = {}
    rows = []
    for e in events:
        if e.get("event") != "submitted":
            continue
        key = (e["token"], e["path_id"], e["segment"], e["raw_ns"])
        raw, owner = str(e["raw_ns"]), issued.get(key)
        gate_receipts = sorted(ends.get(raw, []), key=lambda x: x[0])
        # A replayed verdict can repeat; a contradiction can never certify this owner.
        outcomes = {
            (v.get("committed"), v.get("execution_stamp_ns"), v.get("result"))
            for _, v in gate_receipts
        }
        reply = gate_receipts[0] if len(outcomes) == 1 else None
        delivered = owned.get(owner)
        if not (
            reply
            and reply[1].get("committed") == "1"
            and str(owner) == reply[1].get("execution_stamp_ns")
        ):
            delivered = None
        stages = dict(
            request=point(
                clock, e["ros_ns"], "certified_path.submitted", e.get("monotonic_ns")
            ),
            review_start=point(
                clock, min(starts[raw]) if starts[raw] else None, "admission.gcdf"
            ),
            review_reply=point(
                clock, reply[0] if reply else None, "verification_outcome"
            ),
            tracker_received=point(
                clock,
                delivered["received_ns"] if delivered else None,
                "tracker.accepted",
            ),
            first_applied_nonzero=point(
                clock,
                delivered.get("first_nonzero_command_ns") if delivered else None,
                "controller.CommandStatus",
            ),
        )
        pred = e.get("predecessor_ns", 0)
        brake = None
        if pred in prefix and len(sample_origins.get(pred, ())) == 1:
            brake = point(
                clock,
                next(iter(sample_origins[pred])) + prefix[pred],
                "predecessor.tracker_origin_plus_prefix",
            )
        if owner is not None:
            prefix[owner] = round(e["prefix_s"] * 1e9)
        rows.append(
            dict(
                token=key[0],
                path_id=key[1],
                segment=key[2],
                raw_ns=e["raw_ns"],
                execution_ns=owner,
                predecessor_ns=pred,
                stages=stages,
                brake=brake,
                reject_or_result=reply[1].get("result") if reply else None,
                inconsistent_review_receipts=len(outcomes) > 1,
                missing=[s for s in STAGES if stages[s] is None],
                stage_delays={
                    a + "_to_" + b: difference(stages[a], stages[b])
                    for a, b in zip(STAGES, STAGES[1:])
                },
                request_to_motion=difference(
                    stages["request"], stages["first_applied_nonzero"]
                ),
                brake_slack={s: difference(stages[s], brake) for s in STAGES},
            )
        )
    return rows


def write(archive, clocks, motion, dest):
    from calibrate_tracking_envelope import sha

    evidence = json.loads(motion.read_bytes())
    if (
        evidence["archive_sha256"] != sha(archive)
        or evidence.get("actuator_clock") != "physical_command_status_header"
    ):
        raise ValueError("Need the native controller owner ledger from the same window")
    with ZipFile(archive) as z:
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            ev = [json.loads(m.data) for _, m, _ in bag.read_messages(topics=[EVENT])]
        stages = join(
            ev,
            messages(z, "candidate_admission_status"),
            messages(z, "verification_outcome"),
            messages(z, "tracker_summary"),
            evidence["owners"],
            ClockPairs.load(clocks),
        )
    report = dict(
        archive_sha256=evidence["archive_sha256"],
        clock_sha256=sha(clocks),
        segments=stages,
    )
    dest.write_text(json.dumps(report, indent=2) + "\n")
    with dest.with_suffix(".csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            (
                "token",
                "path_id",
                "segment",
                "raw_ns",
                "execution_ns",
                "stage",
                "sim_ns",
                "monotonic_ns",
                "clock_method",
                "clock_bracket_sim_ns",
                "to_brake_sim_ms",
                "to_brake_wall_ms",
            )
        )
        for row in stages:
            for s in STAGES:
                event = row["stages"][s] or {}
                slack = row["brake_slack"][s]
                out.writerow(
                    [
                        row[k]
                        for k in (
                            "token",
                            "path_id",
                            "segment",
                            "raw_ns",
                            "execution_ns",
                        )
                    ]
                    + [
                        s,
                        event.get("ros_ns"),
                        event.get("monotonic_ns"),
                        event.get("clock_method"),
                        event.get("bracket_sim_ns"),
                        slack["sim_ms"],
                        slack["wall_ms"],
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive", "clocks", "motion", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    write(args.archive, args.clocks, args.motion, args.output)
