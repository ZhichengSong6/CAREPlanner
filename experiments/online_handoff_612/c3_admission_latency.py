"""Compare full, owner-matched GCDF/VBC stage durations across old and new runs."""

from collections import Counter
from zipfile import ZipFile

from c1_hold_timeline import load_messages
from c3_queue_score import percentiles
from round11_dual_clock import ClockPairs


STAGES = ("gcdf", "vbc")


def measured_intervals(events, clock, lo, hi):
    pending = {}
    closed = []
    boundary, missing = Counter(), Counter()
    for t, r in sorted(events, key=lambda e: e[0]):
        stage = r.get("admission_stage")
        if not stage:
            continue
        key = tuple(
            r.get(name)
            for name in (
                "session",
                "sequence",
                "raw_candidate_stamp_ns",
                "receiver_boot_id",
                "payload_sha256",
            )
        )
        if not all(key):
            if lo <= t < hi:
                missing[stage] += 1
            continue
        begin, prev = pending.get(key, (None, None))
        if prev == stage:
            continue
        if prev:
            if lo <= begin < hi and t <= hi:
                sim_ms = (t - begin) * 1e-6
                try:
                    measured = clock.interval(begin, t) if t > begin else None
                    if measured is None:
                        _, gap = clock.wall_ns(t)
                        wall_ms, bracket_ms = 0.0, gap * 1e-6
                    else:
                        wall_ms = measured["wall_s"] * 1000.0
                        bracket_ms = (
                            max(
                                measured["start_bracket_ros_ns"],
                                measured["end_bracket_ros_ns"],
                            )
                            * 1e-6
                        )
                except ValueError:
                    wall_ms = bracket_ms = None
                closed.append(
                    dict(
                        stage=prev,
                        next_stage=stage,
                        owner=key,
                        start_ros_ns=begin,
                        end_ros_ns=t,
                        sim_ms=sim_ms,
                        interpolated_wall_ms=wall_ms,
                        max_endpoint_clock_bracket_sim_ms=bracket_ms,
                    )
                )
            elif begin < hi and t >= lo:
                boundary[prev] += 1
            del pending[key]
        if stage in STAGES:
            pending[key] = (t, stage)
    stats = {}
    for s in STAGES:
        v = [row for row in closed if row["stage"] == s]
        stats[s] = dict(
            reviews=len(v),
            endings=dict(Counter(x["next_stage"] for x in v)),
            elapsed_sim_ms=percentiles([x["sim_ms"] for x in v]),
            interpolated_wall_ms=percentiles(
                [
                    x["interpolated_wall_ms"]
                    for x in v
                    if x["interpolated_wall_ms"] is not None
                ]
            ),
            max_endpoint_clock_bracket_sim_ms=max(
                (
                    x["max_endpoint_clock_bracket_sim_ms"]
                    for x in v
                    if x["max_endpoint_clock_bracket_sim_ms"] is not None
                ),
                default=None,
            ),
            crossing_boundaries=boundary[s],
            open_at_evidence_end=sum(
                1 for t, name in pending.values() if name == s and lo <= t < hi
            ),
        )
    return dict(
        stats=stats,
        owner_intervals=closed,
        statuses_without_authenticated_identity=dict(missing),
    )


def score(archive, timing, tag, lo, hi):
    from c_intervention_provenance import file_hash

    clocks = timing / "clock_pairs.csv"
    clock = ClockPairs.load(clocks)
    with ZipFile(archive) as z:
        events = load_messages(z, "candidate_admission_status")
    result = measured_intervals(events, clock, lo, hi)
    result.update(
        tag=tag,
        clock_pairs_sha256=file_hash(clocks),
        armed_bounds_ros_ns=[lo, hi],
        source="run/candidate_admission_status.csv %time; SHA-bound native session, sequence, raw, receiver and payload; per-window monotonic/ROS pairs",
        scope="Includes transport, queue and compute to the next reported stage for the same authenticated candidate. Wall time is projected through real paired /clock samples. Direct native GPU queue time is measured separately with C3 enabled. Zero simulated elapsed time denotes two recorded transitions on the same published simulator tick.",
    )
    return result
