"""Retain denominator, units and per-window variation for each wait and solver outcome."""

from collections import Counter, defaultdict
import csv
import json


def csv_table(path, columns, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def measured_motion(ticks, begin, end):
    import math

    previous = begin
    near = missing = samples = 0
    for row in ticks:
        a, b = int(row["start_ros_ns"]), int(row["end_ros_ns"])
        if a != previous or not a < b <= end:
            raise ValueError("Measured motion bins are discontinuous")
        speed = row["peak_measured_rad_s"]
        if speed in (None, ""):
            missing += b - a
        else:
            value = float(speed)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid peak measured joint speed")
            if value <= 0.01:
                near += b - a
        samples += 1
        previous = b
    if previous != end:
        raise ValueError("Measured motion bins end before the registered cutoff")
    return dict(
        measured_bins=samples,
        missing_sim_s=missing / 1e9,
        M2_near_static_ros_s=near / 1e9,
        M2_near_static_bounds_ros_s=[near / 1e9, (near + missing) / 1e9],
    )


def margin_blockers(c4):
    from c_stage_report import distribution

    start = c4.get("armed_bounds_ros_ns", [None])[0]
    grouped = defaultdict(list)
    for event in c4.get("terminal_records", []):
        if event["class"].startswith("dynamic_margin/"):
            w = event["witness"]
            grouped[(w["blocker"], w["blocker_cell"], w["unified_link"])].append(event)
    count = sum(map(len, grouped.values()))
    for key, events in sorted(
        grouped.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        times = [e["at_ros_ns"] for e in events]
        plans = set(e["plan"] for e in events if e.get("plan") is not None)
        row = dict(zip(("blocker", "cell_index", "link"), key))
        row.update(
            terminals=len(events),
            confirmed_margin_terminals=count,
            fraction_of_confirmed_margin=len(events) / count,
            known_plan_ids=len(plans),
            tracking=sum(
                e["class"].endswith("/unified_tracking_clearance") for e in events
            ),
            braking=sum(
                e["class"].endswith("/unified_monitor_infeasible") for e in events
            ),
            first_sim_s=(min(times) - start) / 1e9,
            last_sim_s=(max(times) - start) / 1e9,
        )
        for field, name in (
            ("unified_distance_lower_m", "distance_lower"),
            ("unified_planning_reserve_m", "required"),
            ("unified_predicted_min_m", "predicted_stop"),
        ):
            dist = distribution([1000 * float(e["witness"][field]) for e in events])
            for stat in ("min", "median", "max"):
                row[name + "_" + stat + "_mm"] = dist[stat]
        yield row


def diagnostics(out, rows):
    from c_stage_report import distribution, load_if, save

    group_fields = ("group", "kind", "case", "scene")
    groups = defaultdict(list)
    queue_rows = []
    stage_rows = []
    reject_rows = []
    blocker_rows = []
    wait_rows = []
    for row in rows:
        common = {k: row[k] for k in group_fields}
        groups[tuple(common.values())].append(row)
        if not row["received"]:
            continue
        tag = row["tag"]
        ident = dict(common, tag=tag, repeat=row["repeat"], seed=row["seed"])
        latency = load_if(out / "admission_review" / (tag + ".json"))
        for phase, elapsed in latency.get("stats", {}).items():
            for clock in ("elapsed_sim_ms", "interpolated_wall_ms"):
                stage_rows.append(
                    dict(ident, review=phase, metric=clock, **elapsed[clock])
                )
        q = load_if(out / "c3" / (tag + ".json"))
        for channel, samples in q.get("queue", {}).items():
            for measurement, dist in samples["distribution"].items():
                queue_rows.append(
                    dict(ident, channel=channel, metric=measurement, **dist)
                )
        c4 = load_if(out / "c4" / (tag + ".json"))
        blocker_rows.extend(dict(ident, **block) for block in margin_blockers(c4))
        for contract, counts, denom in (
            (
                "native_terminal",
                c4.get("by_terminal_review", {}),
                c4.get("terminal_reviews"),
            ),
            (
                "last_terminal_per_solved",
                c4.get("by_solved_plan_last_terminal", {}),
                c4.get("solved_plan_ids"),
            ),
        ):
            for cause, n in counts.items():
                reject_rows.append(
                    dict(
                        ident,
                        unit=contract,
                        cause=cause,
                        count=n,
                        denominator=denom,
                        fraction=n / denom if denom else None,
                    )
                )
    for spec, items in groups.items():
        measures = sorted(
            {
                k
                for item in items
                for k in item
                if k.startswith("hold_") and k.endswith("_sim_s")
            }
        )
        measures += [
            "hold_s",
            "ready_idle_s",
            "conservative_coverage",
            "c2_confirmed_failures",
            "q3_b4_delta_sim_s",
        ]
        for k in measures:
            wait_rows.append(
                dict(
                    zip(group_fields, spec),
                    registered=len(items),
                    measure=k,
                    **distribution([r.get(k) for r in items]),
                )
            )
    common = list(group_fields) + ["tag", "repeat", "seed"]
    csv_table(
        out / "hold_by_group.csv",
        list(group_fields) + ["registered", "measure", "n", "median", "min", "max"],
        wait_rows,
    )
    csv_table(
        out / "review_stage_dual_clock.csv",
        common + ["review", "metric", "n", "p50", "p90", "p99", "max"],
        stage_rows,
    )
    csv_table(
        out / "gcdf_queue_dual_clock.csv",
        common + ["channel", "metric", "n", "p50", "p90", "p99", "max"],
        queue_rows,
    )
    csv_table(
        out / "postsolve_outcomes.csv",
        common + ["unit", "cause", "count", "denominator", "fraction"],
        reject_rows,
    )

    blocker_measures = [
        name + "_" + stat + "_mm"
        for name in ("distance_lower", "required", "predicted_stop")
        for stat in ("min", "median", "max")
    ]
    csv_table(
        out / "speed_margin_blockers.csv",
        common
        + [
            "blocker",
            "cell_index",
            "link",
            "terminals",
            "confirmed_margin_terminals",
            "fraction_of_confirmed_margin",
            "known_plan_ids",
            "tracking",
            "braking",
            "first_sim_s",
            "last_sim_s",
        ]
        + blocker_measures,
        blocker_rows,
    )

    historical = {}
    for group, stem in [("F2", "c620ab"), ("G2", "c620ag")]:
        terminal = Counter()
        plan = Counter()
        tags = []
        c2 = []
        for f in sorted((out / "c4_historical").glob(stem + "*.json")):
            r = json.loads(f.read_bytes())
            tags.append(r["tag"])
            terminal.update(r["by_terminal_review"])
            plan.update(r["by_solved_plan_last_terminal"])
        f = out / "c2_historical/summary.csv"
        if f.is_file():
            with f.open() as stream:
                c2 = [
                    dict(
                        tag=x["tag"],
                        confirmed_100ms_runs=int(x["observed_only"]),
                        unmeasured_eligibility_sim_s=float(
                            x["eligible_unaudited_sim_s"]
                        ),
                    )
                    for x in csv.DictReader(stream)
                    if x["tag"].startswith(stem)
                ]
        historical[group] = dict(
            tags=tags,
            complete_windows=len(tags),
            terminal_counts=dict(terminal),
            terminals=sum(terminal.values()),
            n_solved=sum(plan.values()),
            solved_last_terminal_counts=dict(plan),
            c2_historical=c2,
            confirmed_100ms_absences=sum(x["confirmed_100ms_runs"] for x in c2)
            if c2
            else None,
        )
    save(
        out / "round10_replay_summary.json",
        dict(
            groups=historical,
            interpretation="Historical C2 can identify definite 100 ms gaps but cannot reconstruct both native latches everywhere. Historical F2 and G2 use distinct geometry contracts. The G2 six-window refusal evidence motivates preparation of the solver constraint. Only the registered new B5 pool selects its active use in C5.",
        ),
    )
