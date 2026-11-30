"""Retain denominator, units and per-window variation for each wait and solver outcome."""

from collections import Counter, defaultdict
import csv
import json


def csv_table(path, columns, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def diagnostics(out, rows):
    from c_stage_report import distribution, load_if, save

    group_fields = ("group", "kind", "case", "scene")
    groups = defaultdict(list)
    queue_rows = []
    reject_rows = []
    wait_rows = []
    for row in rows:
        common = {k: row[k] for k in group_fields}
        groups[tuple(common.values())].append(row)
        if not row["received"]:
            continue
        tag = row["tag"]
        ident = dict(common, tag=tag, repeat=row["repeat"], seed=row["seed"])
        q = load_if(out / "c3" / (tag + ".json"))
        for channel, samples in q.get("queue", {}).items():
            for measurement, dist in samples["distribution"].items():
                queue_rows.append(
                    dict(ident, channel=channel, metric=measurement, **dist)
                )
        c4 = load_if(out / "c4" / (tag + ".json"))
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
        out / "gcdf_queue_dual_clock.csv",
        common + ["channel", "metric", "n", "p50", "p90", "p99", "max"],
        queue_rows,
    )
    csv_table(
        out / "postsolve_outcomes.csv",
        common + ["unit", "cause", "count", "denominator", "fraction"],
        reject_rows,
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
