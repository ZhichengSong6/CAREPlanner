"""Collect round-eleven release evidence without turning missing measurements into passes."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from round11_outcomes import retained


def summarize(name, population, criterion, source, values):
    values = list(values)
    failed = [key for key, value in values if value is False]
    incomplete = [key for key, value in values if value is None]
    passed = sum(value is True for _, value in values)
    return dict(metric=name, population=population, criterion=criterion,
                registered=len(values), with_evidence=passed + len(failed),
                pass_count=passed, failed_count=len(failed), incomplete_count=len(incomplete),
                result="fail" if failed else "pending" if incomplete or not values else "pass",
                failed=" ".join(failed), incomplete=" ".join(incomplete), evidence=source)


def measured(row, fields, test):
    if any(row.get(f) is None for f in fields):
        return None
    return bool(test(*(row[f] for f in fields)))


def fraction(row, count, successes, uncertain=None):
    if not row.get(count):
        return None
    if row.get(successes) is None:
        return None
    if row[count] == row[successes]:
        return True
    if uncertain and (row.get(uncertain) is None or row[successes] + row[uncertain] >= row[count]):
        return None
    return False


def paired_group_gate(controls, intervention, metric, compare):
    def values(group):
        selected = {
            (r["case"], r["scene"], r["seed"], r["repeat"]): r.get(metric)
            for r in group
        }
        if len(selected) != len(group):
            raise ValueError("More than one window with the same registration")
        return selected
    before, after = values(controls), values(intervention)
    if (len(before) != 3 or before.keys() != after.keys()
            or any(v is None for v in (*before.values(), *after.values()))):
        return None
    return compare(median(after.values()), median(before.values()))


def build(folder):
    rows = retained(folder / "b") + retained(folder / "c5")
    c = json.loads((folder / "c/stage_comparison.json").read_bytes())
    causal = {r.get("tag"): r for r in c["windows"] if r.get("received")}
    for r in rows:
        r.update({k: v for k, v in causal.get(r.get("tag"), {}).items() if k.startswith("q")})
    modern = [r for r in rows if r["pipeline"] != "phase_e"]
    fix = [r for r in rows if r["group"] == "C5"]
    empty_fix = [r for r in fix if r["scene"] == "baseline"]
    results = []
    host = json.loads((folder / "a/gate.json").read_bytes())
    results.append(summarize("R2", "six RGB cameras", "six unused 800x600 inputs disabled",
                             "a/rgb_subscribers.csv", [("native_subscription_graph", host["rgb_zero_subscribers"])]))
    results.append(summarize("R3", "eight ToF heads", "depth agreement >= 99.9% and grid difference <= 0.1%",
                             "a/gate.json", [("matched_pose_replays", host["depth_equivalence_passed"]
                                             and host["map_equivalence_passed"])]))
    with (folder / "a/clock_decision_sites.csv").open() as stream:
        timers = list(csv.DictReader(stream))
    allowed = {"sim", "sim_controller", "host_compute", "host_supervisor", "setup"}
    results.append(summarize("T2", "inventoried deployed clock sites",
                             "robot deadlines use simulation time with host computation and external supervision identified",
                             "a/clock_decision_sites.csv",
                             [(f'{r["file"]}:{r["line"]}', r["domain_with_switch"] in allowed) for r in timers]))
    switches = (folder / "d/unit_tests.log").read_text()
    comparison = "test_record_flag_and_same_raw_cannot_resubmit_or_skip_recovery"
    replayed = any(comparison in s and s.endswith("ok") for s in switches.splitlines())
    results.append(summarize("T3", "new certified handoff trace flag", "same ordered execution and re-certification decisions",
                             "d/unit_tests.log", [("trace_on_off_fixed_inputs", replayed if switches.strip() else None)]))
    journal = folder / "c/round11_intervention_tests.log"
    hold_test = "test_native_recorder_on_off_preserves_every_decision"
    log_lines = journal.read_text().splitlines() if journal.is_file() else []
    results.append(summarize("T3", "native hold attribution recorder", "identical ordered control decisions with recording on and off",
                             "c/round11_intervention_tests.log", [("hold_recorder", next(
                                 (line.endswith("ok") for line in log_lines if hold_test in line), None))]))

    def add(name, label, population, predicate, text, source="registered_windows.csv"):
        rows_to_score = []
        for r in population:
            key = r.get("tag") or f'{r["group"]}/{r["case"]}/{r["scene"]}/{r["repeat"]}'
            rows_to_score.append((key, predicate(r)))
        results.append(summarize(name, label, text, source, rows_to_score))

    add("R1", "B+C5", rows, lambda r: measured(r, ["rtf"], lambda x: x >= .9), "RTF >= 0.9")
    add("T1", "B+C5", rows, lambda r: measured(r, ["simulation_s"], lambda x: x >= 60), "60 s on /clock")
    add("Q1", "B+C5", rows, lambda r: r.get("q1_pass"), "hold cause coverage >= 99%", "c/stage_comparison.csv")
    add("Q2", "C5", fix, lambda r: r.get("q2_pass"), "ready idle <= 1 sim s and 0 request violations",
        "c/stage_comparison.csv")
    add("Q3", "C5 empty", empty_fix, lambda r: r.get("q3_pass"), "paired GCDF wait minus B4 <= 1 sim s",
        "c/stage_comparison.csv")
    add("Q4", "C5 empty", empty_fix, lambda r: r.get("q4_solved_pass"), "margin refusals < 10% of solved candidates",
        "c/stage_comparison.csv")
    for label, population in (("B modern controls", [r for r in modern if r["group"] != "C5"]), ("C5", fix)):
        add("Z3", label, population, lambda r: {"pass": True, "fail": False}.get(r.get("Z3_sim_verdict")),
            "0 confirmed episodes >= 1 sim s with ready hardware, no signature or named state")
        add("Z5", label, population, lambda r: fraction(r, "Z5_sim_events", "Z5_resolved_in_1_sim_s", "Z5_sim_unknown"),
            "100% with owned nonzero command or disposition within 1 sim s")
        add("L1", label, population, lambda r: True if r.get("L1_possible_sim_s") == 0 else
            False if (r.get("L1_confirmed_sim_s") or 0) > 0 else None, "0 silent hold sim s")
        add("L2", label, population, lambda r: fraction(r, "L2_failures", "L2_resolved_in_2_sim_s", "L2_right_censored"),
            "100% recovered within 2 sim s")
    add("S2", "all 612 windows", modern,
        lambda r: measured(r, ["d_min_mm"], lambda x: x >= 5), "measured minimum >= 5 mm")
    add("S3", "B+C5", rows,
        lambda r: measured(r, ["S3_moving_contact_frames", "S3_audit_violations", "raw_limit_violations",
                               "physical_ticks", "expected_ticks"],
                           lambda c, a, j, t, n: c == a == j == 0 and t == n and n > 0),
        "0 moving contacts, execution violations, raw limit violations and all physics ticks present")
    def stops(r):
        if r.get("S5_false_stops") is None:
            return None
        if r["S5_false_stops"] > 1:
            return False
        return True if r["S5_false_stops"] + r["S5_unresolved"] <= 1 else None
    add("S5", "all 612 windows", modern, stops, "at most 1 false stop, with unresolved cases bounded")
    add("S6", "B+C5", rows, lambda r: measured(r, ["S6_link1_flange_mm"], lambda x: x > 0),
        "link1 to four full flange voxels > 0 mm")
    add("S7", "B+C5", rows, lambda r: fraction(r, "S7_rejections", "S7_specific"),
        "100% of native refusals have a specific failure condition")
    b4 = [r for r in rows if r["group"] == "B4" and r["scene"] == "baseline"]
    revision_dir = folder / "c5r"
    comparisons = [("C5", empty_fix, "configuration_summary.csv")]
    if (revision_dir / "preregistration.json").is_file():
        comparisons.append(("C5r", [r for r in retained(revision_dir) if r["scene"] == "baseline"],
                            "c5r/configuration_summary.csv"))
    for group, candidates, source in comparisons:
        for name, metric, compare, constraint in (
            ("M1", "M1_prebrake", lambda new, old: new >= old, "at least the B4 median"),
            ("M2", "M2_near_static_sim_s", lambda new, old: new <= old, "at most the B4 median"),
        ):
            results.append(summarize(name, group + " vs B4 empty", constraint, source,
                                     [("paired_three_window_median", paired_group_gate(b4, candidates, metric, compare))]))
    direction = folder / "d"
    registered = json.loads((direction / "preregistration.json").read_bytes())["rows"]
    for name, criterion in (("P4", "complete certified execution with all physical owners"),
                            ("P3", "all eight handoffs before braking"), ("P1", "certified path deviation <= 1e-6 rad"),
                            ("O4", "native first write matches registered prediction within 0.5 s")):
        measurements = []
        for item in registered:
            repeat = item["repeat"]
            attempts = direction / "attempts" / (str(repeat) + ".json")
            chosen = [a for a in json.loads(attempts.read_bytes()) if a["valid"]] if attempts.is_file() else []
            if len(chosen) > 1:
                raise ValueError("Multiple eligible directed trials for one repeat")
            score = direction / (chosen[0]["tag"] + "_round11.json") if chosen else None
            value = None
            if score is not None and score.is_file():
                result = json.loads(score.read_bytes())
                if result["archive_sha256"] != chosen[0]["archive_sha256"]:
                    raise ValueError("Directed score does not match the native archive")
                value = result[name]
            measurements.append(("16937/" + str(repeat), value))
        results.append(summarize(name, "D online 16937", criterion, "d/preregistration.json", measurements))
    target = folder / "release_evidence.csv"
    with target.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    build(parser.parse_args().round)
