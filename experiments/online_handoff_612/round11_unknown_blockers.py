"""Identify only witnessed UNKNOWN voxels on failed, identity-matched final trajectory reviews."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from attribute_envelope_evidence import cell_index, map_state
from run_round8_regression import digest, load, save
from slow_motion_attribution import messages


def key(p):
    return tuple(int(v) for v in cell_index(p))


def native_stamp(value):
    if value in (None, "", "none"):
        return 0
    return int(value)


def evidence(row):
    try:
        value = json.loads(row.get("vbc_evidence", ""))
        if str(value["trajectory_stamp_ns"]) != row.get(
            "audited_trajectory_stamp_ns", row.get("trajectory_stamp_ns")
        ):
            return None
        if not isinstance(value["violations"], list):
            return None
        return value
    except (KeyError, TypeError, ValueError):
        return None


def matched_state(point, reply, v, first, explicit):
    # An eval can be retried on the same trajectory. The archived query-point
    # stream retained its first map read. A later bundle needs its own map
    # stamp, independent typed frontier evidence, or an unresolved attribution.
    if not reply or not point:
        return "unresolved_missing_native_map_reply"
    if not first and (not explicit or explicit != int(reply["map_stamp_ns"])):
        return "unresolved_map_changed_or_rechecked"
    if v is not None and any(
        abs(float(v[k]) - float(point[i])) > 1e-6
        for k, i in (("confidence", 3), ("current_visibility", 4))
        if k in v
    ):
        return "unresolved_different_native_point_state"
    return map_state(point)


def records(z, lo, hi):
    returns = {}
    for t, row in messages(z, "verification_outcome"):
        if not lo <= t <= hi or row.get("result") not in ("unsafe", "timeout"):
            continue
        ident = tuple(
            row.get(k)
            for k in (
                "seq",
                "raw_candidate_stamp_ns",
                "audited_trajectory_stamp_ns",
                "result",
                "safety_gate",
            )
        )
        returns.setdefault(ident, (t, row))
    earliest = {}
    for _, s in messages(z, "candidate_vbc_summary"):
        ev = evidence(s)
        if ev:
            stamp = int(ev["trajectory_stamp_ns"])
            earliest[stamp] = min(
                earliest.get(stamp, int(ev["bundle_seq"])), int(ev["bundle_seq"])
            )
    return returns, earliest


def extract(returns, earliest, replies):
    rows, review = [], []
    for _, (when, r) in returns.items():
        stamp = native_stamp(r.get("audited_trajectory_stamp_ns"))
        owner = dict(
            seq=r.get("seq"),
            review_receipt_ns=when,
            raw_stamp_ns=r.get("raw_candidate_stamp_ns"),
            audited_stamp_ns=stamp,
            safety_gate=r.get("safety_gate"),
            result=r["result"],
        )
        ev = evidence(r)
        # A stale VBC vector can still be serialized on a different failure
        # branch. E.g. a wrist-evidence failure cannot be charged to UNKNOWN.
        relevant = r.get("safety_gate") in (
            "vbc",
            "monitor_infeasible",
            "gcdf_vbc",
            "vbc_shell_recovery",
        )
        by_cell = defaultdict(list)
        if ev and relevant:
            for v in ev["violations"]:
                if isinstance(v.get("point"), list) and len(v["point"]) == 3:
                    by_cell[key(v["point"])].append(v)
        typed = None
        if (
            relevant
            and r.get("blocker") in ("unknown", "occupied")
            and r.get("blocker_point_m") not in ("none", "", None)
        ):
            p = [float(x) for x in r["blocker_point_m"].split(",")]
            typed = key(p)
            if typed not in by_cell:
                by_cell[typed].append(dict(point=p))
        mapped = replies.get(stamp)
        if ev and not earliest.get(stamp) == int(ev["bundle_seq"]):
            # No matching summary -> absence of proof that the first sampled
            # map was still the map used by this final bundle.
            first = False
        else:
            first = bool(ev)
        points = {key(p[:3]): p for p in mapped["points"]} if mapped else {}
        explicit = native_stamp(r.get("map_stamp_ns"))
        for cell, vs in sorted(by_cell.items()):
            sample = vs[0]
            if typed == cell and explicit > 0:
                state = r["blocker"].upper()
                source = "final_typed_blocker"
            else:
                state = matched_state(points.get(cell), mapped, sample, first, explicit)
                source = "final_bundle_and_archived_map_query"
            point = [float(x) for x in sample["point"]]
            rows.append(
                dict(
                    **owner,
                    cell_x=cell[0],
                    cell_y=cell[1],
                    cell_z=cell[2],
                    z_m=point[2],
                    x_m=point[0],
                    y_m=point[1],
                    at_or_below_100mm=point[2] <= 0.1 + 1e-9,
                    map_state=state,
                    evidence_source=source,
                    map_instance=mapped["instance"] if mapped else None,
                    map_revision=mapped["revision"] if mapped else None,
                    first_query_map_stamp_ns=int(mapped["map_stamp_ns"])
                    if mapped
                    else None,
                    typed_blocker_map_stamp_ns=explicit or None,
                    bundle_seq=ev["bundle_seq"] if ev else None,
                    swept_links="|".join(
                        sorted({v.get("sweeping_link", "") for v in vs})
                    ),
                    violation_witnesses=len(vs),
                )
            )
        review.append(
            dict(
                **owner,
                has_verified_bundle=bool(ev),
                vbc_failure_branch=relevant,
                known_witness_cells=len(by_cell),
                source_reason="other_final_gate"
                if not relevant
                else "missing_bound_witness"
                if not by_cell
                else "recorded",
            )
        )
    return rows, review


def table(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        if values:
            w = csv.DictWriter(f, fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)


def score(root, tag, out, interval_ns=None):
    run = root / ".runtime_tmp" / tag
    result = load(run / "baseline/runs" / (tag + ".json"))
    source = next((run / "baseline/fixed/runtime").glob("*live_" + tag + ".zip"))
    if digest(source) != result["result"]["archive_sha256"]:
        raise ValueError("Wrong final review archive")
    bounds = result["result"]["benchmark_window"]
    with ZipFile(source) as z:
        lo, hi = interval_ns or (bounds["start_ros_ns"], bounds["end_ros_ns"])
        returns, early = records(z, lo, hi)
    seen = {native_stamp(r.get("audited_trajectory_stamp_ns")) for _, r in returns.values()}
    replies = {}
    maps = Path(
        result["actual_environment"]["CARE_AUDIT_MAP_EVIDENCE"]
        + "._trajectory_vbc_selector_node.jsonl"
    )
    if not maps.exists():
        maps = maps.with_suffix(".jsonl.gz")
    if maps.exists():
        opener = gzip.open if maps.suffix == ".gz" else open
        with opener(maps, "rt") as stream:
            for line in stream:
                m = json.loads(line)
                if not m.get("points"):
                    continue
                stamp = int(m["trajectory_stamp_ns"])
                if stamp in seen:
                    if stamp in replies:
                        raise ValueError("A first query has multiple native receipts")
                    replies[stamp] = m
    rows, reviews = extract(returns, early, replies)
    table(out / (tag + "_review_cells.csv"), rows)
    table(out / (tag + "_review_gates.csv"), reviews)
    unknown = [r for r in rows if r["map_state"] == "UNKNOWN"]
    unique = {(r["cell_x"], r["cell_y"], r["cell_z"]): r["z_m"] for r in unknown}
    by_z = Counter(r["cell_z"] for r in unknown)
    ur = sum(r["at_or_below_100mm"] for r in unknown)
    uu = sum(v <= 0.1 + 1e-9 for v in unique.values())
    missing = sum(r["map_state"].startswith("unresolved") for r in rows)
    unavailable = sum(r["source_reason"] == "missing_bound_witness" for r in reviews)
    report = dict(
        tag=tag,
        interval_ros_ns=[lo, hi],
        archive_sha256=digest(source),
        map_receipt_sha256=digest(maps) if maps.exists() else None,
        final_failed_reviews=len(reviews),
        branch_counts=dict(Counter(r["safety_gate"] for r in reviews)),
        unresolved_vbc_reviews_without_voxel_identity=unavailable,
        unresolved_cell_reviews=missing,
        confirmed_cell_reviews=len(unknown),
        confirmed_cell_reviews_z_le_100mm=ur,
        fraction_among_confirmed_review_cells=ur / len(unknown) if unknown else None,
        unique_confirmed_unknown=len(unique),
        unique_confirmed_z_le_100mm=uu,
        fraction_among_confirmed_unique=uu / len(unique) if unique else None,
        height_histogram_cell_review=[
            dict(z_m=iz * 0.05, count=v) for iz, v in sorted(by_z.items())
        ],
        fraction_fully_resolved=not (missing or unavailable),
        state_counts=dict(Counter(r["map_state"] for r in rows)),
    )
    save(out / (tag + "_unknown.json"), report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    for case in a.tags:
        print(score(a.workspace.resolve(), case, a.output))
