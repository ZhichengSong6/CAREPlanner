"""Corroborate the fixed-region ToF ledger with the map versions actually queried by VBC."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

from observation_gain import INF, STUDY, SWITCH, read, replay, sha, write


def audit_receipts(workspace, out, tag):
    metric = read(out / "o4_windows" / (tag + ".json"))
    with np.load(out / "task_roi.npz") as g:
        roi = g["roi"]
    with np.load(out / "voxel_ledger" / (tag + ".npz")) as g:
        first, prior, initial, edges = (
            g[k]
            for k in (
                "first_tof_known_ros_ns",
                "initial_map_known",
                "known_at_window_start",
                "boundary_ros_ns",
            )
        )
    study = workspace / STUDY
    paths = sorted(
        p
        for d in ("612_round2", "612_round3")
        for p in (study / d / "map_receipts").glob(tag + ".*.jsonl.gz")
    )
    if len(paths) != 2:
        raise ValueError(f"{tag}: expected both final and execution VBC map receipts")
    earliest_known = np.full(replay.N, INF, np.int64)
    unknown_stamps = {}
    snapshots = comparisons = disagreement = 0
    drift = []
    for path in paths:
        with gzip.open(path, "rt") as stream:
            for item in map(json.loads, stream):
                if item.get("truncated"):
                    raise ValueError("Incomplete online query receipt")
                ts = int(item["map_stamp_ns"])
                if not edges[0] <= ts <= edges[-1]:
                    continue
                snapshots += 1
                if not item["points"]:
                    continue
                p = np.array(item["points"])
                p = p[p[:, 5] > 0.5]
                ids = replay.indices(p[:, :3])
                if len(ids) != len(p):
                    raise ValueError("Explicit map bounds mismatch")
                selected = roi[ids]
                p, ids = p[selected], ids[selected]
                live = (p[:, 3] > 0.5) | (p[:, 4] > 0.5) | (p[:, 6] > 0.5)
                np.minimum.at(earliest_known, ids[live], ts)
                for index in ids[~live]:
                    unknown_stamps.setdefault(int(index), set()).add(ts)
                expected = prior[ids] | (first[ids] <= ts)
                different = expected != live
                disagreement += int(np.count_nonzero(different))
                comparisons += len(p)
                if np.any(different):
                    for k, value in zip(ids[different], live[different]):
                        drift.append((int(k), ts, bool(value)))
    rows = []
    proven_bins = [0] * (len(edges) - 1)
    # An interval between two actual map witnesses proves a bin only when both
    # observations bound the change inside that bin. Never interpolate a full map.
    for index in np.flatnonzero(roi & ~initial & (earliest_known <= edges[-1])):
        end = int(earliest_known[index])
        earlier = [t for t in unknown_stamps.get(index, ()) if t < end]
        unknown = max(earlier, default=None)
        b = int(np.searchsorted(edges, end, side="left") - 1)
        proven = bool(
            0 <= b < len(proven_bins) and unknown is not None and unknown >= edges[b]
        )
        if proven:
            proven_bins[b] += 1
        rows.append(
            dict(
                flat_index=int(index),
                preceding_online_unknown_ns=unknown,
                first_online_known_ns=end,
                ray_available_ns=int(first[index]) if first[index] < INF else None,
                bin_wholly_bracketed_by_online_snapshots=b + 1 if proven else None,
            )
        )
    expected_new = roi & ~initial & (first <= edges[-1])
    ret = dict(
        tag=tag,
        receipts=[str(p) for p in paths],
        in_window_snapshots=snapshots,
        receipt_sha256={p.name: sha(p.read_bytes()) for p in paths},
        query_point_comparisons=comparisons,
        known_unknown_disagreement_points=disagreement,
        disagreement_cells=sorted(set(i for i, _, _ in drift)),
        disagreement_unique_query_events=sorted(set(drift)),
        replay_new=metric["new_roi_cells"],
        newly_known_with_later_online_confirmation=int(
            np.sum(
                expected_new & (earliest_known <= edges[-1]) & (earliest_known >= first)
            )
        ),
        distinct_cells_live_known_with_start_unknown=len(rows),
        online_to_online_confirmed_by_bin=proven_bins,
        online_witness_rows=rows,
        coverage="Final and executing VBC query the swept subsets only. Lack of a live query does not establish UNKNOWN. Counts use raw available sensor updates; bracketed transitions are an independent observed lower bound.",
    )
    write(out / "o4_receipts" / (tag + ".json"), ret)
    return ret


def summary(workspace, out):
    records = [read(p) for p in sorted((out / "o4_windows").glob("*.json"))]
    pools = {
        sc: [
            tag
            for tag in (f"c612{config}{sc}{i}" for config in "bt" for i in range(1, 4))
        ]
        for sc in ["clutter", "empty"]
    }
    tags = {r["tag"]: r for r in records}
    floors = {
        sc: np.min(
            [[v["known_new"] for v in tags[tag]["bins"]] for tag in pool], axis=0
        ).tolist()
        for sc, pool in pools.items()
    }
    native = {
        p.stem: read(p)["native_grid_and_source_bin_bounds"]
        for p in sorted((out / "o4_native_map").glob("*.json"))
    }
    if set(native) != set(tags):
        raise ValueError("Native per-window map counter witnesses are incomplete")
    floor_ranges = {}
    for sc, pool in pools.items():
        floor_ranges[sc] = []
        for i in range(len(floors[sc])):
            limits = [native[t][i] for t in pool]
            floor_ranges[sc].append(
                [min(x["lower"] for x in limits), min(x["upper"] for x in limits)]
                if all(limits)
                else None
            )
    old_new = []
    bins = []
    for r in records:
        tag = r["tag"]
        sc = "empty" if "empty" in tag else "clutter"
        c0 = read(workspace / STUDY / "612_round3/c0" / (tag + ".json"))
        counts = [b["known_new"] for b in r["bins"]]
        failures = [
            i + 1
            for i, (val, floor) in enumerate(zip(counts, floors[sc]))
            if val < floor
        ]
        live_verdicts = []
        for i, b in enumerate(r["bins"]):
            v, ref = native[tag][i], floor_ranges[sc][i]
            if tag in pools[sc]:
                verdict = "pass_pool_member"
            elif v and ref and v["upper"] < ref[0]:
                verdict = "below"
            elif v and ref and v["lower"] >= ref[1]:
                verdict = "pass"
            else:
                verdict = "ambiguous"
            live_verdicts.append(verdict)
            bins.append(
                dict(
                    tag=tag,
                    scene=sc,
                    **b,
                    native_supported_lower=v["lower"] if v else None,
                    native_supported_upper=v["upper"] if v else None,
                    native_pool_minimum_range=ref,
                    native_comparison=verdict,
                    baseline_lower_bound=floors[sc][i],
                    meets_bound=b["known_new"] >= floors[sc][i],
                    rate_per_10_wall_s=b["known_new"]
                    * 10
                    / (b["wall_end_s"] - b["wall_start_s"]),
                    known_at_window_start=r["at_window_start_known_roi_cells"],
                    source_verified_packets=r["source_verified_task_packets"],
                )
            )
        old = c0["relative"]["metrics"]
        old_unchanged = [k for k, v in old.items() if not v["passed"]]
        # Keep the former raw and the frozen source-validated rate in separate fields.
        old_new.append(
            dict(
                tag=tag,
                scene=sc,
                eligible=True,
                r1_published=old["r1_directions"]["value"],
                r1_minimum=old["r1_directions"]["threshold"],
                r1_original_pass=old["r1_directions"]["passed"],
                C0_original_S2=c0["guardrails_passed"],
                raw_relative_exceptions=old_unchanged,
                O4_actual=counts,
                O4_native_window_bounds=native[tag],
                O4_native_floor_ranges=floor_ranges[sc],
                O4_native_bin_verdicts=live_verdicts,
                O4_native_window_verdict="below"
                if "below" in live_verdicts
                else "ambiguous"
                if "ambiguous" in live_verdicts
                else "pass",
                O4_matched_six_window_bin_floor=floors[sc],
                O4_failed_bins=failures,
                O4_pass=not failures,
                R1_unchanged_with_O4=bool(c0["guardrails_passed"] and not failures),
                hypothetical_replace_only_R1=bool(
                    c0["absolute"]["passed"]
                    and all(old[k]["passed"] for k in old if k != "r1_directions")
                    and not failures
                ),
            )
        )
    write(
        out / "o4_guardrails.json",
        dict(
            scope="All 52 armed retained windows. Each 10 wall-second bin compared to the minimum of the same bin in the six preregistered baseline repeats in its scene. Final bin ends at the original window end.",
            fixed_pool=pools,
            floors=floors,
            native_pool_minimum_ranges=floor_ranges,
            comparison=old_new,
        ),
    )
    with (out / "o4_per_10_wall_seconds.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=bins[0])
        w.writeheader()
        w.writerows(bins)
    with (out / "o4_guardrails.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=old_new[0])
        w.writeheader()
        w.writerows(old_new)
    return len(old_new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    if os.environ.get(SWITCH) != "true":
        parser.error("Enable " + SWITCH + "=true for offline observation accounting")
    for tag in args.tags:
        row = audit_receipts(args.workspace, args.output, tag)
        print(
            tag,
            row["replay_new"],
            row["newly_known_with_later_online_confirmation"],
            row["known_unknown_disagreement_points"],
            flush=True,
        )
    if args.summary:
        print("Compared", summary(args.workspace, args.output), "windows")
