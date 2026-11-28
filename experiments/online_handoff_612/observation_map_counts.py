"""Check native confidence-map packet ordinals and whole-grid counters against real ToF updates."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import json
from pathlib import Path
import os
from zipfile import ZipFile

import numpy as np

from attribute_envelope_evidence import ros_fields
from observation_gain import (
    INF,
    PRIOR_TOPIC,
    RAY_TOPIC,
    STUDY,
    SWITCH,
    open_bag,
    read,
    replay,
    scene_paths,
    sha,
    write,
)


def signature(p):
    delta = np.column_stack(
        [p[k].astype(float) - p["origin_" + k].astype(float) for k in "xyz"]
    )
    dist = np.linalg.norm(delta, axis=1)
    good = (
        (p["sensor_id"] >= 0)
        & (p["sensor_id"] < 8)
        & np.isfinite(dist)
        & (dist >= 0.05)
        & (dist <= 1.5)
    )
    return (
        int(np.sum(good)),
        int(np.sum(good & (p["hit"] != 0))),
        int(np.sum(good & (p["hit"] == 0))),
    )


def completed_map_bounds(
    potential_known, actual_known, possible_new_roi, remaining_roi
):
    # The native mapper can consume any subset of the complete valid-ray stream.
    # The whole-grid discrepancy bounds how many potential ROI gains it can omit.
    if actual_known > potential_known:
        return None
    missing = potential_known - actual_known
    return max(0, possible_new_roi - missing), min(remaining_roi, possible_new_roi)


def native_audit(workspace, out, tag, evaluation=None):
    case, rt, _, c0 = scene_paths(workspace, tag, evaluation)
    with ZipFile(next(rt.glob("*RESULT*.zip"))) as z:
        native = list(ros_fields(z, "e3_summary"))
        data = z.read("run/geometry_observations.bag")
        map_summary_sha = sha(z.read("run/e3_summary.csv"))
    if sha(data) != c0["bag_sha256"]:
        raise ValueError("C0 and native counters refer to different source bags")
    timing = []
    headers = []
    signatures = []
    bag_ids = set()
    packet_hashes = []
    weak_prior = None
    with open_bag(data) as bag:
        for topic, m, r in bag.read_messages(topics=[PRIOR_TOPIC, RAY_TOPIC]):
            if topic == PRIOR_TOPIC:
                prior_grid = replay.array(m)
                weak_prior = int(
                    np.sum(
                        (prior_grid["confidence"] > 1e-4)
                        & (prior_grid["confidence"] <= 0.5)
                    )
                )
                continue
            header = m.header.stamp.to_nsec()
            headers.append(header)
            digest = sha(m.data)
            packet_hashes.append(digest)
            bag_ids.add((header, digest))
            timing.append(max(header, r.to_nsec()))
            signatures.append(signature(replay.array(m)))
    if (
        timing != sorted(timing)
        or not timing
        or len(timing) != c0["unknown_distance"]["source"]["input_packets"]
    ):
        raise ValueError(
            "Received rays are not ordered according to the retained source"
        )
    with np.load(out / "voxel_ledger" / (tag + ".npz")) as l, np.load(
        out / "task_roi.npz"
    ) as g:
        prior, first, edges, roi = (
            l["initial_map_known"],
            l["first_tof_known_ros_ns"],
            l["boundary_ros_ns"],
            g["roi"],
        )
    # Cumulative source count indexed by the mapper's native completed-packet ordinal.
    seconds = sorted(first[~prior & (first < INF)].tolist())
    prior_count = int(np.sum(prior))
    roi_times = sorted(first[roi & ~prior & (first < INF)].tolist())
    checkpoints = []
    anomalies = []
    previous = 0
    previous_good = -1
    duplicates = bool(np.any(np.diff(timing) == 0))
    adapters = list(
        rt.glob("logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl")
    )
    if len(adapters) > 1:
        raise ValueError("Ambiguous adapter logs")
    emitted = []
    if adapters:
        with adapters[0].open() as source:
            emitted = [
                (int(q["input_stamp_ns"]), q["output_sha256"])
                for q in map(json.loads, source)
                if q["status"] == "published"
            ]
    fallback = None
    if not adapters:
        # The retained 611 obstacle window predates retention of its adapter log.
        # The archived adapter preserves its input stamp and can publish at most
        # once per callback. Matching the whole native forward and output stamp
        # multisets proves capture completeness, including duplicate stamps.
        record = read(case / "baseline/runs" / (tag + ".json"))
        signature_path = Path(record["runtime_manifest"])
        deployed = read(signature_path)["runtime/scripts/valid_ray_node.py"]
        audited_adapter = (
            workspace
            / STUDY.parent
            / "baseline/fixed/runtime/scripts/valid_ray_node.py"
        )
        digest = sha(audited_adapter.read_bytes())
        rate_csv = workspace / STUDY / "612_round3/c0_tof_clock_rates.csv"
        with rate_csv.open() as fp:
            gate_meta = next(x for x in csv.DictReader(fp) if x["tag"] == tag)
        gate = rate_csv.parent / gate_meta["sensor_gate_trace"]
        if sha(gate.read_bytes()) != gate_meta["sensor_gate_sha256"]:
            raise ValueError("Gate SHA differs from historical report")
        with gate.open() as fp:
            forwarded = [
                int(x["stamp_ns"])
                for x in map(json.loads, fp)
                if x["event"] == "forwarded"
            ]
        audited = "d4565096d5cefedd9cce6c134d6a77f838bcef4b632b099dc5d32b3ce04b474b"
        matched = deployed == digest == audited and Counter(forwarded) == Counter(
            headers
        )
        fallback = dict(
            source=str(gate),
            sha256=gate_meta["sensor_gate_sha256"],
            deployed_adapter_sha256=deployed,
            checked_native_forwarded_multiset=matched,
            forwarded=len(forwarded),
            stored=len(headers),
        )
        if matched:
            emitted = list(zip(headers, packet_hashes))
    emitted_stamps = sorted(t for t, _ in emitted)
    by_signature = {}
    for h, sig in zip(headers, signatures):
        by_signature.setdefault(sig, []).append(h)
    for h in by_signature.values():
        h.sort()
    missing_outputs = sorted(set(emitted) - bag_ids)
    missing_from = min((t for t, _ in missing_outputs), default=INF)
    source_order_verified = bool(
        emitted
        and bag_ids.issubset(set(emitted))
        and weak_prior == 0
        and c0["unknown_distance"]["source"]["longest_possible_free_age_s"]
        < c0["unknown_distance"]["source"]["free_confidence_lifetime_s"]
    )
    # The earliest physical source time for a cell cannot precede the smallest
    # source stamp from its first-arrival bucket onward, even with reordered bags.
    suffix = np.minimum.accumulate(np.asarray(headers)[::-1])[::-1]
    finite = ~prior & (first < INF)
    first_possible = np.full(len(first), INF, np.int64)
    first_possible[finite] = suffix[np.searchsorted(timing, first[finite], side="left")]
    potential_all = np.sort(first_possible[finite])
    potential_roi = np.sort(first_possible[finite & roi])
    remaining_roi = int(np.sum(roi & ~prior))
    live = []
    actual_total_matches = 0
    for receipt, n in native:
        k = int(n["ray_packet_count"])
        if k < previous:
            raise ValueError("Online mapper reset within a retained run")
        previous = k
        if k > len(timing):
            anomalies.append(
                dict(
                    receipt_ns=receipt,
                    issue="ordinal_beyond_captured_ray_stream",
                    ordinal=k,
                )
            )
            continue
        end = timing[k - 1] if k else -1
        predicted_total = prior_count + bisect_right(seconds, end)
        actual_total = int(n["known_free"]) + int(n["known_occupied"])
        actual_sig = tuple(
            int(n[key])
            for key in ["last_ray_count", "last_hit_ray_count", "last_no_hit_ray_count"]
        )
        sig = signatures[k - 1] if k else (0, 0, 0)
        cells_total = actual_total + int(n["unknown"])
        actual_total_matches += int(
            actual_total == predicted_total and edges[0] <= receipt <= edges[-1]
        )
        if (
            source_order_verified
            and receipt < missing_from
            and k <= len(emitted_stamps)
            and not int(n["ray_decode_failure_count"])
        ):
            # The last native packet has a measured (valid, hit, no-hit) vector.
            # All its possible physical headers are bounded by the kth submitted
            # header and the native subscriber receipt, even with dropped callbacks.
            possible_headers = by_signature.get(actual_sig, [])
            left = bisect_left(possible_headers, emitted_stamps[k - 1]) if k else 0
            right = bisect_right(possible_headers, receipt) if k else 0
            earliest_header = (
                (possible_headers[left] if left < right else emitted_stamps[k - 1])
                if k
                else 0
            )
            latest_header = (
                (possible_headers[right - 1] if left < right else receipt) if k else -1
            )
            possible_grid = prior_count + int(
                np.searchsorted(potential_all, latest_header, side="right")
            )
            possible_roi = int(
                np.searchsorted(potential_roi, latest_header, side="right")
            )
            bounds = completed_map_bounds(
                possible_grid, actual_total, possible_roi, remaining_roi
            )
            if bounds is not None:
                # Integration of k distinct forwarded messages cannot occur before
                # the kth earliest emitted header. The subscriber receipt is an upper
                # bound on when this native state was reported.
                live.append(
                    (
                        earliest_header,
                        receipt,
                        bounds[0],
                        bounds[1],
                        k,
                        actual_total,
                        possible_grid,
                    )
                )
        matches = (
            actual_total == predicted_total
            and sig == actual_sig
            and cells_total == len(first)
            and int(n["ray_decode_failure_count"]) == 0
        )
        if not matches:
            anomalies.append(
                dict(
                    receipt_ns=receipt,
                    ordinal=k,
                    actual_total=actual_total,
                    expected_total=predicted_total,
                    actual_sig=actual_sig,
                    ray_sig=sig,
                    grid_cells=cells_total,
                    decode_failures=n["ray_decode_failure_count"],
                )
            )
        else:
            previous_good = k
        checkpoints.append((receipt, k, bisect_right(roi_times, end), bool(matches)))
    raw = read(out / "o4_windows" / (tag + ".json"))
    earliest = np.r_[edges[0], raw["clock"]["edge_ros_before_ns"], edges[-1]].astype(
        np.int64
    )
    latest = np.r_[edges[0], raw["clock"]["edge_ros_after_ns"], edges[-1]].astype(
        np.int64
    )
    ns = [v[0] for v in checkpoints]
    prog = []
    # Counts immediately before/after each wall boundary from native summaries. The
    # stamps are subscriber receipts, so they witness reported progress (not an
    # attested ROS publication timestamp for each voxel).
    for lower, upper in zip(earliest, latest):
        a = bisect_right(ns, lower) - 1
        b = bisect_left(ns, upper)
        if a < 0 or b >= len(checkpoints):
            prog.append(None)
            continue
        left = checkpoints[a]
        right = checkpoints[b]
        prog.append(
            dict(
                left_receipt_ns=left[0],
                left_packet_ordinal=left[1],
                left_roi_gains=left[2],
                right_receipt_ns=right[0],
                right_packet_ordinal=right[1],
                right_roi_gains=right[2],
                endpoint_counters_match=bool(left[3] and right[3]),
            )
        )
    bounded = []
    for i, (a, b) in enumerate(zip(prog, prog[1:])):
        if (
            not a
            or not b
            or not a["endpoint_counters_match"]
            or not b["endpoint_counters_match"]
        ):
            bounded.append(None)
            continue
        bounded.append(
            dict(
                bin=i + 1,
                lower=max(0, b["left_roi_gains"] - a["right_roi_gains"]),
                upper=b["right_roi_gains"] - a["left_roi_gains"],
            )
        )
    cut_bounds = []
    for lower, upper in zip(earliest, latest):
        observed_before = [s for s in live if s[1] <= lower]
        observed_after = [s for s in live if s[0] >= upper]
        if not observed_before or not observed_after:
            cut_bounds.append(None)
            continue
        at_least = max(observed_before, key=lambda s: s[2])
        at_most = min(observed_after, key=lambda s: s[3])
        physical_upper = (
            int(np.searchsorted(potential_roi, upper, side="right"))
            if upper < missing_from
            else remaining_roi
        )
        max_known = min(physical_upper, at_most[3])
        if at_least[2] > max_known:
            raise ValueError("Contradiction in cumulative native area bounds")
        cut_bounds.append(
            dict(
                lower=at_least[2],
                upper=max_known,
                physical_ray_upper=physical_upper,
                lower_native_witness=at_least,
                upper_native_witness=at_most,
            )
        )
    cross = [
        dict(
            bin=i + 1,
            lower=max(0, b["lower"] - a["upper"]),
            upper=b["upper"] - a["lower"],
        )
        if a and b
        else None
        for i, (a, b) in enumerate(zip(cut_bounds, cut_bounds[1:]))
    ]
    checks_in_window = [p for p in checkpoints if edges[0] <= p[0] <= edges[-1]]
    result = dict(
        tag=tag,
        summary_sha256=map_summary_sha,
        bag_sha256=c0["bag_sha256"],
        raw_packets=len(timing),
        same_availability_stamps=duplicates,
        first_mapper_count=checkpoints[0][1],
        last_checked_native_ordinal=previous_good,
        records=len(native),
        in_window_records=len(checks_in_window),
        in_window_agreements=sum(p[3] for p in checks_in_window),
        all_checked_counter_agreements=sum(p[3] for p in checkpoints),
        anomalies=anomalies,
        edge_native_witnesses=prog,
        native_reported_bin_sensitivity=bounded,
        raw_packet_ordinal_global_known_count_agreements_in_window=actual_total_matches,
        complete_possible_inputs=dict(
            native_gate_fallback=fallback,
            adapter=str(adapters[0]) if adapters else None,
            adapter_sha256=sha(adapters[0].read_bytes()) if adapters else None,
            published=len(emitted),
            unique_published=len(set(emitted)),
            unique_bag_rays=len(bag_ids),
            all_bag_ids_in_emitted=bool(emitted and bag_ids.issubset(set(emitted))),
            initial_cells_between_E3_and_VBC_confidence_thresholds=weak_prior,
            first_unrecorded_published_unique_ray_ros_ns=None
            if missing_from == INF
            else missing_from,
            uncovered_total_unique=len(missing_outputs),
        ),
        native_grid_and_source_bin_bounds=cross,
        native_grid_and_source_boundary_witnesses=cut_bounds,
        bound_method="Given the initial map and the complete set of adapter-published ray payloads through a native snapshot, the possible grid covers every actual map acquisition. If the online grid has N fewer known cells, no more than N of those possible ROI gains are absent. Native cumulative updates must be later than the kth earliest emitted header; a received report predates its subscriber receipt. Monotonicity over the verified validity lifetime brackets the actual ROI at both wall boundaries, independent of bag transport and individual packet drops. No bound is asserted without the full recorded input set.",
        method="Pair native completed-packet ordinal with retained source order starting at counter zero. Compare whole-map known_free+known_occupied, total grid count, decode status and hit/no-hit signature at every native summary. Query agreement corroborates aggregate uptake; per-cell live states remain limited to VBC query subsets. Boundary intervals refer to ROS receipt of live summary, and can span multiple integrated packets.",
    )
    write(out / "o4_native_map" / (tag + ".json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    if os.environ.get(SWITCH) != "true":
        p.error("Enable " + SWITCH + "=true for offline native map verification")
    for tag in a.tags:
        r = native_audit(a.workspace, a.output, tag)
        print(tag, r["in_window_records"], r["in_window_agreements"], flush=True)
