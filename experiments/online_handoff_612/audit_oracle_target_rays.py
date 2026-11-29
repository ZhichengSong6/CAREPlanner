"""Trace raw ToF geometry, valid-interval packets and map writes over one G5 token."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from audit_viewpoint_windows import RAW, FILTERED, PROVENANCE
from calibrate_tracking_envelope import save_json, sha
from local_chain_rays import CELL, ORIGIN, raw_cloud, ray_counts
from observation_gain import read
from oracle_exploration import native_parameters
from slow_motion_attribution import archive_case


def mapper_writers(rays, cell, p, crossings=None):
    """Apply the deployed finite-range, endpoint-guard and sample-lattice rules."""
    target = np.asarray(cell, dtype=int)
    start = np.column_stack([rays["origin_" + k] for k in "xyz"]).astype(float)
    end = np.column_stack([rays[k] for k in "xyz"]).astype(float)
    delta = end - start
    length = np.linalg.norm(delta, axis=1)
    valid = (np.isfinite(length) & (length >= p["ray_min_valid_range"])
             & (length <= p["ray_max_valid_range"]))
    if not np.any(valid):
        return [], []
    valid_rows = np.flatnonzero(valid)
    start, end, delta, length = (x[valid] for x in (start, end, delta, length))
    hit = rays["hit"][valid] != 0
    center = ORIGIN + CELL * target
    # Slab intersection removes rows for which no point can enter this cube.
    low, high = center - CELL/2, center + CELL/2
    moving = delta != 0
    a = np.divide(low-start, delta, out=np.full(delta.shape, -np.inf), where=moving)
    b = np.divide(high-start, delta, out=np.full(delta.shape, np.inf), where=moving)
    enter = np.maximum(0, np.minimum(a,b).max(axis=1))
    leave = np.minimum(1, np.maximum(a,b).min(axis=1))
    intersects = (leave >= enter) & np.all(moving | ((start >= low) & (start <= high)),axis=1)
    writers = []
    occupied = []
    for j in np.flatnonzero(intersects):
        def same_cell(point):
            offset = (point-ORIGIN)/CELL
            index = np.copysign(np.floor(np.abs(offset)+.5), offset).astype(int)
            return np.array_equal(index, target)
        if hit[j] and same_cell(end[j]):
            occupied.append(int(valid_rows[j]))
        limit = length[j]-p["ray_endpoint_guard_distance"] if hit[j] else length[j]
        direction = delta[j]/length[j]
        d = p["ray_free_start_range"]
        wrote_free = False
        while d < limit:
            if same_cell(start[j] + direction*d):
                writers.append(int(valid_rows[j]))
                wrote_free = True
                break
            d += p["ray_step"]
        segment_entry, segment_exit = enter[j]*length[j], leave[j]*length[j]
        if (crossings is not None and hit[j] and not same_cell(end[j])
                and segment_exit > segment_entry + 1e-10*length[j] and not wrote_free):
            reason = ("clipped_by_endpoint_guard" if segment_entry >= limit
                      else "no_sample_in_free_interval")
            crossings.append(dict(row=int(valid_rows[j]),reason=reason,
                entry_m=float(segment_entry),exit_m=float(segment_exit),free_end_m=float(limit),
                origin=start[j].tolist(),endpoint=end[j].tolist()))
    return writers, occupied


def token_packets(bag, begin, end):
    payloads = {RAW:{}, FILTERED:{}}
    sources = {}
    for topic, msg, _ in bag.read_messages(topics=[RAW,FILTERED,PROVENANCE]):
        if topic == PROVENANCE:
            info = json.loads(msg.data)
            t = int(info["fused_stamp_sec"])*10**9 + int(info["fused_stamp_nsec"])
            if begin <= t <= end:
                sources[t,info["ray_data_sha256"]] = {
                    int(s["sensor_id"]):int(s["source_stamp_sec"])*10**9 + int(s["source_stamp_nsec"])
                    for s in info["sources"]
                    if (s["source_stamp_sec"], s["source_stamp_nsec"])
                    == (s["tf_request_stamp_sec"], s["tf_request_stamp_nsec"])}
        else:
            t = msg.header.stamp.to_nsec()
            if begin <= t <= end and msg.header.frame_id.lstrip("/") == "base_link":
                payloads[topic][t,hashlib.sha256(msg.data).hexdigest()] = raw_cloud(msg)
    return payloads, sources


def inspect(root, out, tag):
    case, archive, _ = archive_case(root, tag)
    measured = read(out/(tag+"_directed.json"))
    if measured["archive_sha256"] != sha(archive):
        raise ValueError("Archived directed source mismatch")
    trace = next((case/"baseline/fixed/runtime/logs").glob("*/*/run/valid_interval_rays.jsonl"))
    records = [json.loads(line) for line in trace.read_bytes().splitlines() if line]
    sessions = []
    cell = measured["cell"]["index"]
    with ZipFile(archive) as z:
        params = native_parameters(z.read("logs/controlled.log").decode(errors="replace"))
        params = {k.split("/")[-1]:v for k,v in params.items()}
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            for s in measured["sessions"]:
                if not s["accepted"]:continue
                begin,end = s["begin_ns"],s["end_ns"]
                pairs,sources = token_packets(bag,begin,end)
                seen = set()
                physical_by_head = {}
                totals = Counter()
                evidence = []
                missing = []
                for row in records:
                    t = row["input_stamp_ns"]
                    if not begin <= t <= end or row.get("status") != "published":continue
                    raw_key = t,row["input_sha256"]
                    mapped_key = t,row["output_sha256"]
                    if raw_key not in sources or raw_key not in pairs[RAW] or mapped_key not in pairs[FILTERED]:
                        missing.append(t)
                        continue
                    raw,filtered = pairs[RAW][raw_key],pairs[FILTERED][mapped_key]
                    for head,stamp in sources[raw_key].items():
                        if (head,stamp) in seen or not begin <= stamp <= t:continue
                        seen.add((head,stamp))
                        physical_by_head.setdefault(head,[]).append((stamp,t))
                        def group(cloud):
                            source = cloud["source_stamp_sec"].astype(np.int64)*10**9+cloud["source_stamp_nsec"]
                            return np.flatnonzero((cloud["sensor_id"]==head)&(source==stamp))
                        rr,fr = group(raw),group(filtered)
                        raw_counts = ray_counts(raw[rr],head,cell)
                        filt_counts = ray_counts(filtered[fr],head,cell)
                        crossing = []
                        free,occupied = mapper_writers(filtered[fr],cell,params,crossing)
                        counts = dict(raw_aimed=raw_counts["source_rays"],raw_traversal=raw_counts["free_traversals"],
                            raw_hit=raw_counts["source_hits"],filtered_finite_traversal=filt_counts["free_traversals"],
                            filtered_hit=filt_counts["source_hits"],free_write_rows=len(free),occupied_write_rows=len(occupied),
                            clipped_by_endpoint_guard=sum(v["reason"]=="clipped_by_endpoint_guard" for v in crossing),
                            no_sample_in_free_interval=sum(v["reason"]=="no_sample_in_free_interval" for v in crossing))
                        totals.update(counts)
                        if any(counts.values()):
                            evidence.append(dict(fused_ns=t,source_ns=stamp,head=head,raw_sha256=raw_key[1],
                                filtered_sha256=mapped_key[1],free_rows=fr[free].tolist(),occupied_rows=fr[occupied].tolist(),
                                example_crossing=({**crossing[0],"row":int(fr[crossing[0]["row"]])} if crossing else None),
                                **counts))
                expected = {(head,stamp) for key,heads in sources.items() for head,stamp in heads.items()
                            if begin <= stamp <= key[0] <= end}
                coverage = {str(head):dict(count=len(frames),first_ns=min(stamp for stamp,_ in frames),
                              last_ns=max(stamp for stamp,_ in frames), last_fused_ns=max(t for _,t in frames))
                            for head,frames in sorted(physical_by_head.items())}
                sessions.append(dict(id=s["id"],token=s["token"],begin_ns=begin,end_ns=end,
                    raw_token_payloads=len(pairs[RAW]),unique_physical_head_frames=len(seen),
                    physical_head_coverage=coverage,original_head_frames_without_adapter_pair=len(expected-seen),
                    adapter_tokens_missing_archived_pair=sorted(set(missing)),totals=dict(totals),
                    native_first_known=s["target_first_known_snapshot"],verified_packets=s["raw_packet_proofs"],
                    packet_heads_with_target_support=evidence))
    result=dict(tag=tag,archive_sha256=measured["archive_sha256"],adapter_sha256=sha(trace),cell=cell,
        source="Source plus TF stamp, raw SHA and adapter input/output SHA on recorded payloads. Each physical head source is counted once. Free writers use the native 25 mm lattice on the adapted origin and endpoint.",sessions=sessions)
    save_json(out/(tag+"_target_rays.json"),result)
    print(tag,[s["totals"] for s in sessions],flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("tags",nargs="+")
    args=parser.parse_args()
    for tag in args.tags:inspect(args.workspace.resolve(),args.output.resolve(),tag)
