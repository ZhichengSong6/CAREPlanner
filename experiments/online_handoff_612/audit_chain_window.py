"""Independently join online D4 chain steps, issued trajectories and physical ToF returns."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

FOLDER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FOLDER / "src/care_visibility_cdf/scripts"))
from local_chain_rays import RAY_COUNTS, cell_center, cell_key, raw_cloud, ray_counts
from validate_visibility_oracle import (
    DEFAULT_JOINT_NAMES,
    DEFAULT_SENSOR_FRAMES,
    find_chain_joints,
    fk_transform,
    sensor_margin,
)
from urdf_parser_py.urdf import URDF
from attribute_envelope_evidence import ros_fields
from audit_mount_envelope import open_bag
from score_replacement_evidence import stamp_rows

RAW = "/care_planner/perception/task_tof_ray_observations"
SOURCE = "/care_planner/perception/tof_ray_observations/source_provenance"
SIGNED = "/care_planner/committed_trajectory"
AUDITED = "/care_planner/optimized_trajectory"
JOINTS = "/care_arm/joint_states"
CORNERS = np.stack(np.meshgrid(*[[-0.025, 0.025]] * 3), axis=-1).reshape(-1, 3)
FIELDS = (
    "request_id",
    "mode_epoch",
    "query_stamp_ns",
    "observation_token",
    "obligation_id",
    "cell",
)


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ns(row):
    return round(row["ros_s"] * 1e9)


def cell(value):
    values = value.split(",") if isinstance(value, str) else value
    if len(values) != 3:
        raise ValueError("Invalid target cell")
    return tuple(int(v) for v in values)


def identity(row):
    return tuple(
        cell(row[k])
        if k == "cell"
        else str(row[k])
        if k == "observation_token"
        else int(row[k])
        for k in FIELDS
    )


def source_key(row):
    return int(row["fused_stamp_sec"]) * 10**9 + int(row["fused_stamp_nsec"]), row[
        "ray_data_sha256"
    ]


def source_heads(row):
    if row["base_frame"].lstrip("/") != "base_link":
        raise ValueError("provenance_frame")
    heads = {}
    for s in row["sources"]:
        h = int(s["sensor_id"])
        t = int(s["source_stamp_sec"]) * 10**9 + int(s["source_stamp_nsec"])
        tf = int(s["tf_request_stamp_sec"]) * 10**9 + int(s["tf_request_stamp_nsec"])
        if (
            h in heads
            or not 0 <= h < 8
            or s["source_frame"].lstrip("/") != DEFAULT_SENSOR_FRAMES[h]
            or not 0 < t == tf
        ):
            raise ValueError("source_head_or_tf")
        heads[h] = (t, int(s["ray_count"]))
    return heads


class Schedules:
    """Preserve token, obligation and exact live blocked cells independently of chain claims."""

    def __init__(self, records):
        self.times = []
        self.values = []
        current = None
        for record in sorted(records, key=lambda e: (ns(e), e["monotonic_s"])):
            f, stage = record["fields"], record["stage"]
            new = current
            if stage == "scheduled":
                new = (
                    f["observation_token"],
                    int(f["obligation_id"]),
                    frozenset(cell_key(p) for p in f["points"]),
                )
            elif (
                stage == "unscheduled"
                and current
                and f.get("observation_token") == current[0]
            ):
                new = None
            elif (
                stage == "acquisition_published"
                and current
                and f.get("active_observation_token") != current[0]
            ):
                new = None
            if new != current:
                self.times.append(ns(record))
                self.values.append(new)
                current = new

    def active(self, t, key):
        i = bisect_right(self.times, t) - 1
        value = self.values[i] if i >= 0 else None
        return bool(
            value and value[0] == key[3] and value[1] == key[4] and key[5] in value[2]
        )

    def covers(self, start, end, key):
        return self.active(start, key) and all(
            self.active(t, key)
            for t in self.times[
                bisect_right(self.times, start) : bisect_right(self.times, end)
            ]
        )


def native_signatures(z):
    grants = defaultdict(list)
    events = defaultdict(list)
    for at, d in ros_fields(z, "candidate_replacement_grant"):
        if d.get("action") == "chain_event":
            events[(identity(d), int(d["step"]))].append((at, d))
        elif d.get("granted") == "1":
            grants[
                (int(d["request_id"]), int(d["mode_epoch"]), int(d["query_stamp_ns"]))
            ].append(at)
    verifier = defaultdict(list)
    for at, d in ros_fields(z, "verification_outcome"):
        verifier[int(d.get("raw_candidate_stamp_ns", 0))].append((at, d))
    admission = defaultdict(list)
    for at, d in ros_fields(z, "candidate_admission_status"):
        admission[int(d.get("raw_candidate_stamp_ns", 0))].append((at, d))
    audit_exec = {
        (int(d["audit_trajectory_stamp_ns"]), int(d["execution_stamp_ns"]))
        for _, d in ros_fields(z, "execution_audit_identity")
    }
    tokens = defaultdict(set)
    for _, d in ros_fields(z, "observation_candidate_identity"):
        tokens[int(d["raw_candidate_stamp_ns"])].add(d.get("observation_token"))
    tracker = defaultdict(list)
    for at, d in ros_fields(z, "tracker_summary"):
        key = int(d.get("execution_stamp_ns", 0))
        if key:
            tracker[key].append((at, d))
    return dict(
        grants=grants,
        events=events,
        raw=stamp_rows(z, "raw_candidate_trajectory"),
        raw_tokens=tokens,
        verification=verifier,
        admission=admission,
        audit_exec=audit_exec,
        tracker=tracker,
    )


def prove_signatures(key, number, native, wires, start, stop, end_window):
    raw_ids = {}
    confirmations = set()
    events = native["events"].get((key, number), [])
    for at, d in events:
        raw = int(d["raw_candidate_stamp_ns"])
        if raw and d["state"] in (
            "submitted",
            "committed",
            "completed",
            "rejected",
            "stopped",
            "ready",
        ):
            raw_ids.setdefault(
                raw, dict(plan_seq=int(d["plan_seq"]), first_native_receipt_ns=at)
            )
        if d["state"] == "committed":
            confirmations.add(
                (
                    raw,
                    int(d["audited_trajectory_stamp_ns"]),
                    int(d["execution_stamp_ns"]),
                )
            )
    signed = []
    verdicts = []
    admission = []
    for raw, source in raw_ids.items():
        admission.extend(
            dict(receipt_ns=at, **r) for at, r in native["admission"].get(raw, [])
        )
        for at, v in native["verification"].get(raw, []):
            audit = int(v.get("audited_trajectory_stamp_ns", 0))
            exec_ns = int(v.get("execution_stamp_ns", 0))
            raw_verified = raw in native["raw"] and native["raw_tokens"].get(raw) == {
                key[3]
            }
            audited = (
                audit in wires["audit"] and (audit, exec_ns) in native["audit_exec"]
            )
            dispatched = exec_ns in wires["signed"]
            checks = dict(
                raw_trajectory_and_token=raw_verified,
                verified_safe=v["result"] == "safe" and v["committed"] == "1",
                audited_trajectory_and_execution_identity=audited,
                committed_trajectory_in_bag=dispatched,
                inside_window=start <= at <= end_window
                and start <= exec_ns <= end_window,
            )
            ok = all(checks.values())
            item = dict(
                raw=raw,
                audited=audit,
                execution=exec_ns,
                verifier_ros_ns=at,
                result=v["result"],
                reason=v.get("failed_gate") or v.get("reason"),
                native_committed_event=(raw, audit, exec_ns) in confirmations,
                checks=checks,
                **source,
            )
            if ok and item["native_committed_event"]:
                receipt = wires["signed"][exec_ns]
                if receipt["receipt_ns"] > end_window:
                    item["checks"]["inside_window"] = False
                else:
                    tr = native["tracker"].get(exec_ns, [])
                    completion = next(
                        (
                            int(d["sample_ros_ns"])
                            for when, d in tr
                            if when <= end_window and d.get("complete") == "1"
                        ),
                        None,
                    )
                    abort = next(
                        (
                            int(d["sample_ros_ns"])
                            for when, d in tr
                            if when <= end_window and d.get("execution_aborted") == "1"
                        ),
                        None,
                    )
                    signed.append(
                        dict(
                            **item,
                            signed_wire=receipt,
                            aud_wire=wires["audit"][audit],
                            signed_after_chain_active=at > stop
                            or receipt["receipt_ns"] > stop,
                            tracker_first_ros_ns=min(
                                (
                                    when
                                    for when, d in tr
                                    if d.get("active") == "1" and when <= end_window
                                ),
                                default=None,
                            ),
                            tracker_completed_ns=completion,
                            tracker_aborted_ns=abort,
                        )
                    )
            verdicts.append(item)
    return dict(
        native_states=[dict(receipt_ns=a, **d) for a, d in events],
        verified_safe_commits=signed,
        verdicts=verdicts,
        admission=admission,
        native_commits_without_wire=[
            list(s)
            for s in sorted(
                confirmations
                - {(x["raw"], x["audited"], x["execution"]) for x in signed}
            )
        ],
    )


def geometry(robot, q, head, ijk):
    transform = fk_transform(robot[int(head)], dict(zip(DEFAULT_JOINT_NAMES, q)))
    return min(
        float(sensor_margin(p, transform, 50.0, 66.0, 0.20, 0.70)[0]) - 0.01
        for p in cell_center(ijk) + CORNERS
    )


def read_bag_index(bag):
    wires = {"audit": {}, "signed": {}}
    joints = {}
    provenance = {}
    duplicates = 0
    for topic, msg, receipt in bag.read_messages(
        topics=[SOURCE, SIGNED, AUDITED, JOINTS]
    ):
        at = receipt.to_nsec()
        if topic == SOURCE:
            d = json.loads(msg.data)
            key = source_key(d)
            if key in provenance:
                if provenance[key][1] != d:
                    raise ValueError("Conflicting source metadata at fused payload")
                duplicates += 1
            else:
                provenance[key] = (at, d)
        elif topic == JOINTS:
            q = dict(zip(msg.name, msg.position))
            if all(j in q for j in DEFAULT_JOINT_NAMES):
                joints[msg.header.stamp.to_nsec()] = (
                    at,
                    [q[j] for j in DEFAULT_JOINT_NAMES],
                )
        else:
            k = "signed" if topic == SIGNED else "audit"
            buf = io.BytesIO()
            msg.serialize(buf)
            stamp = msg.header.stamp.to_nsec()
            record = dict(
                receipt_ns=at,
                header_ns=stamp,
                payload_sha256=sha(buf.getvalue()),
                points=len(msg.points),
                joints=msg.joint_names,
            )
            if (
                stamp in wires[k]
                and wires[k][stamp]["payload_sha256"] != record["payload_sha256"]
            ):
                raise ValueError("Conflicting trajectory frame")
            wires[k].setdefault(stamp, record)
    return wires, joints, provenance, duplicates


def t_event(rows, name):
    return next((p for p in rows if p["event"] == "local_chain_" + name), None)


def define_chains(log, native, wires, windows, robot, joints, schedules):
    result, steps = {}, []
    region_events = [x for x in log if x["event"] == "local_chain_live_blocker_region"]
    opened = [
        x
        for x in log
        if x["event"] == "local_chain_opened" and windows[0] <= ns(x) <= windows[1]
    ]
    for op in opened:
        k = identity(op)
        all_rows = [
            r
            for r in log
            if r.get("request_id") == k[0]
            and r["event"].startswith("local_chain_")
            and all(f in r for f in FIELDS)
            and identity(r) == k
        ]
        if k in result:
            raise ValueError("Reopened identical request")
        grants = native["grants"].get(k[:3], [])
        start = int(op.get("step_started_ros_ns", ns(op)))
        end_row = t_event(all_rows, "finished")
        stop_row = t_event(all_rows, "stop_requested")
        stopped = [
            t
            for (key, i), v in native["events"].items()
            if key == k
            for t, d in v
            if d["state"] in ("stopped", "rejected")
        ]
        end = (
            int(end_row.get("activity_ended_ros_ns", ns(end_row)))
            if end_row
            else (ns(stop_row) if stop_row else min(stopped, default=windows[1]))
        )
        invalidated = (end_row or {}).get("token_invalidated_ros_ns")
        stop = min(end, int(invalidated) if invalidated else windows[1], windows[1])
        known = bool(
            grants
            and k[5] in {cell_key(p) for p in op["real_blocker_points"]}
            and schedules.active(start, k)
        )
        key_fields = dict(zip(FIELDS, k))
        chain = dict(
            **key_fields,
            opened_ros_ns=start,
            activity_ended_ros_ns=stop,
            identity_in_native_grant_and_published_target=known,
            grant_csv_ros_ns=grants,
            active_end_native_reasons=[
                d["reason"]
                for (key, i), v in native["events"].items()
                if key == k
                for t, d in v
                if d["state"] == "stopped"
            ],
            ended_reason=(end_row or stop_row or {}).get("reason"),
            token_invalidated_ros_ns=invalidated,
            end_censored=end_row is None and not stopped,
            real_blocker_points=op["real_blocker_points"],
            steps=[],
            endpoint_witnesses=[],
        )
        result[k] = chain
        starts = {1: start}
        for r in all_rows:
            if r["event"] == "local_chain_native_ready":
                num = int(r.get("active_step", int(r["native"]["step"]) + 1))
                if num > int(r["native"]["step"]):
                    starts[num] = int(r.get("step_started_ros_ns", ns(r)))
        for num, begin in sorted(starts.items()):
            end_step = min(starts.get(num + 1, stop), stop)
            step_rows = [r for r in all_rows if int(r.get("step", 0)) == num]
            proposed = t_event(step_rows, "proposal")
            sent = t_event(step_rows, "sent_chain_step")
            measured = t_event(step_rows, "step_measurement")
            empty = t_event(step_rows, "target_present_no_candidate")
            head = int(proposed["selected"]["sensor"]) if proposed else None
            out = dict(
                request_id=k[0],
                step=num,
                start_ros_ns=begin,
                end_ros_ns=end_step,
                selected_head=head,
                proposal=proposed.get("selected") if proposed else None,
                proposal_ros_ns=ns(proposed) if proposed else None,
                rejected_geometry=empty.get("candidate_evidence") if empty else None,
                terminal_measurement=measured,
                counts_all_selected=dict.fromkeys(RAY_COUNTS, 0),
                per_head={},
                verified_source_frames=0,
                verified_fused_packets=0,
                endpoint_witnesses=[],
                **prove_signatures(k, num, native, wires, windows[0], stop, windows[1]),
            )
            for line, kind, stamp_name, q_name, g_name in (
                (sent, "start", "seed_stamp_ns", "seed_q", "start_margin_m"),
                (measured, "end", "measured_stamp_ns", "end_q", "end_margin_m"),
            ):
                if not line or head is None:
                    continue
                stamp = int(line[stamp_name])
                xy = joints.get(stamp)
                stated = float(line[g_name])
                q0 = np.asarray(line[q_name], float)
                g = geometry(robot, q0, head, k[5])
                out[kind + "_G"] = dict(
                    logged_m=stated,
                    FK_replay_m=g,
                    joint_header_ns=stamp,
                    raw_joint_receipt_ns=xy[0] if xy else None,
                    raw_q_inf_error_rad=float(np.max(abs(q0 - xy[1]))) if xy else None,
                    raw_joint_FK_m=geometry(robot, xy[1], head, k[5]) if xy else None,
                )
            if sent and head is not None:
                out["target_G"] = dict(
                    logged_m=sent["target_margin_m"],
                    FK_replay_m=geometry(robot, sent["q_target"], head, k[5]),
                )
            chain["steps"].append(out)
            steps.append((k, out))
    return result, steps, region_events


def add_counts(totals, counts):
    for key, value in counts.items():
        totals[key] = totals.get(key, 0) + value


def collect_rays(bag, provenance, schedules, chains, steps, requested, window):
    """Join raw packet, source frame & TF, current token, and measured path before crediting a ray."""
    seen_frames = set()
    per_step_frames = set()
    source_packets = set()
    missing = Counter()
    packets = Counter()
    live_totals = defaultdict(Counter)
    token_hits = []
    for _, msg, at in bag.read_messages(topics=[RAW]):
        receipt = at.to_nsec()
        if not window[0] <= receipt <= window[1]:
            continue
        packets["raw_in_window"] += 1
        key = (msg.header.stamp.to_nsec(), sha(msg.data))
        if key in source_packets:
            packets["duplicate_fusion"] += 1
            continue
        source_packets.add(key)
        if key not in provenance:
            missing["provenance"] += 1
            continue
        received, meta = provenance[key]
        available = max(receipt, received, key[0])
        if available > window[1]:
            missing["provenance_after_window"] += 1
            continue
        if msg.header.frame_id.lstrip("/") != "base_link":
            missing["frame"] += 1
            continue
        sources = source_heads(meta)
        rays = raw_cloud(msg)
        stamps = (
            rays["source_stamp_sec"].astype(np.int64) * 10**9
            + rays["source_stamp_nsec"]
        )
        packets["verified_fusions"] += 1
        for h, (when, n) in sources.items():
            if not window[0] <= when <= key[0]:
                continue
            ix = np.flatnonzero((rays["sensor_id"] == h) & (stamps == when))
            if len(ix) != n:
                missing["head_row_count"] += 1
                continue
            if not len(ix):
                continue
            group = rays[ix]
            i = bisect_right(schedules.times, when) - 1
            state = schedules.values[i] if i >= 0 else None
            if not state or requested not in state[2]:
                continue
            token, obligation, _ = state
            live = (0, 0, 0, token, obligation, requested)
            if not schedules.covers(when, available, live):
                continue
            if (token, h, when) not in seen_frames:
                seen_frames.add((token, h, when))
                observed = ray_counts(group, -1, requested)
                add_counts(live_totals[token], observed)
                if observed["source_hits"]:
                    token_hits.append(
                        dict(
                            token=token,
                            obligation_id=obligation,
                            head=h,
                            source_ns=when,
                            fusion_ns=key[0],
                            source_payload_sha256=key[1],
                            available_ns=available,
                            endpoint_count=observed["source_hits"],
                        )
                    )
                live_totals[token]["verified_head_frames"] += 1
            for chain_key, step in steps:
                if (
                    chain_key[3] != token
                    or chain_key[4] != obligation
                    or chain_key[5] != requested
                ):
                    continue
                if not (
                    step["start_ros_ns"] <= when and available <= step["end_ros_ns"]
                ):
                    continue
                frame = (chain_key, step["step"], h, when)
                if (
                    frame in per_step_frames
                    or not chains[chain_key][
                        "identity_in_native_grant_and_published_target"
                    ]
                ):
                    continue
                per_step_frames.add(frame)
                sid = step["selected_head"]
                counts = ray_counts(group, sid if sid is not None else -1, requested)
                add_counts(step["counts_all_selected"], counts)
                head = step["per_head"].setdefault(str(h), {})
                add_counts(head, counts)
                head["frames"] = head.get("frames", 0) + 1
                step["verified_source_frames"] += 1
                step.setdefault("_fusions", set()).add(key)
                if counts["source_hits"]:
                    coord = np.column_stack([group[k] for k in "xyz"])
                    origin = np.column_stack([group["origin_" + k] for k in "xyz"])
                    distances = np.linalg.norm(coord - origin, axis=1)
                    eligible = np.flatnonzero(
                        np.isfinite(coord).all(axis=1)
                        & np.isfinite(distances)
                        & (distances >= 0.05)
                        & (distances <= 1.5)
                        & (group["hit"] == 1)
                    )
                    j = next(j for j in eligible if cell_key(coord[j]) == requested)
                    step["endpoint_witnesses"].append(
                        dict(
                            head=h,
                            source_ns=when,
                            fusion_ns=key[0],
                            source_payload_sha256=key[1],
                            row=int(ix[j]),
                            origin=origin[j].tolist(),
                            endpoint=coord[j].tolist(),
                            bag_received_ns=receipt,
                            provenance_received_ns=received,
                        )
                    )
    for k, st in steps:
        st["verified_fused_packets"] = len(st.pop("_fusions", ()))
        chains[k]["endpoint_witnesses"].extend(st["endpoint_witnesses"])
    return dict(
        packets=dict(packets),
        unverified=dict(missing),
        by_live_target_token=dict(live_totals),
        endpoint_packets_in_live_target_tokens=token_hits,
    )


def audit(case, tag, out):
    from observation_gain import write

    record = read(case / "baseline/runs" / (tag + ".json"))
    if (
        record["status"] != "COMPLETE"
        or record["actual_environment"].get("CARE_LOCAL_OBSERVATION_CHAIN") != "true"
    ):
        raise ValueError("Completed D4 treatment required")
    wanted = cell(record["actual_environment"]["CARE_LOCAL_OBSERVATION_CHAIN_CELL"])
    rt = case / "baseline/fixed/runtime"
    (archive,) = rt.glob("*live_" + tag + ".zip")
    if sha(archive.read_bytes()) != record["result"]["archive_sha256"]:
        raise ValueError("Unsigned archive")
    w = record["result"]["benchmark_window"]
    window = (int(w["start_ros_ns"]), int(w["end_ros_ns"]))
    if not w["valid"]:
        raise ValueError("Window not armed")
    trace = rt / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
    recs = [json.loads(l) for l in trace.open()]
    schedules = Schedules(recs)
    urdf = rt / "src/arm_description/urdf/Arm.urdf"
    if not urdf.is_file():
        urdf = (
            Path(record["runtime_manifest"]).parents[3]
            / "baseline/fixed/runtime/src/arm_description/urdf/Arm.urdf"
        )
    if not urdf.is_file():
        raise ValueError("Optical URDF missing")
    signature = (
        read(case / "baseline/versions" / tag / "runtime_sha256.json")
        if (case / "baseline/versions" / tag / "runtime_sha256.json").is_file()
        else read(Path(record["runtime_manifest"]))
    )
    if sha(urdf.read_bytes()) != signature["runtime/src/arm_description/urdf/Arm.urdf"]:
        raise ValueError("Optics identity differs")
    model = URDF.from_xml_file(str(urdf))
    robot = {
        i: find_chain_joints(model, "base_link", name)
        for i, name in enumerate(DEFAULT_SENSOR_FRAMES)
    }
    with ZipFile(archive) as z:
        native = native_signatures(z)
        raw_log = z.read("run/projector_traces/candidate_replacement.jsonl")
        log = [json.loads(l) for l in raw_log.splitlines()]
        raw_bag = z.read("run/geometry_observations.bag")
    with open_bag(raw_bag) as bag:
        wires, joints, proof, dup = read_bag_index(bag)
        chains, steps, regions = define_chains(
            log, native, wires, window, robot, joints, schedules
        )
        raw = collect_rays(bag, proof, schedules, chains, steps, wanted, window)
    if raw["packets"].get("raw_in_window", 0) <= 0:
        raise ValueError("Original raw topic was absent from the qualified window")
    O2 = {
        (v["raw"], v["audited"], v["execution"])
        for k, step in steps
        if chains[k]["identity_in_native_grant_and_published_target"]
        for v in step["verified_safe_commits"]
        if not v["signed_after_chain_active"]
    }
    during_step = {
        (s["source_payload_sha256"], s["fusion_ns"])
        for k, step in steps
        for s in step["endpoint_witnesses"]
    }
    matching = [
        h
        for h in raw["endpoint_packets_in_live_target_tokens"]
        if any(
            c["identity_in_native_grant_and_published_target"]
            and c["observation_token"] == h["token"]
            and c["obligation_id"] == h["obligation_id"]
            and c["opened_ros_ns"] <= h["source_ns"]
            for c in chains.values()
        )
    ]
    O3 = {(h["source_payload_sha256"], h["fusion_ns"]) for h in matching}
    after_commit = {
        (h["source_payload_sha256"], h["fusion_ns"])
        for h in matching
        if any(
            k[3] == h["token"]
            and k[4] == h["obligation_id"]
            and not v["signed_after_chain_active"]
            and v["signed_wire"]["receipt_ns"] <= h["source_ns"]
            for k, st in steps
            for v in st["verified_safe_commits"]
        )
    }
    result = dict(
        tag=tag,
        cell=wanted,
        window_ros_ns=window,
        archive_sha256=record["result"]["archive_sha256"],
        bag_sha256=sha(raw_bag),
        observation_log_sha256=sha(trace.read_bytes()),
        chain_log_sha256=sha(raw_log),
        optical_sha256=sha(urdf.read_bytes()),
        native_grants_in_window=sum(
            window[0] <= at <= window[1]
            for times in native["grants"].values()
            for at in times
        ),
        genuine_regions_containing_cell=[
            r
            for r in regions
            if r["requested_cell_present"] and window[0] <= ns(r) <= window[1]
        ],
        chain_openings=len(chains),
        O2=len(O2),
        O3=len(O3),
        O3_during_active_step=len(during_step),
        O3_after_matching_safe_issue=len(after_commit),
        source=raw,
        chains=list(chains.values()),
        all_source_provenance_duplicates=dup,
    )
    write(out / "audits" / (tag + ".json"), result)
    print(
        tag,
        "chain",
        len(chains),
        "O2",
        len(O2),
        "O3",
        len(O3),
        "raw",
        raw["packets"],
        "unverified",
        raw["unverified"],
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    a = parser.parse_args()
    audit(a.case.resolve(), a.tag, a.output.resolve())
