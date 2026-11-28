"""Join replacement returns to published tokens, native raw identities, final approval and measured ToF."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import io
from itertools import chain
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from attribute_envelope_evidence import ros_fields
from replay_replacement_contract import classify_proposal


def stamp_rows(archive, name):
    with archive.open("run/" + name + ".csv") as stream:
        return {int(line.split(b",", 3)[2]) for line in stream if line[:1].isdigit()}


def raw_publications(trial, tag):
    folder = trial / "baseline/fixed/runtime/outputs/cdf_model_ab" / (tag + "_ros_logs")
    rows = {}
    logs = {
        p.resolve() for p in folder.glob("*/rosout.log*") if p.parent.name != "latest"
    }
    frozen = trial / "native_tracker_events.log"
    if frozen.is_file():
        logs.add(frozen)
    for path in sorted(logs):
        with path.open(errors="replace") as stream:
            for line in stream:
                if "[REPLACEMENT_DIRECTION_RAW]" not in line:
                    continue
                t, _, text = line.partition(" ")
                try:
                    ns = round(float(t) * 1e9)
                except ValueError:
                    continue
                fields = dict(
                    p.split("=", 1)
                    for p in text.split("[REPLACEMENT_DIRECTION_RAW]", 1)[1].split()
                    if "=" in p
                )
                raw = int(fields["raw_candidate_stamp_ns"])
                key = (
                    fields["observation_token"],
                    fields["candidate_observation_token"],
                    int(fields["mode_epoch"]),
                    int(fields["plan_seq"]),
                )
                if raw in rows and rows[raw]["identity"] != key:
                    raise ValueError(
                        "Native source reused a raw stamp with different ownership"
                    )
                rows[raw] = dict(ros_ns=ns, identity=key)
    return rows


def active_tenure(trace, terminal, end_ns):
    token = terminal["new_token"]
    points = terminal.get("application_points", terminal["points"])
    expected = np.asarray(terminal["selected_joint_candidate"])
    selected = terminal["selected_sensor_id"]
    candidates = []
    for i, d in enumerate(trace):
        f = d["fields"]
        if (
            d["stage"] == "scheduled"
            and f["observation_token"] == token
            and d["monotonic_s"] <= terminal["monotonic_s"]
            and (
                d["monotonic_s"] >= terminal["generation_started_wall"]
                and f.get("sensor") == selected
                and f.get("obligation_id") == terminal.get("obligation_id")
                and np.array_equal(f["q_vis"], expected)
            )
        ):
            candidates.append(i)
    if len(candidates) != 1 or token == terminal["old_token"]:
        return None
    start = candidates[0]
    for d in trace[start + 1 :]:
        f = d["fields"]
        if (
            d["stage"] == "scheduled"
            and f.get("observation_token") != token
            or d["stage"] == "unscheduled"
            and f.get("observation_token") == token
            or d["stage"] == "acquisition_published"
            and f.get("active_observation_token") != token
        ):
            end_ns = min(end_ns, round(d["ros_s"] * 1e9))
            break
    return round(trace[start]["ros_s"] * 1e9), end_ns, points


def eligible_commits(applied, life, raws, candidates, audits, issued, verdicts):
    token = applied["new_token"]
    start, end, _ = life
    epoch = int(applied["mode_epoch"])
    matching = {
        raw: item
        for raw, item in raws.items()
        if start <= item["ros_ns"] < end
        and item["identity"][:3] == (token, token, epoch)
        and raw in candidates
    }
    safe = []
    rejected = []
    for receipt, v in verdicts:
        raw = int(v["raw_candidate_stamp_ns"])
        if raw not in matching or not start <= receipt < end:
            continue
        exec_id = int(v["execution_stamp_ns"])
        audit = int(v["audited_trajectory_stamp_ns"])
        if (
            v["result"] == "safe"
            and v["committed"] == "1"
            and exec_id in issued
            and audit in audits
        ):
            safe.append(
                dict(
                    raw_stamp_ns=raw,
                    audited_stamp_ns=audit,
                    execution_stamp_ns=exec_id,
                    verdict_ros_ns=receipt,
                    plan_seq=matching[raw]["identity"][3],
                    mode_epoch=epoch,
                )
            )
        elif v["committed"] == "0":
            rejected.append(
                dict(
                    raw_stamp_ns=raw,
                    result=v["result"],
                    reason=v.get("failed_gate") or v.get("reason") or v["result"],
                )
            )
    return safe, rejected, sorted(matching)


def grid_index(point):
    return tuple(
        np.floor((np.asarray(point) - [-0.95, -0.95, 0.0]) / 0.05 + 0.5)
        .astype(int)
        .tolist()
    )


def ray_match(row, region):
    x, y, z, ox, oy, oz, hit, head = row
    if not hit or not 0 <= head < 8:
        return None
    origin = np.asarray((ox, oy, oz))
    end = np.asarray((x, y, z))
    delta = end - origin
    dist = np.linalg.norm(delta)
    if not np.isfinite(dist) or not 0.05 <= dist <= 1.5:
        return None
    cell = grid_index(end)
    if cell in region:
        return int(head), cell, "hit_endpoint"
    for along in np.arange(0, dist - 0.025, 0.025):
        cell = grid_index(origin + delta * (along / dist))
        if cell in region:
            return int(head), cell, "free_traverse_from_measured_hit"
    return None


def measured_motion(archive, tracker, rows):
    tokens = [r for r in rows if r.get("commits")]
    if not tokens:
        return
    tracker = sorted(tracker, key=lambda tick: tick[0])
    starts = [t for t, _ in tracker]
    for r in tokens:
        r["first_measured_motion_ns"] = None
        r["max_measured_speed_rad_s"] = 0.0
        r["measured_q_travel_inf_rad"] = 0.0
    prior = {}
    with archive.open("run/joint_states.csv") as stream:
        text_stream = io.TextIOWrapper(stream, encoding="utf-8")
        header = next(
            (
                line
                for line in text_stream
                if line.startswith(("%time,", "field.header.stamp,"))
            ),
            None,
        )
        if header is None:
            return
        for j in csv.DictReader(chain([header], text_stream)):
            stamp = int(j["field.header.stamp"])
            i = bisect_right(starts, stamp) - 1
            if i < 0 or i + 1 >= len(tracker):
                continue
            execution = tracker[i][1]
            if execution is None or execution != tracker[i + 1][1]:
                continue
            q = np.array([float(j["field.position" + str(k)]) for k in range(7)])
            dq = np.array([float(j["field.velocity" + str(k)]) for k in range(7)])
            if not np.isfinite(q).all() or not np.isfinite(dq).all():
                continue
            for r in tokens:
                if not r["valid_from_ros_ns"] <= stamp < r["valid_until_ros_ns"]:
                    continue
                if not any(
                    c["execution_stamp_ns"] == execution
                    and c["verdict_ros_ns"] <= stamp
                    for c in r["commits"]
                ):
                    continue
                first = prior.setdefault((r["request_id"], execution), q)
                delta = float(np.max(np.abs(q - first)))
                speed = float(np.max(np.abs(dq)))
                r["measured_q_travel_inf_rad"] = max(
                    r["measured_q_travel_inf_rad"], delta
                )
                r["max_measured_speed_rad_s"] = max(
                    r["max_measured_speed_rad_s"], speed
                )
                if delta > 0 and speed > 0.01 and r["first_measured_motion_ns"] is None:
                    r["first_measured_motion_ns"] = stamp


RAY_FIELDS = (
    "x",
    "y",
    "z",
    "origin_x",
    "origin_y",
    "origin_z",
    "hit",
    "sensor_id",
    "source_stamp_sec",
    "source_stamp_nsec",
)


def measured_packet_hits(msg, region, sources, start_ns, end_ns):
    from sensor_msgs.point_cloud2 import read_points

    # ROS 1 returns fields in wire offset order, independent of field_names.
    columns = [
        f.name
        for f in sorted(msg.fields, key=lambda f: f.offset)
        if f.name in RAY_FIELDS
    ]
    if set(columns) != set(RAY_FIELDS):
        return []
    indexes = [columns.index(name) for name in RAY_FIELDS]
    centers = np.array([np.asarray(c) * 0.05 + [-0.95, -0.95, 0.0] for c in region])
    if not len(centers):
        return []
    data = np.array(list(read_points(msg, field_names=RAY_FIELDS)), dtype=float)
    if not data.size:
        return []
    data = data[:, indexes]
    valid = np.isfinite(data).all(axis=1) & (data[:, 6] == 1)
    rays = data[valid]
    if not len(rays):
        return []
    delta = rays[:, :3] - rays[:, 3:6]
    dist2 = np.einsum("ij,ij->i", delta, delta)
    nearby = np.zeros(len(rays), dtype=bool)
    for center in centers:
        fraction = np.divide(
            np.einsum("ij,ij->i", center - rays[:, 3:6], delta),
            dist2,
            out=np.zeros(len(rays)),
            where=dist2 > 0,
        ).clip(0.0, 1.0)
        difference = center - rays[:, 3:6] - fraction[:, None] * delta
        nearby |= np.einsum("ij,ij->i", difference, difference) <= 3 * 0.025**2 + 1e-12
    matches = {}
    for row in rays[nearby]:
        head = int(row[7])
        stamp = int(row[8]) * 10**9 + int(row[9])
        if not (start_ns <= stamp <= end_ns and sources.get(head) == stamp):
            continue
        match = ray_match(row[:8], region)
        if match:
            sensor, cell, kind = match
            matches.setdefault((kind, sensor, cell), stamp)
            if kind == "hit_endpoint" and len(region) > 1:
                other = ray_match(row[:8], region - {cell})
                if other:
                    sensor, cell, kind = other
                    matches.setdefault((kind, sensor, cell), stamp)
    return [(kind, head, cell, stamp) for (kind, head, cell), stamp in matches.items()]


def actual_echoes(archive, trial, requests):
    from audit_mount_envelope import open_bag

    tokens = [r for r in requests if r.get("commits")]
    if not tokens:
        return
    for r in tokens:
        r.update(
            free_traversal=None,
            verified_tof_packets=0,
            unverified_tof_packets=0,
            blocker_hit_packets=0,
            blocker_free_traversal_packets=0,
        )
    links = {}
    rt = trial / "baseline/fixed/runtime"
    for p in rt.glob("logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl"):
        with p.open() as stream:
            for d in map(json.loads, stream):
                if d.get("status") == "published":
                    links[(int(d["input_stamp_ns"]), d["output_sha256"])] = d[
                        "input_sha256"
                    ]
    with open_bag(archive.read("run/geometry_observations.bag")) as bag:
        provenance = {}
        for _, m, _ in bag.read_messages(
            topics=["/care_planner/perception/tof_ray_observations/source_provenance"]
        ):
            source = json.loads(m.data)
            provenance[
                (
                    int(source["fused_stamp_sec"]) * 10**9
                    + int(source["fused_stamp_nsec"]),
                    source["ray_data_sha256"],
                )
            ] = {
                int(s["sensor_id"]): int(s["source_stamp_sec"]) * 10**9
                + int(s["source_stamp_nsec"])
                for s in source["sources"]
                if s["source_stamp_sec"] == s["tf_request_stamp_sec"]
                and s["source_stamp_nsec"] == s["tf_request_stamp_nsec"]
            }
        for _, msg, receipt in bag.read_messages(
            topics=["/care_planner/perception/valid_interval_tof_rays"]
        ):
            stamp = msg.header.stamp.to_nsec()
            available = max(stamp, receipt.to_nsec())
            active = [
                r
                for r in tokens
                if r["first_measured_motion_ns"] is not None
                and r["first_measured_motion_ns"]
                <= stamp
                <= available
                < r["valid_until_ros_ns"]
            ]
            if not active:
                continue
            packet = hashlib.sha256(msg.data).hexdigest()
            original = links.get((stamp, packet), packet)
            if (stamp, original) not in provenance:
                for r in active:
                    r["unverified_tof_packets"] += 1
                continue
            for r in active:
                r["verified_tof_packets"] += 1
                region = set(map(grid_index, r["blocked_points"]))
                matches = measured_packet_hits(
                    msg,
                    region,
                    provenance[(stamp, original)],
                    r["first_measured_motion_ns"],
                    stamp,
                )
                kinds = {m[0] for m in matches if m[1] == r["selected_sensor_id"]}
                r["blocker_hit_packets"] += "hit_endpoint" in kinds
                r["blocker_free_traversal_packets"] += (
                    "free_traverse_from_measured_hit" in kinds
                )
                for semantics, sensor, cell, source_stamp in matches:
                    field = "echo" if semantics == "hit_endpoint" else "free_traversal"
                    if sensor != r["selected_sensor_id"]:
                        field = "other_head_" + field
                    if not r.get(field):
                        r[field] = dict(
                            source_stamp_ns=source_stamp,
                            fused_stamp_ns=stamp,
                            available_ns=available,
                            source_sha256=original,
                            packet_sha256=packet,
                            grid_cell=cell,
                            sensor=sensor,
                            selected_sensor_match=sensor == r["selected_sensor_id"],
                            kind=semantics,
                        )
                        if field == "echo":
                            r["final"] = "blocked_region_echo"


FAMILIES = (
    "contract_error",
    "no_direction",
    "direction_no_progress",
    "joint_candidate_built",
    "geometry_rejected",
    "geometry_passed",
    "planner_rejected",
    "committed",
    "blocked_region_echo",
    "right_censored",
    "native_not_accepted",
)


def final_class(row):
    """Return one direction outcome and the deepest directly observed stage."""
    final = row["final"]
    if row.get("echo"):
        return "blocked_region_echo", "blocked_region_echo"
    if row.get("commits"):
        return "committed", "committed"
    if final.startswith("planner_rejected:"):
        return final, "planner_rejected"
    if final == "contract_error":
        return final, final
    deepest = (
        "geometry_passed"
        if row.get("geometry_passed")
        else "joint_candidate_built"
        if row.get("joint_candidate_built")
        else "model_return"
        if row.get("model_return")
        else "native_granted"
        if row.get("native_granted")
        else "requested"
    )
    if row["native_disposition"] == "no_decision":
        return "native_not_accepted", deepest
    if row.get("right_censored"):
        return "right_censored", deepest
    if final in ("direction_no_progress", "no_direction"):
        return final, deepest
    if final.startswith("geometry_rejected:"):
        return final, deepest
    geometry = row.get("application_geometry") or {}
    if geometry.get("accepted") is False:
        return "geometry_rejected:" + geometry.get(
            "reject_reason", "application_geometry_changed"
        ), deepest
    if row.get("geometry_passed") or row.get("joint_candidate_built"):
        return deepest, deepest
    return "no_direction", deepest


def native_decisions(archive, window):
    from replacement_timing import native_grant_times

    with archive.open("run/candidate_replacement_grant.csv") as stream:
        clock = native_grant_times(stream, window)
    receipt = {}
    for stamp, fields in ros_fields(archive, "candidate_replacement_grant"):
        key = int(fields["request_id"])
        if fields["granted"] == "1":
            issued = clock[key][0]
            in_window = (
                window["start_monotonic_s"] <= issued <= window["end_monotonic_s"]
            )
            before_end = issued <= window["end_monotonic_s"]
        else:
            issued = None
            in_window = window["start_ros_ns"] <= stamp <= window["end_ros_ns"]
            before_end = stamp <= window["end_ros_ns"]
        if before_end:
            if key in receipt and receipt[key]["fields"] != fields:
                raise ValueError("Conflicting native decisions for one request")
            receipt[key] = dict(
                fields=fields,
                issued_mono_s=issued,
                receipt_ros_ns=stamp,
                in_window=in_window,
            )
    reservations = {}
    for stamp, fields in ros_fields(archive, "candidate_replacement_request"):
        if fields["action"] == "reserve":
            key = int(fields["request_id"])
            reservations[key] = dict(fields=fields, receipt_ros_ns=stamp)
    return receipt, reservations


def eligible_window(receipt):
    result = receipt.get("result", {})
    return (
        receipt.get("status") == "COMPLETE"
        and result.get("benchmark_window", {}).get("valid") is True
        and bool(result.get("archive_sha256"))
    )


def score(trial):
    tag = trial.name
    rec = json.loads((trial / "baseline/runs" / (tag + ".json")).read_text())
    if not eligible_window(rec):
        raise ValueError(f"{tag} has no completed, armed benchmark window")
    win = rec["result"]["benchmark_window"]
    runtime = trial / "baseline/fixed/runtime"
    with (
        runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
    ).open() as stream:
        trace = list(map(json.loads, stream))
    paths = next(runtime.glob("*RESULT*.zip"))
    if (
        hashlib.sha256(paths.read_bytes()).hexdigest()
        != rec["result"]["archive_sha256"]
    ):
        raise ValueError("Archive and runtime receipt mismatch")
    contract_enabled = (
        rec["actual_environment"].get("CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT")
        == "true"
    )
    with ZipFile(paths) as z:
        filename = "run/projector_traces/candidate_replacement.jsonl"
        events = (
            list(map(json.loads, z.open(filename))) if filename in z.namelist() else []
        )
        stages = defaultdict(list)
        data = {}
        offers = {}
        grants = {}
        stages_by_request = defaultdict(list)
        triggers = {}
        native, reservations = native_decisions(z, win)
        for event in events:
            ev = event["event"]
            if ev == "trigger_received":
                k = (
                    int(event["mode_epoch"]),
                    int(event["query_stamp_ns"]),
                    int(event["obligation_id"]),
                )
                triggers.setdefault(k, set()).add(event["observation_token"])
            if "request_id" not in event:
                continue
            request_id = int(event["request_id"])
            stages_by_request[request_id].append(event)
            if ev == "requested":
                offers[request_id] = event
            if ev == "grant_received":
                grants[request_id] = event["grant"]
            if event["event"] in ("joint_candidate_built", "geometry_passed"):
                stages[request_id].append(event)
            if (
                not win["start_monotonic_s"]
                <= event["monotonic_s"]
                <= win["end_monotonic_s"]
            ):
                continue
            if (
                "proposal_return_fields" in event
                or "hybrid" in event
                or ev == "contract_error"
            ) and "grant" in event:
                key = request_id
                if key in data:
                    raise ValueError("Duplicate terminal for one replacement grant")
                data[key] = event
        for key, item in reservations.items():
            if key not in offers:
                fields = item["fields"]
                offers[key] = dict(
                    reason=fields["reason"],
                    query_stamp_ns=int(fields["query_stamp_ns"]),
                    active_id=int(fields["obligation_id"]),
                    monotonic_s=None,
                )
        raws = (
            raw_publications(trial, tag)
            if any(
                e["event"] == "applied_requires_existing_gates" for e in data.values()
            )
            else {}
        )
        candidates = stamp_rows(z, "raw_candidate_trajectory")
        audits = stamp_rows(z, "audited_candidate_trajectory")
        issued = stamp_rows(z, "committed_trajectory")
        verdicts = list(ros_fields(z, "verification_outcome"))
        active_ticks = defaultdict(list)
        tracker = []
        for _, f in ros_fields(z, "tracker_summary"):
            stamp = int(f["sample_ros_ns"])
            if f["source"] == "active_trajectory" and float(f["phase_s"]) > 0:
                execution = int(f["execution_stamp_ns"])
                active_ticks[execution].append(stamp)
                tracker.append((stamp, execution))
            else:
                tracker.append((stamp, None))
        rows = []
        for key, event in data.items():
            stage = event["event"]
            grant = event["grant"]
            offer = offers.get(key, {})
            if (
                grants.get(key) != grant
                or int(grant["request_id"]) != key
                or grant["granted"] != "1"
            ):
                raise ValueError(
                    f"No matching authorized grant for {tag} request {key}"
                )
            native_grant = native.get(key, {}).get("fields", {})
            if native_grant and any(
                native_grant.get(k) != grant.get(k)
                for k in (
                    "request_id",
                    "mode_epoch",
                    "query_stamp_ns",
                    "granted",
                    "deadline_wall_ns",
                )
            ):
                raise ValueError(
                    "Python model return and native decision have different lease identities"
                )
            epoch = int(grant["mode_epoch"])
            query = int(grant["query_stamp_ns"])
            oid = event.get("obligation_id", offer.get("active_id"))
            old = event.get("old_token")
            published_reservation = reservations.get(key, {}).get("fields", {})
            if published_reservation and (
                int(published_reservation["mode_epoch"]) != epoch
                or int(published_reservation["query_stamp_ns"]) != query
                or int(published_reservation["obligation_id"]) != oid
                or old
                and old != published_reservation["observation_token"]
            ):
                raise ValueError(
                    "Returned result disagrees with the native reservation identity"
                )
            old = old or published_reservation.get("observation_token")
            possible = triggers.get((epoch, query, oid), set())
            if old is None and len(possible) == 1:
                old = next(iter(possible))
            if old and possible and old not in possible:
                raise ValueError("Returned old token and original trigger disagree")
            for item in stages[key]:
                if (
                    item.get("old_token"),
                    int(item["mode_epoch"]),
                    int(item["query_stamp_ns"]),
                    item["obligation_id"],
                ) != (old, epoch, query, oid):
                    raise ValueError("A stage belongs to another authorization")
            previous = [item["event"] for item in stages[key]]
            if (
                previous.count("joint_candidate_built") > 1
                or previous.count("geometry_passed") > 1
            ):
                raise ValueError("Duplicate stage in one request")
            row = dict(
                tag=tag,
                request_id=key,
                native_granted=True,
                native_disposition="granted",
                native_evidence="native_grant_csv"
                if native_grant
                else "matching_python_grant_receipt",
                native_issued_during_window=native.get(key, {}).get("in_window"),
                generation_final=stage,
                right_censored=False,
                trigger=offer.get("reason"),
                native_deadline_wall_ns=int(grant["deadline_wall_ns"]),
                joint_candidate_built="joint_candidate_built" in previous,
                geometry_passed="geometry_passed" in previous,
                commits=[],
                echo=None,
                final=stage,
                contract_error_field=event.get("contract_error_field"),
                selected_sensor_id=event.get("selected_sensor_id"),
                old_token=old,
                new_token=event.get("new_token"),
                mode_epoch=epoch,
                obligation_id=oid,
                query_stamp_ns=query,
                application_geometry=event.get("application_geometry"),
                measured_seed=event.get("measured_seed"),
                selected_q=event.get("selected_joint_candidate"),
                return_kind=(event.get("hybrid") or {}).get("proposal_kind"),
                generation_error=event.get("error"),
                model_return=True,
                terminal_ros_s=event["ros_s"],
                contract_enabled=contract_enabled,
                replay_joint_candidate=None,
                blocked_points=event.get("application_points", event.get("points")),
                verified_tof_packets=0,
                unverified_tof_packets=0,
                first_execution_sample_ns=None,
            )
            if not contract_enabled:
                h = event.get("hybrid") or {}
                selected = [
                    c
                    for c in h.get("candidates", [])
                    if c.get("sensor_id") == h.get("selected_sensor_id")
                ]
                if (
                    h.get("proposal_kind") == "local_r1_direction"
                    and len(selected) == 1
                ):
                    selected = selected[0]
                    raw = dict(
                        per_sensor_hybrid=h,
                        per_sensor_selected_sensor_id=selected["sensor_id"],
                        q_vis=selected["q"],
                    )
                    row["replay_joint_candidate"] = (
                        classify_proposal(raw)[0] == "local_r1_direction"
                    )
                    row["selected_sensor_id"] = selected["sensor_id"]
                    row["selected_q"] = selected["q"]
                row["final"] = "legacy_" + stage
            rows.append(row)
            if stage != "applied_requires_existing_gates" or not contract_enabled:
                continue
            tenure = active_tenure(trace, event, win["end_ros_ns"])
            if not tenure:
                row["final"] = "unbound_published_token"
                continue
            valid_at, valid_until, points = tenure
            safe, rejected, raw_ids = eligible_commits(
                event, tenure, raws, candidates, audits, issued, verdicts
            )
            row.update(
                commits=safe,
                planner_rejections=rejected,
                raw_candidate_stamps_ns=raw_ids,
                valid_from_ros_ns=valid_at,
                valid_until_ros_ns=valid_until,
                blocked_points=points,
                token_active_at_window_end=valid_until == win["end_ros_ns"],
            )
            motion = [
                t
                for c in safe
                for t in active_ticks[c["execution_stamp_ns"]]
                if max(valid_at, c["verdict_ros_ns"]) <= t < valid_until
            ]
            row["first_execution_sample_ns"] = min(motion, default=None)
            row["final"] = (
                "committed"
                if safe
                else "planner_rejected:" + rejected[-1]["reason"]
                if rejected
                else "geometry_passed"
            )
            row["right_censored"] = (
                not safe and not rejected and row["token_active_at_window_end"]
            )
        for key, offer in offers.items():
            native_record = native.get(key, {})
            wire_record = reservations.get(key, {})
            offertime = offer["monotonic_s"]
            offered_in_window = (
                win["start_monotonic_s"] <= offertime <= win["end_monotonic_s"]
                if offertime is not None
                else win["start_ros_ns"]
                <= wire_record["receipt_ros_ns"]
                <= win["end_ros_ns"]
            )
            if key in data or not (offered_in_window or native_record.get("in_window")):
                continue
            history = sorted(
                (
                    e
                    for e in stages_by_request[key]
                    if e["monotonic_s"] <= win["end_monotonic_s"]
                ),
                key=lambda e: e["monotonic_s"],
            )
            finished = [
                e
                for e in history
                if ("new_token" in e and "grant" in e)
                or e["event"] in ("reservation_denied", "reservation_timeout")
            ]
            grant = native_record.get("fields", {})
            wire = wire_record.get("fields", {})
            disposition = {"1": "granted", "0": "denied"}.get(
                grant.get("granted"), "no_decision"
            )
            final = (
                finished[-1]["event"]
                if finished
                else "reservation_denied"
                if disposition == "denied"
                else "no_model_return_at_window_end"
            )
            epoch = int(grant.get("mode_epoch", wire.get("mode_epoch", -1)))
            query = int(offer["query_stamp_ns"])
            oid = int(offer["active_id"])
            if grant and (
                int(grant["mode_epoch"]) != int(wire.get("mode_epoch", epoch))
                or int(grant["query_stamp_ns"]) != query
            ):
                raise ValueError("Native replacement decision and reservation disagree")
            old = triggers.get((epoch, query, oid), set())
            stages_seen = {event["event"] for event in history}
            rows.append(
                dict(
                    tag=tag,
                    request_id=key,
                    native_granted=grant.get("granted") == "1",
                    native_disposition=disposition,
                    native_evidence="native_grant_csv"
                    if grant
                    else "no_native_reply_at_cutoff",
                    native_denial_reason=grant.get("denial_reason")
                    if disposition == "denied"
                    else None,
                    native_issued_during_window=native_record.get("in_window"),
                    trigger=offer.get("reason"),
                    generation_error=finished[-1].get("error") if finished else None,
                    mode_epoch=epoch,
                    query_stamp_ns=query,
                    old_token=wire.get("observation_token")
                    or (next(iter(old)) if len(old) == 1 else None),
                    new_token=None,
                    obligation_id=oid,
                    final=final,
                    generation_final=final,
                    right_censored=not finished and disposition != "denied",
                    last_recorded_event=history[-1]["event"]
                    if history
                    else "native_request_only",
                    contract_enabled=contract_enabled,
                    model_return="joint_candidate_built" in stages_seen,
                    joint_candidate_built="joint_candidate_built" in stages_seen,
                    geometry_passed="geometry_passed" in stages_seen,
                    commits=[],
                    echo=None,
                )
            )
        measured_motion(z, tracker, rows)
        actual_echoes(z, trial, rows)
    for row in rows:
        row["final_class"], row["deepest_observed_stage"] = final_class(row)
        row["live_geometry_checked"] = isinstance(row.get("application_geometry"), dict)
    class_counts = Counter(r["final_class"] for r in rows)
    families = Counter({label: 0 for label in FAMILIES})
    families.update(r["final_class"].split(":", 1)[0] for r in rows)
    if sum(families.values()) != len(rows):
        raise ValueError(
            "Direction outcomes do not partition the requested reservations"
        )
    totals = dict(
        requests=len(rows),
        native_granted=sum(r["native_granted"] for r in rows),
        returns=sum(r["model_return"] for r in rows),
        contract_error=sum(r["final"] == "contract_error" for r in rows),
        joint_candidate_built=sum(r["joint_candidate_built"] for r in rows),
        geometry_passed=sum(r["geometry_passed"] for r in rows),
        committed=sum(bool(r["commits"]) for r in rows),
        measured_motion=sum(
            r.get("first_measured_motion_ns") is not None for r in rows
        ),
        blocked_region_echo=sum(bool(r["echo"]) for r in rows),
        blocked_region_free_traversal=sum(bool(r.get("free_traversal")) for r in rows),
        blocked_region_measured_ray=sum(
            bool(r["echo"] or r.get("free_traversal")) for r in rows
        ),
        blocked_region_any_head_endpoint=sum(
            bool(r["echo"] or r.get("other_head_echo")) for r in rows
        ),
        blocked_region_any_head_free_traversal=sum(
            bool(r.get("free_traversal") or r.get("other_head_free_traversal"))
            for r in rows
        ),
        blocked_region_hit_packets=sum(r.get("blocker_hit_packets", 0) for r in rows),
        blocked_region_free_traversal_packets=sum(
            r.get("blocker_free_traversal_packets", 0) for r in rows
        ),
    )
    pairs = {
        "joint_to_geometry": ("geometry_passed", "joint_candidate_built"),
        "geometry_to_committed": ("committed", "geometry_passed"),
        "committed_to_echo": ("blocked_region_echo", "committed"),
        "committed_to_measured_ray": ("blocked_region_measured_ray", "committed"),
    }
    ratios = {
        key: dict(
            numerator=totals[a],
            denominator=totals[b],
            fraction=totals[a] / totals[b] if totals[b] else None,
        )
        for key, (a, b) in pairs.items()
    }
    return dict(
        tag=tag,
        contract_enabled=contract_enabled,
        archive_sha256=rec["result"]["archive_sha256"],
        counts=totals,
        final_class_counts=dict(class_counts),
        final_family_counts=dict(families),
        native_dispositions=dict(Counter(r["native_disposition"] for r in rows)),
        native_owner_promotions_excluded=[
            k
            for k, r in native.items()
            if r["in_window"]
            and r["fields"].get("owner_promotion") == "1"
            and r["fields"].get("granted") == "1"
        ],
        conversion=ratios,
        final_counts=dict(Counter(r["final"] for r in rows)),
        requests=rows,
    )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="combined JSON for completed trials"
    )
    parser.add_argument(
        "--window-dir", type=Path, help="write one JSON per completed trial"
    )
    parser.add_argument("trials", type=Path, nargs="+")
    args = parser.parse_args()
    if not (args.window_dir or args.output):
        parser.error("choose --window-dir or --output")
    windows = []
    for trial in args.trials:
        trial = trial.resolve()
        receipt = trial / "baseline/runs" / (trial.name + ".json")
        if not receipt.is_file() or not eligible_window(
            json.loads(receipt.read_text())
        ):
            print(trial.name, "no completed armed window")
            continue
        result = score(trial)
        windows.append(result)
        if args.window_dir:
            write_json(args.window_dir / (trial.name + ".json"), result)
        print(trial.name, result["counts"], flush=True)
    if args.output:
        total = Counter()
        for window in windows:
            total.update(window["counts"])
        write_json(args.output, dict(counts=dict(total), windows=windows))
