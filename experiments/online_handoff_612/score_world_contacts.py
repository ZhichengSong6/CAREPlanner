#!/usr/bin/env python3
"""Check every Gazebo physics tick against the native Contacts protobuf journal."""

import argparse
import csv
import hashlib
import json
import struct
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache
from pathlib import Path

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def contacts_reader(root):
    schema = root / "gazebo11_contacts.descriptor.pb"
    if not schema.exists():
        proto = "/usr/include/gazebo-11/gazebo/msgs/proto"
        descriptor = subprocess.check_output(
            ["protoc", "-I" + proto, "--include_imports", "--descriptor_set_out=/dev/stdout",
             "contacts.proto"]
        )
        tmp = schema.with_suffix(".writing")
        tmp.write_bytes(descriptor)
        tmp.replace(schema)
    data = schema.read_bytes()
    pool = descriptor_pool.DescriptorPool()
    for item in descriptor_pb2.FileDescriptorSet.FromString(data).file:
        pool.Add(item)
    definition = pool.FindMessageTypeByName("gazebo.msgs.Contacts")
    if hasattr(message_factory, "GetMessageClass"):
        return message_factory.GetMessageClass(definition), hashlib.sha256(data).hexdigest()
    return message_factory.MessageFactory(pool).GetPrototype(definition), hashlib.sha256(data).hexdigest()


def packets(handle):
    while True:
        prefix = handle.read(4)
        if not prefix:
            return
        if len(prefix) != 4:
            raise ValueError("Truncated Contacts length prefix")
        size, = struct.unpack("<I", prefix)
        if size > 16 * 1024 * 1024:
            raise ValueError(f"Invalid Contacts record length {size}")
        data = handle.read(size)
        if len(data) != size:
            raise ValueError("Truncated Contacts payload")
        yield data


def ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nsec


def robot_roles(urdf):
    robot = ET.fromstring(urdf)
    parents = {j.find("child").get("link"): (j.find("parent").get("link"), j.get("type"))
               for j in robot.findall("joint")}

    @lru_cache(None)
    def role(link):
        if link not in parents:
            return "robot_fixed"
        parent, joint = parents[link]
        return role(parent) if joint == "fixed" else "robot_moving"

    return {link.get("name"): role(link.get("name")) for link in robot.findall("link")}


def pair_kind(left, right, roles):
    def entity(scoped):
        parts = scoped.split("::")
        if len(parts) < 3:
            return "unclassified"
        if parts[0] == "care_arm":
            return roles.get(parts[1], "unclassified")
        return "environment"

    parts = [entity(left), entity(right)]
    if ("robot_fixed" in parts and "environment" in parts
            and any(v.startswith("ground_plane::") for v in (left, right))):
        return "fixed_robot_ground_support"
    return "_to_".join(sorted(parts))


def clock_coverage(start, end, step, stamps):
    first_tick = ((start + step - 1) // step) * step
    last_tick = (end // step) * step
    expected = set(range(first_tick, last_tick + 1, step))
    observed = expected & stamps
    missed = sorted(expected - observed)
    runs = []
    for t in missed:
        if runs and runs[-1][1] + step == t:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    times = sorted(observed)
    return dict(
        expected_ticks=len(expected), observed_ticks=len(observed), missing_ticks=len(missed),
        missing_intervals_ros_ns=runs, whole_physics_window_observed=bool(expected) and not missed,
        first_in_window_source_ros_ns=times[0] if times else None,
        last_in_window_source_ros_ns=times[-1] if times else None,
        first_expected_ros_ns=first_tick, last_expected_ros_ns=last_tick,
        max_internal_gap_ns=max((b - a for a, b in zip(times, times[1:])), default=None),
    )


def score(workspace, root, tag, message_type, schema_sha, *, interval_ns=None):
    data = root / tag
    trial = workspace / ".runtime_tmp" / tag
    receipt_path = trial / "baseline/runs" / f"{tag}.json"
    receipt = json.loads(receipt_path.read_bytes())
    official = receipt.get("result", {}).get("benchmark_window", {})
    timing_source = receipt_path
    if not official.get("valid"):
        timing_source = next((trial / "baseline/fixed/runtime/outputs").glob(
            "c5_5_vbc_gcdf_regime/*/run/goal_stop_status.json"), None)
        if timing_source:
            official = json.loads(timing_source.read_bytes()).get("benchmark_window", {})
    if not official.get("valid"):
        raise ValueError(f"No completed official task interval for {tag}")
    start, end = official["start_ros_ns"], official["end_ros_ns"]
    if interval_ns is not None:
        start, end = interval_ns
        if not isinstance(start, int) or not isinstance(end, int) or start >= end:
            raise ValueError("Invalid physical clock interval")
    urdf = trial / "baseline/fixed/runtime/src/arm_description/urdf/Arm.urdf"
    urdf_bytes = urdf.read_bytes()
    roles = robot_roles(urdf_bytes)
    events, groups, sources, all_stamps, unique_rows = {}, {}, [], set(), 0
    bad_times, anonymous, stats_timing, stats_mismatch, pair_identity_errors = 0, 0, 0, 0, 0
    repeated = Counter()
    step = None
    for source_file in sorted(data.glob("attempt_*/source.json")):
        info = json.loads(source_file.read_bytes())
        if "end_wall_ns" not in info:
            raise ValueError(f"Native recorder is still active for {tag}")
        folder = source_file.parent
        source_world = Path(info["world_file"]).read_bytes()
        if hashlib.sha256(source_world).hexdigest() != info["world_sha256"]:
            raise ValueError("Source world digest changed")
        this_step = round(float(ET.fromstring(source_world).findtext("world/physics/max_step_size")) * 1e9)
        if step is not None and this_step != step:
            raise ValueError("The same task contains incompatible physics step widths")
        step = this_step
        binary_path = folder / "contacts.pbstream"
        checks = dict(packet_count=0, binary_csv_mismatches=0, extra_csv_rows=0, truncated=None)
        digest = hashlib.sha256()
        if not binary_path.exists():
            sources.append(dict(metadata=str(source_file), **checks))
            continue
        with binary_path.open("rb") as raw, (folder / "contacts.csv").open() as audit:
            rows = csv.DictReader(audit)
            try:
                for raw_data in packets(raw):
                    digest.update(struct.pack("<I", len(raw_data)))
                    digest.update(raw_data)
                    checks["packet_count"] += 1
                    packet = message_type.FromString(raw_data)
                    stamp = ns(packet.time) if packet.HasField("time") else -1
                    csv_row = next(rows, None)
                    if (not csv_row or int(csv_row["sim_ns"]) != stamp
                            or int(csv_row["pairs"]) != len(packet.contact)):
                        checks["binary_csv_mismatches"] += 1
                    if stamp < 0 or stamp % step:
                        bad_times += 1
                        continue
                    all_stamps.add(stamp)
                    if not start <= stamp <= end:
                        continue
                    paired = set()
                    for c in packet.contact:
                        if c.world != info["world"] or ns(c.time) != stamp:
                            pair_identity_errors += 1
                        pair = tuple(sorted((c.collision1, c.collision2)))
                        if not all(pair):
                            anonymous += 1
                        if pair in paired:
                            continue
                        paired.add(pair)
                        counts = groups.setdefault(pair, set())
                        counts.add(stamp)
                    if stamp in events and events[stamp] != paired:
                        repeated["conflicting"] += 1
                    if stamp in events:
                        repeated["all"] += 1
                    events.setdefault(stamp, set()).update(paired)
            except ValueError as exc:
                checks["truncated"] = str(exc)
            checks["extra_csv_rows"] = sum(1 for _ in rows)
        with (folder / "world_stats.csv").open() as csv_stats:
            for row in csv.DictReader(csv_stats):
                if int(row["sim_ns"]) != step * int(row["physics_iteration"]):
                    stats_mismatch += 1
                stats_timing += 1
        unique_rows += checks["packet_count"]
        sources.append(dict(metadata=str(source_file), raw_protobuf=str(binary_path),
                            parsed_sha256=digest.hexdigest(), **checks))
    if step is None:
        scenes = json.loads((trial / "baseline/fixed/scenes.json").read_bytes())["configurations"]
        world = ET.parse(scenes[receipt["configuration"]]["world"])
        step = round(float(world.findtext("world/physics/max_step_size")) * 1e9)
    coverage = clock_coverage(start, end, step, set(events))
    consistent = (not bad_times and not anonymous and not stats_mismatch and not pair_identity_errors
                  and not repeated["conflicting"]
                  and all(not x["binary_csv_mismatches"] and not x["truncated"]
                          and not x["extra_csv_rows"] for x in sources))
    counts, roles_by_tick, moving_ticks, unresolved_links = [], {}, set(), set()
    for (left, right), times in sorted(groups.items()):
        kind = pair_kind(left, right, roles)
        roles_by_tick.setdefault(kind, set()).update(times)
        if "robot_moving" in kind:
            moving_ticks.update(times)
        if "unclassified" in kind:
            unresolved_links.update(times)
        counts.append(dict(collision1=left, collision2=right, category=kind,
                           physics_frames=len(times), first_ros_ns=min(times), last_ros_ns=max(times)))
    return dict(
        tag=tag, receipt_source=str(receipt_path), physics_step_ns=step,
        benchmark_window_source=str(timing_source),
        capture_scope=("full" if coverage["whole_physics_window_observed"]
                       else "partial" if coverage["observed_ticks"] else "no_window_physics_frames"),
        window_start_ros_ns=start, window_end_ros_ns=end, **coverage,
        whole_window_source_verified=bool(sources) and bool(stats_timing)
                                     and coverage["whole_physics_window_observed"] and consistent,
        first_source_ros_ns=min(all_stamps) if all_stamps else None,
        last_source_ros_ns=max(all_stamps) if all_stamps else None,
        observed_nonempty_frames=sum(bool(v) for v in events.values()), contacts_groups=counts,
        urdf_source=str(urdf), urdf_sha256=hashlib.sha256(urdf_bytes).hexdigest(),
        observed_contact_frames_by_category={k:len(v) for k,v in sorted(roles_by_tick.items())},
        moving_robot_contact_frames=len(moving_ticks),
        moving_robot_contact_frames_bounds=[
            len(moving_ticks),
            (len(moving_ticks | unresolved_links) + coverage["missing_ticks"]
             if consistent else coverage["expected_ticks"]),
        ],
        world_stats_frames=stats_timing, physics_clock_mismatches=stats_mismatch,
        contact_time_or_world_mismatches=pair_identity_errors,
        invalid_or_off_lattice_stamps=bad_times, unnamed_pairs=anonymous,
        duplicate_frames=dict(repeated), cross_checks_pass=consistent, parsed_source_frames=unique_rows,
        schema_sha256=schema_sha, sources=sources,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    msg, schema_hash = contacts_reader(args.root)
    for tag in args.tags:
        result = score(args.workspace.resolve(), args.root.resolve(), tag, msg, schema_hash)
        folder = args.root / tag
        folder.mkdir(exist_ok=True)
        tmp = folder / "window.writing"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(folder / "window.json")
        print(tag, result["observed_ticks"], "/", result["expected_ticks"],
              result["observed_nonempty_frames"], result["whole_window_source_verified"], flush=True)
