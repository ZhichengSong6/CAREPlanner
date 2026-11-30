"""Verify the disabled adapter against the byte hashes recorded by round 11."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rosbag

from ray_evidence import array
from valid_ray_node import convert


def verify(bag_path, trace_path):
    traces = [json.loads(line) for line in trace_path.read_text().splitlines()]
    published = {(r["input_stamp_ns"], r["input_sha256"]): r for r in traces if r["status"] == "published"}
    found = set()
    outcomes = []
    with rosbag.Bag(str(bag_path)) as bag:
        for _, msg, _ in bag.read_messages(topics=["/care_planner/perception/task_tof_ray_observations"]):
            key = (msg.header.stamp.to_nsec(), hashlib.sha256(msg.data).hexdigest())
            if key not in published or key in found:
                continue
            found.add(key)
            row = published[key]
            a = array(msg)
            axes = np.zeros((len(a),3))
            for source in row["source_transforms"]:
                matches = ((a["sensor_id"] == source["sensor"]) &
                           (a["source_stamp_sec"] == source["sec"]) &
                           (a["source_stamp_nsec"] == source["nsec"]))
                axes[matches] = source["forward_axis"]
            converted = convert(msg, axes)
            actual = hashlib.sha256(converted.data).hexdigest()
            outcomes.append(dict(stamp_ns=key[0], input_sha256=key[1], actual=actual,
                                 expected=row["output_sha256"],
                                 identical=(actual==row["output_sha256"] and converted.width==row["output_points"])))
    return dict(recorded=len(published), matched=len(found), unmatched=len(published)-len(found),
                identical=sum(r["identical"] for r in outcomes), packets=outcomes)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("bag", type=Path)
    args.add_argument("trace", type=Path)
    args.add_argument("report", type=Path)
    a = args.parse_args()
    result = verify(a.bag, a.trace)
    a.report.write_text(json.dumps(result, indent=2)+"\n")
    raise SystemExit(0 if result["matched"] and result["matched"] == result["identical"] else 1)
