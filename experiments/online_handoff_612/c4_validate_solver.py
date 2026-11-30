"""Compare C4 proposal geometry and speed rows with the frozen native service on case014 evidence."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import rosbag
from slow_motion_attribution import rows, messages, read
from round11_protocol import UNKNOWN

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / "src/egocentric_arm_planner/scripts"))
from certified_speed_profile import NativeReferenceAudit

NAMES = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "wrist_joint1",
    "wrist_joint2",
    "wrist_joint3",
)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_test(root, folder):
    tree = folder / "tree"
    rt = root / UNKNOWN / "baseline/fixed/runtime"
    build = rt / "build/egocentric_arm_planner"
    recipe = build / "CMakeFiles/local_sparse_scp_planner_node.dir"
    old = str(rt).replace("lookahead", "continuation")
    settings = dict(
        line.split(" = ", 1)
        for line in (recipe / "flags.make").read_text().splitlines()
        if " = " in line
    )
    opts = [
        "-I" + str(tree / "src" / p / "include")
        for p in (
            "egocentric_arm_planner",
            "care_confidence_map",
            "care_collision_cdf",
            "care_velocity_controller",
        )
    ]
    for k in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
        opts += shlex.split(settings[k].replace(old, str(rt)))
    src = W / "experiments/online_handoff_612/test_c4_solver_margin.cpp"
    obj = folder / "test_c4_solver_margin.o"
    subprocess.run(
        ["/usr/bin/c++", *opts, "-O1", "-c", str(src), "-o", str(obj)], check=True
    )
    common = (
        folder
        / "native/local_sparse_scp_planner_node.objects/primitive_observation_guard.cpp.o"
    )
    original = shlex.split((recipe / "link.txt").read_text().replace(old, str(rt)))
    exe = folder / "test_c4_solver_margin"
    original[original.index("-o") + 1] = str(exe)
    args = []
    for f in original:
        if f.startswith("CMakeFiles/") and f.endswith(".o"):
            if f.endswith("primitive_observation_guard.cpp.o"):
                args.extend([str(obj), str(common)])
        else:
            args.append(f)
    subprocess.run(args, cwd=build, check=True)
    return exe


def validate(root, folder, out, tag, exe):
    base = root / ".runtime_tmp" / tag / "baseline"
    runtime = base / "fixed/runtime"
    arc = next(runtime.glob("*live_" + tag + ".zip"))
    bag = next(
        runtime.glob("outputs/*/*live_" + tag + "/run/geometry_observations.bag")
    )
    window = read(base / "runs" / (tag + ".json"))["result"]["benchmark_window"]
    t0, t1 = window["start_ros_ns"], window["end_ros_ns"]
    study = root / UNKNOWN / "task_sweep_handoff"
    collision = runtime / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    kin = runtime / "src/arm_description/urdf/Arm.urdf"
    envelope = study / "612_round9/i1/g2_measured_brake_envelope.json"
    original = study / "612_round5/e1/tracking_envelope.json"
    native = root / ".runtime_tmp/c619_i2_final/libcare_certified_reference.so"
    os.environ.update(
        CARE_BRAKE_START_ENVELOPE_FILE=str(envelope),
        CARE_TRACKING_ENVELOPE_FILE=str(original),
        CARE_CERTIFIED_KINEMATIC_URDF=str(kin),
        CARE_CERTIFIED_REFERENCE_LIBRARY=str(native),
        CARE_PHASE_ENVELOPE="false",
        CARE_KNOWN_GROUND_ENABLED="false",
        CARE_UNKNOWN_HARD_FLOOR_M=".005",
    )
    with ZipFile(arc) as z:
        audits = list(messages(z, "candidate_vbc_summary"))
        native_map_stamps = {
            int(a["map_stamp_ns"])
            for t, a in audits
            if t0 <= t <= t1
            and a.get("unified_check") in ("tracking_clearance", "monitor_infeasible")
            and a.get("map_stamp_ns", "").isdigit()
        }
        poses = {}
        for row in rows(z, "joint_states"):
            t = int(row["field.header.stamp"])
            if t0 <= t <= t1:
                q = {
                    row["field.name%d" % j]: float(row["field.position%d" % j])
                    for j in range(7)
                }
                poses[t] = [q[n] for n in NAMES]
        times = np.array(sorted(poses), np.int64)
        chosen = times[np.linspace(0, len(times) - 1, 21, dtype=int)]
        q = np.ascontiguousarray([poses[k] for k in chosen], np.float64)
    with rosbag.Bag(str(bag)) as b:
        for _, cloud, _ in b.read_messages(
            topics=["/care_planner/confidence_map/tracking_evidence"]
        ):
            ns = cloud.header.stamp.to_nsec()
            if ns in native_map_stamps:
                break
        else:
            raise ValueError("no map matching a final speed rejection")
    dims = np.array([cloud.height, cloud.width, cloud.fields[4].count], np.int32)
    meta = np.frombuffer(cloud.data, dtype="<f8", count=4)
    packed = np.frombuffer(cloud.data, np.uint8).reshape(
        cloud.height, cloud.width, cloud.point_step
    )
    state = np.ascontiguousarray(packed[:, :, cloud.fields[4].offset :].ravel())
    audit = NativeReferenceAudit(str(collision), sha(envelope))
    audit.set_grid(state, dims, np.ascontiguousarray(meta[:3]), float(meta[3]), ns)
    expected = audit.distances(q)
    raw = folder / (tag + "_c4.bin")
    with raw.open("wb") as f:
        f.write(struct.pack("<3i4di", *dims, *meta, len(q)))
        f.write(state.tobytes())
        f.write(q.tobytes())
        f.write(expected.tobytes())
    target = out / (tag + ".json")
    subprocess.run(
        [str(exe), str(kin), str(collision), str(raw), str(target)], check=True
    )
    result = read(target)
    result.update(
        tag=tag,
        map_stamp_ns=ns,
        map_payload_sha256=hashlib.sha256(cloud.data).hexdigest(),
        raw_motion_stamps_ros_ns=list(map(int, chosen)),
        source_archive_sha256=sha(arc),
        source_bag_sha256=sha(bag),
        calibration_sha256=sha(envelope),
        urdf_sha256=sha(collision),
        native_reference_sha256=sha(native),
        solver_test_sha256=sha(exe),
        name_order=NAMES,
        frozen_map_scope="21 measured arm poses evaluated against the same archived native map, matched by exact map_stamp to a final veto. This tests equivalence at fixed map state and does not backdate knowledge for the scored run.",
    )
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("workspace", "build", "output"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    exe = build_test(a.workspace, a.build)
    for tag in a.tags:
        print(
            tag,
            validate(a.workspace, a.build, a.output, tag, exe)[
                "max_production_distance_error_m"
            ],
            flush=True,
        )
