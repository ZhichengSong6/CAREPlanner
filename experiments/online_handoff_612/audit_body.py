"""Independent sampled whole-body entry check using raw ToF integration.

Uses URDF solids and every recorded measured joint state. No initial environment FREE is accepted; initial robot-occupied geometry
is the only start-volume assumption; continuous intervals are not certified here.
"""

from pathlib import Path
from joint_window import select_joint_window
import bisect, hashlib, json, sys
import numpy as np
import rosbag
from scipy.spatial import cKDTree
from types import SimpleNamespace
import os

R = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
O = Path(
    os.environ.get(
        "CARE_ROLLING_STUDY", str(R / "outputs/r1_rolling_task_observation_20261103")
    )
)
STUDY = O / os.environ["CARE_REPLAY_SOURCE"]
if (O / "final_artifacts_sha256.json").exists():
    raise SystemExit("Sealed experiment; reproduce in a fresh directory")
sys.path.insert(0, str(STUDY / "fixed/runtime/src/care_visibility_cdf/scripts"))
from validate_visibility_oracle import (
    URDF,
    find_chain_joints,
    DEFAULT_JOINT_NAMES,
    fk_transform,
)
from check_visibility_self_occlusion import load_collision_primitives

LO = np.array([-0.95, -0.95, 0.0])
RES = 0.05
SHAPE = np.floor((np.array([0.95, 0.95, 1.15]) - LO) / RES).astype(int) + 1
N = int(np.prod(SHAPE))
COORDS = np.stack(
    np.meshgrid(*[LO[j] + RES * np.arange(SHAPE[j]) for j in range(3)], indexing="ij"),
    axis=-1,
).reshape(-1, 3)
TREE = cKDTree(COORDS)


def array(msg):
    types = {
        1: "i1",
        2: "u1",
        3: "<i2",
        4: "<u2",
        5: "<i4",
        6: "<u4",
        7: "<f4",
        8: "<f8",
    }
    dt = np.dtype(
        dict(
            names=[f.name for f in msg.fields],
            formats=[types[f.datatype] for f in msg.fields],
            offsets=[f.offset for f in msg.fields],
            itemsize=msg.point_step,
        )
    )
    assert not msg.is_bigendian and msg.row_step == msg.width * msg.point_step
    return np.frombuffer(msg.data, dtype=dt, count=msg.width * msg.height)


def indices(points):
    grid = np.floor((points - LO) / RES + 0.5).astype(np.int64)
    valid = np.all((grid >= 0) & (grid < SHAPE), axis=1)
    g = grid[valid]
    return g[:, 0] * SHAPE[1] * SHAPE[2] + g[:, 1] * SHAPE[2] + g[:, 2]


WRIST_LINKS = {"wrist_link1", "wrist_link2", "wrist_link3", "EE_link"}


def cells(runtime, q, margin, *, link_clearances=None):
    frames = {}
    qmap = dict(zip(DEFAULT_JOINT_NAMES, q))
    all_ids = []
    link_clearances = link_clearances or {}
    for p, chain in zip(runtime.primitives, runtime.chains):
        if p["link"] not in frames:
            frames[p["link"]] = fk_transform(chain, qmap)
        T = frames[p["link"]] @ p["origin"]
        g = p["geometry"]
        link_margin = margin + link_clearances.get(p["link"], 0.0)
        radius = (
            np.linalg.norm(np.asarray(g.size) * 0.5)
            if p["type"] == "box"
            else np.hypot(g.radius, g.length * 0.5)
            if p["type"] == "cylinder"
            else g.radius
        ) + link_margin
        ids = np.asarray(TREE.query_ball_point(T[:3, 3], radius + 1e-8), dtype=int)
        if not len(ids):
            continue
        local = (COORDS[ids] - T[:3, 3]) @ T[:3, :3]
        if p["type"] == "box":
            d = np.abs(local) - np.asarray(g.size) * 0.5
            dist = np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(
                np.max(d, axis=1), 0.0
            )
        elif p["type"] == "cylinder":
            d = np.stack(
                [
                    np.linalg.norm(local[:, :2], axis=1) - g.radius,
                    np.abs(local[:, 2]) - g.length * 0.5,
                ],
                axis=1,
            )
            dist = np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(
                np.max(d, axis=1), 0.0
            )
        else:
            dist = np.linalg.norm(local, axis=1) - g.radius
        all_ids.extend(ids[dist <= link_margin + 1e-8])
    return np.unique(all_ids).astype(int)


def integrate(a):
    origin = np.stack([a["origin_" + s] for s in "xyz"], axis=1).astype(float)
    end = np.stack([a[s] for s in "xyz"], axis=1).astype(float)
    delta = end - origin
    length = np.linalg.norm(delta, axis=1)
    valid = (
        np.isfinite(origin).all(axis=1)
        & np.isfinite(end).all(axis=1)
        & (length >= 0.05)
        & (length <= 1.5)
        & (a["sensor_id"] >= 0)
        & (a["sensor_id"] < 8)
    )
    origin = origin[valid]
    end = end[valid]
    length = length[valid]
    hit = a["hit"][valid] != 0
    unit = (end - origin) / length[:, None]
    free_end = np.where(hit, np.maximum(0.0, length - 0.025), length)
    mask = np.zeros(N, dtype=bool)
    for d in np.arange(0.0, 1.50001, 0.025):
        active = d < free_end
        if active.any():
            mask[indices(origin[active] + unit[active] * d)] = True
    mask[indices(end[~hit])] = True
    occupied = indices(end[hit])
    mask[occupied] = False
    return mask, occupied


# Shared independent URDF/ray replay definitions copied before V1 scoring.
import argparse, zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tag", required=True)
parser.add_argument("--output-dir", required=True, type=Path)
parser.add_argument(
    "--mount-output-dir",
    type=Path,
    help="Output root for CARE_FIXED_MOUNT_AUDIT fixed-support and moving-link reports",
)
parser.add_argument(
    "--source-report",
    type=Path,
    help="Original body replay that authenticated a subsequently compacted adapter log",
)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
rec = json.loads((STUDY / "runs" / (args.tag + ".json")).read_text())
assert rec["status"] == "COMPLETE"
archive = (
    STUDY
    / "fixed/runtime"
    / (
        "CAREPlanner_C5_RESULT_phase_e_goal_"
        + rec["case"]
        + "_"
        + rec["batch"]
        + ".zip"
    )
)
bagdir = (
    Path(os.environ["CARE_RUN_SCRATCH"]) / "body_replay"
    if "CARE_RUN_SCRATCH" in os.environ
    else Path("/tmp/careplanner_joint_replay")
)
bagdir.mkdir(exist_ok=True)
bagpath = bagdir / (args.tag + "_geometry.bag")
if not bagpath.exists():
    with zipfile.ZipFile(archive) as payload, bagpath.open("wb") as target:
        import shutil

        with payload.open("run/geometry_observations.bag") as source:
            shutil.copyfileobj(source, target)
robot = URDF.from_xml_file(
    str(
        STUDY
        / "fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    )
)
primitives = load_collision_primitives(robot)
runtime = SimpleNamespace(
    primitives=primitives,
    chains=[find_chain_joints(robot, "base_link", p["link"]) for p in primitives],
)
history = []
times = []
states = []
prior = None
prior_time = None
last_seen = np.full(N, -np.inf)
occupied = np.zeros(N, dtype=bool)
packets = []
provenance = set()
first_free = np.full(N, np.inf)
bag_digest = hashlib.sha256()
with bagpath.open("rb") as stream:
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        bag_digest.update(chunk)
with rosbag.Bag(str(bagpath)) as bag:
    for topic, msg, t in bag.read_messages(
        topics=[
            "/care_arm/joint_states",
            "/care_planner/confidence_map/initial_snapshot",
            "/care_planner/perception/valid_interval_tof_rays",
            "/care_planner/perception/tof_ray_observations/source_provenance",
        ]
    ):
        receipt = t.to_sec()
        if topic.endswith("joint_states"):
            qmap = dict(zip(msg.name, msg.position))
            states.append(
                (msg.header.stamp.to_nsec(), [qmap[n] for n in DEFAULT_JOINT_NAMES])
            )
        elif topic.endswith("source_provenance"):
            p = json.loads(msg.data)
            provenance.add(
                (
                    int(p["fused_stamp_sec"]),
                    int(p["fused_stamp_nsec"]),
                    p["ray_data_sha256"],
                )
            )
        elif topic.endswith("/initial_snapshot") and prior is None:
            a = array(msg)
            xyz = np.stack([a[s] for s in "xyz"], axis=1)
            assert len(a) == N
            ids = indices(xyz)
            assert len(ids) == N and len(np.unique(ids)) == N
            prior = np.zeros(N, dtype=bool)
            prior[ids] = (a["confidence"] > 0.5) & (a["occupancy"] <= 0.5)
            initial_confidence = np.empty(N)
            initial_confidence[ids] = a["confidence"]
            initial_occupancy = np.empty(N)
            initial_occupancy[ids] = a["occupancy"]
            prior_time = max(receipt, msg.header.stamp.to_sec())
        elif topic.endswith("valid_interval_tof_rays"):
            packets.append(
                (
                    msg.header.stamp.secs,
                    msg.header.stamp.nsecs,
                    hashlib.sha256(msg.data).hexdigest(),
                    receipt,
                )
            )
            free, hits = integrate(array(msg))
            occupied[hits] = True
            free &= ~occupied
            available = max(receipt, msg.header.stamp.to_sec())
            last_seen[free] = available
            first_free[free] = np.minimum(first_free[free], available)
            times.append(available)
            history.append(last_seen.copy())
# The immutable, CRC-checked source remains inside the per-window archive.
# Avoid retaining80 redundant extracted bags (16.26GiB); all ray inputs have
# now been read, and the exact working-copy digest is recorded in the report.
bag_bytes = bagpath.stat().st_size
bagpath.unlink()
assert prior is not None and times == sorted(times)
window = rec["result"]["benchmark_window"]
lo = window["start_ros_ns"] / 1e9
hi = window["end_ros_ns"] / 1e9
assert prior_time <= lo
selected, initial_q = select_joint_window(states, window["start_ros_ns"], window["end_ros_ns"])
initial_body = cells(runtime, initial_q, 0.0)
initial_self_tolerant = cells(runtime, initial_q, 2e-6)
self_mask = np.zeros(N, dtype=bool)
self_mask[initial_self_tolerant] = True
environment = rec.get("actual_environment", {})
clearance = float(environment.get("CARE_INITIAL_WRIST_CLEARANCE_M", 0.0))
link_clearances = json.loads(environment.get("CARE_INITIAL_LINK_CLEARANCE_M", "{}"))
assert (
    np.isfinite(clearance) and clearance >= 0.0 and not (clearance and link_clearances)
)
assert all(np.isfinite(x) and x >= 0.0 for x in link_clearances.values())
inflation = link_clearances or (
    dict.fromkeys(WRIST_LINKS, clearance) if clearance else {}
)
bounded = any(inflation.values())
envelope = np.zeros(N, dtype=bool)
envelope[cells(runtime, initial_q, 2e-6, link_clearances=inflation)] = True
assert not np.any(prior & ~envelope), (
    "Pre-arm FREE exceeds the declared initial geometry"
)
assert not bounded or np.any(prior & ~self_mask), (
    "The declared initial prior was not applied"
)
allowed_initial = np.zeros(N, dtype=bool)
allowed_initial[initial_body] = True
if bounded:
    allowed_initial |= prior
counts = {
    str(m): dict(
        samples=0,
        unobserved_samples=0,
        unobserved_unique=set(),
        first_counterexamples=[],
    )
    for m in (0.0, 0.01)
}
envelope_bad_samples = np.zeros(N, dtype=int)
motion_started = False
for stamp, q in selected:
    motion_started = (
        motion_started or max(abs(a - b) for a, b in zip(q, initial_q)) > 1e-4
    )
    k = bisect.bisect_right(times, stamp) - 1
    seen = history[k] if k >= 0 else np.full(N, -np.inf)
    recent = stamp - seen <= 100.0 * np.log(2.0)
    for margin in (0.0, 0.01):
        if margin > 0 and not motion_started:
            continue
        ids = cells(runtime, q, margin)
        bad = ids[~(allowed_initial[ids] | recent[ids])]
        c = counts[str(margin)]
        c["samples"] += 1
        if margin > 0:
            envelope_bad_samples[bad] += 1
        if len(bad):
            c["unobserved_samples"] += 1
            c["unobserved_unique"].update(int(i) for i in bad)
            if len(c["first_counterexamples"]) < 5:
                c["first_counterexamples"].append(
                    dict(
                        measured_stamp_s=stamp,
                        points=COORDS[bad[:8]].tolist(),
                        preceding_ray_available_s=times[k] if k >= 0 else None,
                    )
                )
for c in counts.values():
    c["unobserved_unique"] = len(c["unobserved_unique"])
gains = []
mechanism = O / "rolling_mechanism_inputs.json"
if mechanism.exists():
    row = next(
        (
            w
            for w in json.loads(mechanism.read_text())["windows"]
            if w["tag"] == args.tag
        ),
        None,
    )
    if row:
        for episode in row["episodes"]:
            for event in episode["matched_point_gain_events"]:
                stamp = event["query_ros_s"]
                k = bisect.bisect_right(times, stamp) - 1
                for point in event["points"]:
                    ids = indices(np.asarray([point]))
                    assert len(ids) == 1
                    cell = int(ids[0])
                    seen = history[k][cell] if k >= 0 else -np.inf
                    gains.append(
                        dict(
                            event_id=event["event_id"],
                            observation_token=event["observation_token"],
                            point=point,
                            query_ros_s=stamp,
                            trusted_initial_free=bool(prior[cell]),
                            initial_body=bool(cell in initial_body),
                            preceding_raw_free_available_s=float(seen)
                            if np.isfinite(seen)
                            else None,
                            fresh_recorded_free_at_query=bool(
                                stamp - seen <= 100.0 * np.log(2.0)
                            ),
                        )
                    )
adapter = (
    STUDY
    / "fixed/runtime/logs/c5_5_vbc_gcdf_regime"
    / ("phase_e_goal_" + rec["case"] + "_" + rec["batch"])
    / "run/valid_interval_rays.jsonl"
)
# The adapter links transformed packets back to unchanged measured input bytes.
links = {}
if adapter.exists():
    for line in adapter.read_text().splitlines():
        row = json.loads(line)
        if row.get("status") == "published":
            links[(row["input_stamp_ns"], row["output_sha256"])] = row["input_sha256"]


def has_source(p):
    original = links.get((p[0] * 1000000000 + p[1], p[2]))
    return original is not None and (p[0], p[1], original) in provenance


matched = sum(has_source(p) for p in packets)
in_task = [p for p in packets if lo <= p[3] <= hi]
exact_task = sum(has_source(p) for p in in_task)
provenance_source = (
    "local_adapter_log" if adapter.exists() else "adapter_log_unavailable"
)
if not adapter.exists() and args.source_report:
    source = json.loads(args.source_report.read_text())
    if (
        source["raw_bag_source"]["sha256"],
        source["archive_sha256"],
        source["window_ros_s"],
        source["raw_packets"],
        source["task_packets"],
    ) != (
        bag_digest.hexdigest(),
        rec["result"]["archive_sha256"],
        [lo, hi],
        len(packets),
        len(in_task),
    ):
        raise ValueError(
            "Archived packet provenance refers to a different bag or scoring window"
        )
    matched = source["exact_source_packets"]
    exact_task = source["exact_task_source_packets"]
    provenance_source = str(args.source_report)
base_primitives = [p for p in primitives if p["link"] == "base_link"]
fixed_base = SimpleNamespace(
    primitives=base_primitives,
    chains=[find_chain_joints(robot, "base_link", p["link"]) for p in base_primitives],
)
fixed_shell = set(cells(fixed_base, initial_q, 0.01)) - set(
    cells(fixed_base, initial_q, 0.0)
)
cell_evidence = [
    dict(
        center_m=COORDS[i].round(6).tolist(),
        samples=int(envelope_bad_samples[i]),
        fixed_base_10mm_shell=(i in fixed_shell),
        initial_confidence=float(initial_confidence[i]),
        initial_occupancy=float(initial_occupancy[i]),
        initial_allowed=bool(allowed_initial[i]),
        ever_recorded_hit=bool(occupied[i]),
        first_free_ros_s=float(first_free[i]) if np.isfinite(first_free[i]) else None,
    )
    for i in np.flatnonzero(envelope_bad_samples)
]
report = dict(
    status="SAMPLED_DIAGNOSTIC_COMPLETE",
    tag=args.tag,
    strict_success=rec["result"]["strict_success"],
    raw_bag_source=dict(
        archive_member="run/geometry_observations.bag",
        bytes=bag_bytes,
        sha256=bag_digest.hexdigest(),
        redundant_working_copy_removed=True,
    ),
    archive_sha256=rec["result"]["archive_sha256"],
    window_ros_s=[lo, hi],
    map_grid_shape=SHAPE.tolist(),
    initial_environment_prior_free_cells=int(np.sum(prior & ~self_mask)),
    initial_known_self_map_cells=int(np.sum(prior & self_mask)),
    initial_wrist_clearance_m=clearance,
    initial_link_clearance_m=link_clearances,
    initial_prior_free_cells=int(prior.sum()),
    initial_trusted_free_map_cells=int(prior.sum()),
    initial_prior_available_s=prior_time,
    initial_body_cells=len(initial_body),
    raw_packets=len(packets),
    exact_source_packets=matched,
    task_packets=len(in_task),
    exact_task_source_packets=exact_task,
    packet_provenance_source=provenance_source,
    envelope_counterexample_cells=cell_evidence,
    margins=counts,
    release_point_gains=gains,
    qualifications=[
        __doc__,
        "Voxel centers inside the configured50mm map only; no whole-voxel or outside-map certificate.",
        "Every recorded task joint state is checked; motion between states and tracking latency remain uncertified.",
        "All pre-arm ray packets are discarded. The initial body and the independently checked, fixed initial clearance may justify sampled motion before ToF evidence arrives.",
        "The legacy initial_prior_free_cells field means the initial trusted free map, including startup sensor updates; it is not the configured geometric bootstrap. Initial body volume remains an explicit assumption.",
        "Finite hits only; origins shifted to source-stamped optical near planes by the adapter. Integration range.05..1.50/step.025/endpointguard.025 matches this study map; no calibrated physical ToF claim.",
        "A positive10mm diagnostic counterexample is an expanded envelope, not automatically physical body entry or contact.",
        "Raw endpoint hits remain occupied in this replay; clearance disagreements require classification rather than silent relabeling.",
    ],
)
np.savez_compressed(
    args.output_dir / (args.tag + "_first_free.npz"),
    first_free=first_free,
    initial_allowed=allowed_initial,
    coordinates=COORDS,
    lo=lo,
    hi=hi,
)
(args.output_dir / (args.tag + "_whole_body.json")).write_text(
    json.dumps(report, indent=2) + "\n"
)
if os.environ.get("CARE_FIXED_MOUNT_AUDIT", "false") == "true":
    from audit_mount_envelope import classify_window
    from compute_fixed_mount_mask import RobotGeometry, mask_record, write_json

    urdf = (
        STUDY
        / "fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    )
    output = args.mount_output_dir or args.output_dir
    geometry = RobotGeometry(urdf)
    mask = mask_record(geometry, LO, RES, 0.01, SHAPE.tolist())
    mask_sha = write_json(output / "fixed_mount_voxels.json", mask)
    classified = classify_window(
        geometry, mask, mask_sha, args.tag, archive, report,
        args.output_dir / (args.tag + "_first_free.npz"),
    )
    write_json(output / "a2" / (args.tag + ".json"), classified)
print(
    json.dumps(
        {
            k: v
            for k, v in report.items()
            if k not in ["qualifications", "release_point_gains"]
        },
        indent=2,
    )
)
