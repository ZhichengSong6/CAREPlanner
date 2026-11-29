"""Measured URDF clearances on the causal evidence grid, exact query witnesses and phase-matched tracking."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import RESOLUTION, RobotGeometry, distance, radius


NODES = (
    "_trajectory_vbc_selector_node",
    "_execution_vbc_audit_trajectory_vbc_selector_node",
)
LIFETIME = 100.0 * np.log(2.0)
JOINT_TOPIC = "/care_arm/joint_states"
PRIOR_TOPIC = "/care_planner/confidence_map/initial_snapshot"
RAY_TOPIC = "/care_planner/perception/valid_interval_tof_rays"


def quantiles(values):
    if len(values) == 0:
        return None
    minimum, p1, p5 = np.percentile(values, [0, 1, 5])
    return dict(min=float(minimum), p1=float(p1), p5=float(p5))


def aligned_positions(t, pos, target):
    if (
        len(t) < 2
        or np.any(np.diff(t) <= 0)
        or target.min() < t[0]
        or target.max() > t[-1]
    ):
        raise ValueError("Measured stream does not bracket the requested timestamps")
    hi = np.searchsorted(t, target)
    lo = np.maximum(hi - 1, 0)
    exact = t[hi] == target
    lo[exact] = hi[exact]
    gap = t[hi] - t[lo]
    alpha = np.divide(
        target - t[lo], gap, out=np.zeros(len(target), float), where=gap != 0
    )
    return pos[lo] + alpha[:, None] * (pos[hi] - pos[lo]), gap


def endpoint_transform(geometry):
    from urdf_parser_py.urdf import URDF
    from validate_visibility_oracle import find_chain_joints, joint_origin_transform

    path = geometry.path.with_name("Arm.urdf")
    robot = URDF.from_xml_string(path.read_bytes())
    full = find_chain_joints(robot, geometry.frame, "EE_link")
    wrist = "wrist_link3"
    after = False
    extrinsic = np.eye(4)
    for joint in full:
        if after:
            if joint.type != "fixed":
                raise ValueError(
                    "The endpoint calibration after the final motion link has changed"
                )
            extrinsic = extrinsic @ joint_origin_transform(joint)
        else:
            body = geometry.parents[joint.child]
            if (
                joint.parent != body.parent
                or joint.type != body.type
                or joint.axis != body.axis
                or not np.allclose(
                    joint_origin_transform(joint), joint_origin_transform(body)
                )
            ):
                raise ValueError("Endpoint and solid body kinematics differ")
        after |= joint.child == wrist
    if not after:
        raise ValueError("Endpoint calibration omits the last motion link")
    return wrist, extrinsic, hashlib.sha256(path.read_bytes()).hexdigest()


def tracking(z, geometry, stamps, measured, start, end):
    reference = {}
    count = 0
    with z.open("run/low_level_reference_state.csv") as stream:
        rows = csv.DictReader(
            line.decode()
            for line in stream
            if line[:1].isdigit() or line.startswith(b"%time")
        )
        for row in rows:
            stamp = int(row["field.header.stamp"])
            if not start <= stamp <= end:
                continue
            columns = {
                row["field.name" + str(i)]: float(row["field.position" + str(i)])
                for i in range(len(geometry.joints))
            }
            reference[stamp] = [columns[j] for j in geometry.joints]
            count += 1
    t = np.array(sorted(reference), dtype=np.int64)
    if not len(t):
        raise ValueError("No in-window commanded joint positions")
    commanded = np.array([reference[x] for x in t])
    actual, gaps = aligned_positions(stamps, measured, t)
    joint_error = np.percentile(np.abs(commanded - actual), 99, axis=0)
    wrist, extrinsic, calibration_sha = endpoint_transform(geometry)
    poses = geometry.poses([wrist], np.vstack([commanded, actual]))[wrist] @ extrinsic
    reference_xyz, actual_xyz = np.split(poses[:, :3, 3], 2)
    endpoint = np.linalg.norm(reference_xyz - actual_xyz, axis=1)
    return dict(
        command_samples=len(t),
        equal_stamp_republications=count - len(t),
        exact_measured_timestamps=int(np.sum(gaps == 0)),
        interpolated_measured_timestamps=int(np.sum(gaps != 0)),
        max_bracket_s=float(gaps.max()) * 1e-9,
        first_command_ros_ns=int(t[0]),
        last_command_ros_ns=int(t[-1]),
        sampling="each unique in-window reference header stamp; last published command at equal stamp, measured joint positions linearly interpolated between surrounding headers",
        joint_absolute_error_p99_rad=dict(
            zip(geometry.joints, map(float, joint_error))
        ),
        endpoint_frame="EE_link",
        endpoint_urdf_sha256=calibration_sha,
        endpoint_displacement_p99_m=float(np.percentile(endpoint, 99)),
    )


class Evidence:
    def __init__(self, initial, first_free_ns, first_hit_ns, free_history=None):
        self.initial = initial
        self.first_free = first_free_ns
        self.first_hit = first_hit_ns
        self.history = free_history
        self.lifetime_ns = int(np.floor(LIFETIME * 1e9))

    def unknown(self, t, ids):
        times = t[:, None]
        never = (self.first_hit[ids][None] > times) & ~self.initial[ids][None]
        unknown = never & (self.first_free[ids][None] > times)
        if self.history is not None:
            could_expire = never & (
                self.first_free[ids][None] < times - self.lifetime_ns
            )
            for col in np.flatnonzero(could_expire.any(axis=0)):
                cell_times = self.history.get(int(ids[col]), [])
                if not len(cell_times):
                    raise ValueError(
                        "No raw observations for a previously supported cell"
                    )
                r = np.flatnonzero(could_expire[:, col])
                at = np.searchsorted(cell_times, t[r], side="right") - 1
                unknown[r, col] = (at < 0) | (
                    cell_times[np.maximum(at, 0)] < t[r] - self.lifetime_ns
                )
        return unknown


def measured_evidence(z, body, audit, ledger, geometry, start, end):
    source = body["raw_bag_source"]
    data = z.read(source["archive_member"])
    digest = hashlib.sha256(data).hexdigest()
    if digest != source["sha256"] or digest != audit["bag_sha256"]:
        raise ValueError("Measured state and ToF bag is not the A2 recording")
    with np.load(ledger) as f:
        if not np.array_equal(f["coordinates"], replay.COORDS):
            raise ValueError("First-free ledger has unexpected geometry")
        if not np.array_equal(
            np.rint(np.array([f["lo"], f["hi"]]) * 1e9).astype(np.int64), [start, end]
        ):
            raise ValueError("First-free ledger window differs from measured run")
        free = np.asarray(f["first_free"], float)
        ledger_initial = np.asarray(f["initial_allowed"], bool).copy()
    inf = np.iinfo(np.int64).max
    ft = np.full(len(free), inf, dtype=np.int64)
    finite = np.isfinite(free)
    ft[finite] = np.rint(free[finite] * 1e9).astype(np.int64)
    hit = np.full(len(free), inf, dtype=np.int64)
    history = (
        {} if finite.any() and end - int(ft[finite].min()) > LIFETIME * 1e9 else None
    )
    stamped = {}
    packets = in_window = 0
    initial_snapshot = None
    map_prior, map_occupied = np.zeros((2, len(free)), bool)
    replayed_first = np.full(len(free), inf, np.int64)
    all_occupied = np.zeros(len(free), bool)
    with open_bag(data) as bag:
        for topic, msg, received in bag.read_messages(
            topics=[JOINT_TOPIC, PRIOR_TOPIC, RAY_TOPIC]
        ):
            if topic == JOINT_TOPIC:
                positions = dict(zip(msg.name, msg.position))
                tick = msg.header.stamp.to_nsec()
                q = [positions[j] for j in geometry.joints]
                if tick in stamped and stamped[tick] != q:
                    raise ValueError("Conflicting measured joint samples at one stamp")
                stamped[tick] = q
            elif topic == PRIOR_TOPIC:
                if initial_snapshot is not None:
                    raise ValueError(
                        "Multiple full initial snapshots require a map epoch"
                    )
                cells = replay.array(msg)
                ids = replay.indices(np.stack([cells[j] for j in "xyz"], axis=1))
                if len(np.unique(ids)) != len(ledger_initial) or len(ids) != len(
                    ledger_initial
                ):
                    raise ValueError(
                        "Initial snapshot does not cover every grid center"
                    )
                occupied = cells["occupancy"] > 0.5
                map_occupied[ids[occupied]] = True
                map_prior[ids[(cells["confidence"] > 0.5) & ~occupied]] = True
                initial_snapshot = max(msg.header.stamp.to_nsec(), received.to_nsec())
            else:
                packets += 1
                in_window += start <= received.to_nsec() <= end
                available = max(received.to_nsec(), msg.header.stamp.to_nsec())
                rays = replay.array(msg)
                free_mask, hits = replay.integrate(rays)
                all_occupied[hits] = True
                observed = free_mask & ~all_occupied
                replayed_first[observed] = np.minimum(
                    replayed_first[observed], available
                )
                if history is not None:
                    for cell in np.flatnonzero(observed):
                        history.setdefault(int(cell), []).append(available)
                np.minimum.at(hit, hits, available)
    if (
        initial_snapshot is None
        or initial_snapshot > start
        or packets != body["raw_packets"]
        or in_window != body["exact_task_source_packets"]
    ):
        raise ValueError(
            "Full initial snapshot or source-authenticated task ToF coverage is incomplete"
        )
    if not np.array_equal(ft, replayed_first):
        raise ValueError(
            "Whole-grid first-free times differ from the authenticated raw ToF replay"
        )
    if history is not None:
        history = {k: np.array(v, dtype=np.int64) for k, v in history.items()}
    stamps = np.array(sorted(stamped), dtype=np.int64)
    poses = np.array([stamped[t] for t in stamps])
    first_pose = poses[np.flatnonzero(stamps <= start)[-1]]
    initial_body = np.zeros(len(ft), bool)
    frames = geometry.poses(geometry.geometry_by_link, first_pose)
    for primitive in geometry.primitives:
        tf = frames[primitive["link"]][0] @ primitive["origin"]
        ids = candidate_box(tf[None, :3, 3], radius(primitive) + 1e-8)
        local = (replay.COORDS[ids] - tf[:3, 3]) @ tf[:3, :3]
        initial_body[ids[distance(primitive, local) <= 1e-8]] = True
    bounded = body["initial_wrist_clearance_m"] > 0 or any(
        body["initial_link_clearance_m"].values()
    )
    certified = initial_body | map_prior if bounded else initial_body
    if not np.array_equal(certified, ledger_initial):
        raise ValueError(
            "First-free initial mask differs from the recorded map and task-start measured geometry"
        )
    initial = certified | map_occupied
    meta = dict(
        initial_snapshot_ros_ns=initial_snapshot,
        grid_cells=len(initial),
        initial_allowed_or_occupied_cells=int(initial.sum()),
        certified_initial_body_cells=int(initial_body.sum()),
        certified_prior_free_cells=int((certified & ~initial_body).sum()),
        initial_known_occupied_cells=int(map_occupied.sum()),
        raw_rays_recomputed_entire_grid=True,
        source_verified_task_packets=in_window,
        input_packets=packets,
        finite_first_free_cells=int(finite.sum()),
        hit_cells=int(np.sum(hit < inf)),
        first_free_ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
        free_confidence_lifetime_s=LIFETIME,
        time="each packet available at max(header stamp, bag receipt)",
        longest_possible_free_age_s=float((end - int(ft[finite].min())) * 1e-9)
        if finite.any()
        else None,
    )
    return Evidence(initial, ft, hit, history), stamps, poses, meta


def candidate_box(xyz, reach):
    lo = np.maximum(
        0,
        np.ceil((xyz.min(axis=0) - reach - replay.LO) / RESOLUTION - 1e-9).astype(int),
    )
    hi = np.minimum(
        replay.SHAPE - 1,
        np.floor((xyz.max(axis=0) + reach - replay.LO) / RESOLUTION + 1e-9).astype(int),
    )
    if np.any(hi < lo):
        return np.array([], int)
    i, j, k = np.ogrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1]
    return ((i * replay.SHAPE[1] + j) * replay.SHAPE[2] + k).ravel()


def distance_chunk(geometry, evidence, t, q, search_radius):
    transforms = geometry.poses(geometry.geometry_by_link, q)
    minima = np.full((2, len(t)), np.inf)
    cells = np.full((2, len(t)), -1, dtype=int)
    owners = np.full((2, len(t)), -1, dtype=int)
    for number, p in enumerate(geometry.primitives):
        pose = transforms[p["link"]] @ p["origin"]
        xyz = pose[:, :3, 3]
        ids = candidate_box(xyz, radius(p) + search_radius)
        ids = ids[~evidence.initial[ids]]
        if not len(ids):
            continue
        unknown = evidence.unknown(t, ids)
        keep = unknown.any(axis=0)
        if not np.any(keep):
            continue
        ids, unknown = ids[keep], unknown[:, keep]
        local = np.einsum(
            "nci,nij->ncj", replay.COORDS[ids][None] - xyz[:, None], pose[:, :3, :3]
        )
        ds = np.where(unknown, distance(p, local), np.inf)
        arg = np.argmin(ds, axis=1)
        best = ds[np.arange(len(t)), arg]
        for cat in (0,) if p["link"] in geometry.fixed_links else (0, 1):
            update = best < minima[cat]
            minima[cat, update] = best[update]
            cells[cat, update] = ids[arg[update]]
            owners[cat, update] = number
    return minima, cells, owners


def full_grid_distance(geometry, evidence, t, q):
    output = [[], [], []]
    for start in range(0, len(t), 96):
        batch = slice(start, start + 96)
        # All centers closer than the retained distance must lie inside a primitive's
        # enclosing sphere expanded by this radius. Expand until every pose has a witness.
        cap = 0.06
        while True:
            result = distance_chunk(geometry, evidence, t[batch], q[batch], cap)
            if np.all(result[0] <= cap):
                break
            cap *= 2
            if cap > 4:
                raise ValueError("No in-grid UNKNOWN witness for one or more poses")
        for col, value in zip(output, result):
            col.append(value)
    distances, cells, owners = (np.concatenate(col, axis=1) for col in output)
    summaries = {}
    half = RESOLUTION / 2
    for i, name in enumerate(("all_links", "moving_links_only")):
        center = np.maximum(distances[i], 0)
        # A grid cube contains its insphere and is contained in its circumsphere.
        lower = np.maximum(0, center - np.sqrt(3) * half)
        upper = np.maximum(0, center - half)
        smallest = int(np.argmin(center))
        summaries[name] = dict(
            to_centers_m=quantiles(center),
            to_closed_cubes_lower_m=quantiles(lower),
            to_closed_cubes_upper_m=quantiles(upper),
            cube_zero_proven_samples=int(np.sum(upper == 0)),
            center_contact_samples=int(np.sum(distances[i] <= 1e-8)),
            samples=len(t),
            min_witness=dict(
                ros_ns=int(t[smallest]),
                xyz_m=replay.COORDS[cells[i, smallest]].round(8).tolist(),
                link=geometry.primitives[owners[i, smallest]]["link"],
                primitive=geometry.primitives[owners[i, smallest]]["name"],
                signed_center_distance_m=float(distances[i, smallest]),
            ),
        )
    return summaries


def receipt_scope(case, record, geometry, t, q, start, end):
    result = {}
    for node in NODES:
        basename = "map.jsonl." + node + ".jsonl"
        local = case / "receipts" / basename
        original = Path(
            record["actual_environment"]["CARE_AUDIT_MAP_EVIDENCE"]
            + "."
            + node
            + ".jsonl"
        )
        path = next((p
            for p in (
                local,
                Path(str(local) + ".gz"),
                original,
                Path(str(original) + ".gz"),
            )
            if p.is_file()), None)
        if path is None:
            manifest = case / 'round2_evidence.json'
            source = (json.loads(manifest.read_bytes()).get('map_receipts', {}).get(node, {})
                      if manifest.is_file() else {})
            if source.get('availability') != 'no_execution_queries' or source.get('records') != 0:
                raise FileNotFoundError('Missing original map queries for ' + node)
            result[node] = dict(in_window_replies=0, at_measured_header_stamp=0,
                                queries_including_unknown=0, simultaneous_unknown_witnesses=0,
                                explicit_upper_bound_m_at_witnesses=quantiles([]),
                                max_queried_points_in_one_reply=0, availability='no_execution_queries')
            continue
        opened = gzip.open if path.suffix == ".gz" else open
        count = unknown_count = exact = 0
        point_counts = []
        uppers = []
        with opened(path, "rt") as fp:
            for reply in map(json.loads, fp):
                stamp = int(reply["map_stamp_ns"])
                if not start <= stamp <= end:
                    continue
                if reply.get("truncated"):
                    raise ValueError("Truncated online map evidence")
                count += 1
                points = reply["points"]
                point_counts.append(len(points))
                unknown = [
                    v[:3]
                    for v in points
                    if v[5] and v[6] <= 0.5 and v[3] <= 0.5 and v[4] <= 0.5
                ]
                idx = np.searchsorted(t, stamp)
                matching = idx < len(t) and t[idx] == stamp
                exact += int(matching)
                if not unknown:
                    continue
                unknown_count += 1
                if matching:
                    pose = geometry.poses(geometry.geometry_by_link, q[idx : idx + 1])
                    mind = np.inf
                    for p in geometry.primitives:
                        tf = pose[p["link"]][0] @ p["origin"]
                        local_xyz = (np.asarray(unknown) - tf[:3, 3]) @ tf[:3, :3]
                        mind = min(mind, distance(p, local_xyz).min())
                    uppers.append(max(0.0, mind))
        result[node] = dict(
            in_window_replies=count,
            at_measured_header_stamp=exact,
            queries_including_unknown=unknown_count,
            simultaneous_unknown_witnesses=len(uppers),
            explicit_upper_bound_m_at_witnesses=quantiles(uppers),
            max_queried_points_in_one_reply=max(point_counts, default=0),
        )
    return result


def measure(workspace, previous, case, tag, audit, body, first):
    record = json.loads((case / "baseline/runs" / (tag + ".json")).read_bytes())
    run = case / "baseline/fixed/runtime"
    urdf_rel = Path("src/arm_description/urdf/Arm_with_self_filter_collision.urdf")
    urdf = next(
        p
        for p in (run / urdf_rel, previous / "replay_runtime" / urdf_rel)
        if p.is_file()
    )
    geometry = RobotGeometry(urdf)
    signature_path = case / "baseline/versions" / tag / "runtime_sha256.json"
    if not signature_path.is_file():
        signature_path = Path(record["runtime_manifest"])
    signature = json.loads(signature_path.read_bytes())
    for filename in (urdf.name, "Arm.urdf"):
        source = urdf.with_name(filename)
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != signature["runtime/" + str(urdf_rel.with_name(filename))]
        ):
            raise ValueError(
                "Kinematic model differs from the run's deployment manifest"
            )
    if (
        audit["urdf_sha256"] != geometry.sha
        or audit["archive_sha256"] != body["archive_sha256"]
        or audit["archive_sha256"] != record["result"]["archive_sha256"]
    ):
        raise ValueError("A2 audit, bag, signed run or robot identity differs")
    archive = next(run.glob("*live_" + tag + ".zip"))
    bounds = record["result"]["benchmark_window"]
    start, end = bounds["start_ros_ns"], bounds["end_ros_ns"]
    with ZipFile(archive) as z:
        goal = json.loads(z.read("run/goal_stop_status.json"))
        evidence, stamps, poses, meta = measured_evidence(
            z, body, audit, first, geometry, start, end
        )
        errors = tracking(z, geometry, stamps, poses, start, end)
    selection = (start <= stamps) & (stamps <= end)
    t, q = stamps[selection], poses[selection]
    if len(t) != int(body["margins"]["0.0"]["samples"]):
        raise ValueError("Measured poses do not cover the original whole-body audit")
    full = full_grid_distance(geometry, evidence, t, q)
    maps = receipt_scope(case, record, geometry, t, q, start, end)
    return dict(
        archive_sha256=body["archive_sha256"],
        bag_sha256=audit["bag_sha256"],
        urdf_sha256=geometry.sha,
        goal=dict(
            strict_success=record["result"]["strict_success"],
            success_elapsed_wall_s=goal["success_elapsed_wall_s"],
        ),
        tracking=errors,
        unknown_distance=dict(
            replayed_full_grid=full,
            source=meta,
            online_partial_receipts=maps,
            primary_definition="minimum Euclidean distance between any measured URDF collision solid and any in-map UNKNOWN grid center, on the independent causal evidence replay; percentiles over joint samples",
            unknown_model="initial admitted body/prior and initial known occupied are known. Source-matched ToF free cells are known while fresh; recorded first-return hits are occupied",
            grid_box_definition="bounds for the full closed 50 mm cubes. Both bounds zero is an exact intersection; occupied cells are separate from UNKNOWN",
            online_full_grid_recorded_during_motion=False,
            online_scope="Only an initial full grid was recorded. Native VBC receipts cover their queried cells. A simultaneous UNKNOWN witness bounds the full online minimum from above at that sample; the online full-window distribution is unidentified.",
        ),
    )
