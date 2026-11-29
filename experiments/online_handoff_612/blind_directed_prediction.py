"""Predict the directed cell using only the realized input curve, initial native grid and source clocks."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from audit_viewpoint_windows import RAW, FILTERED, PROVENANCE
from calibrate_tracking_envelope import MODEL
from monitor_grid_replay import GRID, states_from_grid
from run_round8_regression import digest, immutable, load
from run_round9_directed import GEOMETRY_TOL_RAD, TARGETS, paths
from score_certified_observation import EVENT, COMMITTED
from score_execution_recovery import physical_nonzero
from score_start_motion import score as start_motion
from slow_motion_attribution import archive_case, messages

DIRECTIONAL_SOURCES = (
    "blind_directed_prediction.py",
    "i4_replay_profile.py",
    "h4_scene.py",
    "h4_rays.py",
    "oracle_ray_model.py",
    "score_execution_recovery.py",
    "score_round9_directed.py",
    "score_start_motion.py",
    "audit_oracle_target_rays.py",
)


def algorithm_sources():
    directory = Path(__file__).resolve().parent
    project = directory.parents[1]
    actual = [directory / f for f in DIRECTIONAL_SOURCES]
    actual += [
        project / "src/egocentric_arm_planner/scripts" / f
        for f in ("certified_path_contract.py", "recovery_motion.py")
    ]
    return {str(path.relative_to(project)): digest(path) for path in actual}


def allowed_clocks(bag, adapter_rows):
    """Read message identity and header/source time. Individual ray values are never decoded."""
    raw = set()
    adapted = set()
    provenance = {}
    missing = set()
    for topic, m, _ in bag.read_messages(topics=[PROVENANCE, RAW, FILTERED]):
        if topic != PROVENANCE:
            if m.header.frame_id.lstrip("/") == "base_link":
                key = (m.header.stamp.to_nsec(), hashlib.sha256(m.data).hexdigest())
                (raw if topic == RAW else adapted).add(key)
            continue
        record = json.loads(m.data)
        fused = int(record["fused_stamp_sec"]) * 10**9 + int(record["fused_stamp_nsec"])
        key = fused, record["ray_data_sha256"]
        provenance[key] = [
            (
                int(s["sensor_id"]),
                int(s["source_stamp_sec"]) * 10**9 + int(s["source_stamp_nsec"]),
            )
            for s in record["sources"]
            if (s["source_stamp_sec"], s["source_stamp_nsec"])
            == (s["tf_request_stamp_sec"], s["tf_request_stamp_nsec"])
        ]
        if len(provenance[key]) != len(record["sources"]):
            missing.add(fused)
    matched = []
    processed = set()
    for r in adapter_rows:
        if r.get("status") != "published":
            continue
        fused = int(r["input_stamp_ns"])
        key = (fused, r["input_sha256"])
        if (
            key not in raw
            or key not in provenance
            or (fused, r["output_sha256"]) not in adapted
        ):
            missing.add(fused)
            continue
        processed.add(key)
        for head, ns in provenance[key]:
            if not 0 <= head < 8 or ns > fused:
                missing.add(fused)
                continue
            matched.append(
                dict(
                    head=head,
                    source_ns=ns,
                    fused_ns=fused,
                    raw_sha256=key[1],
                    adapted_sha256=r["output_sha256"],
                )
            )
    missing.update(k[0] for k in provenance if k not in processed)
    # H4 sorts the (fusion stamp, input payload SHA) pair before counting each
    # physical head frame once. Multiple payloads can have exactly the same stamp.
    return sorted(matched, key=source_order), sorted(missing)


def source_order(row):
    return row["fused_ns"], row["raw_sha256"], row["source_ns"], row["head"]


def forecast(
    scene,
    record,
    cell,
    source,
    cmd,
    end,
    missing,
    initial_state,
    curve_factory=None,
    witness=None,
):
    """Only the raster cell's state at certification and the source clocks enter this function."""
    from i4_replay_profile import Curve, writing_rows

    if initial_state != 0:
        return dict(available=False, reason="target_not_unknown_on_certified_input")
    curve = (curve_factory or Curve)(record)
    witness = witness or writing_rows
    limit = min(end, cmd + 20_000_000_000)
    seen = set()
    events = []
    for e in source:
        key = e["head"], e["source_ns"]
        if cmd < e["source_ns"] <= e["fused_ns"] <= limit and key not in seen:
            seen.add(key)
            events.append(e)
    if not events:
        return dict(available=False, reason="no_validated_head_clock_after_owned_start")
    times = np.array([(e["source_ns"] - cmd) * 1e-9 for e in events])
    q, _ = curve.sample(times)
    body, cameras = scene.optics.frames(q)
    first = None
    proof = []
    at_pose = set()
    for i, e in enumerate(events):
        if first is not None and e["fused_ns"] > first:
            break
        head = e["head"]
        cam = cameras[i, head]
        # This is the actual native25 map-raster branch used by I4 head_image.
        ray = scene.optics.rays(body[i], cam)
        state = int(scene.optics.map_rays(cam, ray)[0][cell])
        if times[i] >= curve.total:
            at_pose.add(head)
        if state:
            first = e["fused_ns"]
            proof.append(
                dict(
                    **e,
                    simulated_q=q[i].tolist(),
                    predicted_native_state=state,
                    simulated_writing_rows=witness(scene, body[i], cam, cell),
                )
            )
    missing_before = [n for n in missing if cmd < n <= (first or limit)]
    valid_negative = (
        first is None and limit == cmd + 20_000_000_000 and len(at_pose) == 8
    )
    valid = not missing_before and (first is not None or valid_negative)
    return dict(
        available=bool(valid),
        reason=(
            "missing_physical_source_identity"
            if missing_before
            else "first_simulated_write"
            if first is not None
            else "complete_negative"
            if valid_negative
            else "censored"
        ),
        predicted_write=first is not None if valid else None,
        first_predicted_fused_ns=first,
        first_predicted_fused_s=(first - cmd) / 1e9 if first is not None else None,
        first_predicted_source_s=min(
            ((p["source_ns"] - cmd) / 1e9 for p in proof), default=None
        ),
        source_frames=len(events),
        covered_horizon_s=(limit - cmd) * 1e-9,
        source_clock_last_after_start_s=times[-1],
        endpoint_heads=sorted(at_pose),
        original_head_ids=sorted({e["head"] for e in events}),
        missing_source_fused_ns=missing_before,
        first_source_witnesses=proof,
    )


def seal(root, arm, repeat):
    # This entry point has no access to target-update events or to future grid states.
    # Scoring opens its output before decoding observational outcomes.
    from h4_scene import Scene, TAGS
    from score_round9_directed import bound_parts

    stage, out, spec = paths(root, arm)
    reg = load(out / "preregistration.json")
    expected = reg["forecasts"][repeat - 1]
    valid = [a for a in load(out / "attempts" / (str(repeat) + ".json")) if a["valid"]]
    if len(valid) != 1:
        raise ValueError("A registered and fully recorded episode is required")
    attempt = valid[0]
    tag = attempt["tag"]
    contract = load(out / "blind_protocol.json")
    if contract["algorithm_files"] != algorithm_sources() or attempt[
        "blind_protocol_sha256"
    ] != digest(out / "blind_protocol.json"):
        raise ValueError(
            "The predictor must be frozen before observing the directed experiment"
        )
    case, archive, _ = archive_case(root, tag)
    runtime = case / "baseline/fixed/runtime"
    cache = out / "blind" / (tag + ".json")
    if cache.exists():
        result = load(cache)
        if result["archive_sha256"] != attempt["archive_sha256"] or result[
            "preregistration_sha256"
        ] != digest(out / "preregistration.json"):
            raise ValueError("Sealed blind prediction source changed")
        return result
    receipt = load(case / "baseline/runs" / (tag + ".json"))["result"]
    win = receipt["benchmark_window"]
    goal = load(spec)
    original = load(Path(expected["prediction"]))
    comp = load(case / "comparison.json")
    cell = TARGETS[arm]
    plant = load(
        stage.parent / "612_round7/g4" / TAGS["height_clutter"] / "validation.json"
    )
    robot_sha = digest((runtime / MODEL).with_name("Arm.urdf"))
    campaign = bool(
        comp["world_sha256"] == original["true_world_sha256"]
        and digest(runtime / MODEL) == original["collision_sha256"]
        and robot_sha == plant["robot_sha256"]
        and digest(archive) == attempt["archive_sha256"]
    )
    if not campaign:
        raise ValueError(
            "Predictor geometry or archived inputs differ from the registered experiment"
        )
    owners = start_motion(root, tag, out)["owners"]
    adapter = next(runtime.glob("logs/*/*/run/valid_interval_rays.jsonl"))
    visits = {}
    signed = {}
    events = []
    offers = {}
    starts = {}
    ends = {}
    with ZipFile(archive) as z:
        actuated = physical_nonzero(z, owners)
        verdict = defaultdict(list)
        for _, v in messages(z, "verification_outcome"):
            if v.get("committed") == "1":
                verdict[
                    (int(v["raw_candidate_stamp_ns"]), int(v["execution_stamp_ns"]))
                ].append(v)
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            request = "/care_planner/viewpoint/request"
            native = "/care_planner/viewpoint/event"
            for name, msg, _ in bag.read_messages(
                topics=[EVENT, COMMITTED, request, native]
            ):
                if name == COMMITTED:
                    signed[msg.header.stamp.to_nsec()] = msg
                elif name == EVENT:
                    value = json.loads(msg.data)
                    if value["event"] in (
                        "path_bound",
                        "committed",
                        "submitted",
                        "timed_profile",
                    ):
                        events.append(value)
                elif name == request:
                    value = json.loads(msg.data)
                    if (
                        value.get("action") == "offer"
                        and value.get("oracle_sha") == expected["spec_sha256"]
                    ):
                        offers[value["token"]] = value
                else:
                    fields = dict(x.split("=", 1) for x in msg.data.split() if "=" in x)
                    tok = fields.get("observation_token")
                    t = int(fields.get("ros_ns", 0))
                    kind = fields.get("event")
                    if kind in ("request_normal", "started"):
                        starts[tok] = min(starts.get(tok, t), t)
                    elif kind != "at_view" and tok in starts:
                        ends[tok] = min(ends.get(tok, t), t)
            bounds, parts = bound_parts(
                events, signed, verdict, actuated, reg["model_sha256"]
            )
            # Only read the initial raster explicitly named by a measured binding;
            # never inspect a subsequent map, including the one that wrote the target.
            source_keys = {
                (int(b["record"]["map_ns"]), b["record"]["map_sha256"])
                for b in bounds.values()
            }
            stamps = {k[0] for k in source_keys}
            for _, msg, _ in bag.read_messages(topics=[GRID]):
                t = msg.header.stamp.to_nsec()
                if t not in stamps:
                    continue
                grid = states_from_grid(msg)
                key = t, hashlib.sha256(grid.tobytes()).hexdigest()
                if key in source_keys:
                    visits[key] = grid
            clocks, missing = allowed_clocks(
                bag,
                (
                    json.loads(line)
                    for line in adapter.read_bytes().splitlines()
                    if line
                ),
            )
    outputs = {}
    scene = None
    for token, o in offers.items():
        item = dict(available=False, reason="missing_certified_owned_start")
        outputs[token] = item
        start = starts.get(token)
        end = ends.get(token, win["end_ros_ns"])
        physical = [
            p
            for p in parts
            if p["token"] == token
            and p["audit_valid"]
            and p.get("applied")
            and start is not None
            and start <= p["applied"]["t_ns"] <= end
        ]
        if not physical:
            continue
        first = min(physical, key=lambda p: p["applied"]["t_ns"])
        cmd = first["applied"]["t_ns"]
        rec = bounds[(token, first["path_id"])]["record"]
        grid = visits.get((int(rec["map_ns"]), rec["map_sha256"]))
        if (
            "segments" not in rec
            or grid is None
            or first["segment"] != 0
            or rec["envelope_sha256"] != reg["model_sha256"]
            or list(o.get("cell", [])) != goal["suggested_cell"]["index"]
            or np.max(np.abs(np.asarray(o["q"]) - goal["q1_star"])) > GEOMETRY_TOL_RAD
            or np.max(np.abs(np.asarray(rec["vertices"][-1]) - goal["q1_star"]))
            > GEOMETRY_TOL_RAD
        ):
            item["reason"] = "missing_or_mismatched_input_curve_grid_or_goal"
            continue
        if scene is None:
            scene = Scene(root, "height_clutter")
        item.update(
            forecast(scene, rec, cell, clocks, cmd, end, missing, int(grid[cell]))
        )
        base = cache.parent / (tag + "_" + str(o["id"]))
        curve_file = base.with_suffix(".profile.json")
        immutable(curve_file, rec)
        map_file = base.with_suffix(".initial.npz")
        np.savez_compressed(map_file, state=grid, map_ns=rec["map_ns"])
        clock_file = base.with_suffix(".clock.json")
        immutable(
            clock_file,
            [c for c in clocks if cmd < c["source_ns"] <= c["fused_ns"] <= end],
        )
        item.update(
            token=token,
            first_execution_ns=first["execution_stamp_ns"],
            first_owned_command=first["applied"],
            first_raw_ns=first["raw_candidate_stamp_ns"],
            first_audit_ns=first["audited_trajectory_stamp_ns"],
            live_path_id=rec["path_id"],
            initial_map_ns=rec["map_ns"],
            initial_map_sha256=rec["map_sha256"],
            initial_target_state=int(grid[cell]),
            curve_file=str(curve_file),
            curve_sha256=digest(curve_file),
            initial_map_file=str(map_file),
            initial_map_file_sha256=digest(map_file),
            clock_file=str(clock_file),
            clock_sha256=digest(clock_file),
        )
    report = dict(
        tag=tag,
        arm=arm,
        archive_sha256=attempt["archive_sha256"],
        world_sha256=comp["world_sha256"],
        collision_sha256=original["collision_sha256"],
        optical_urdf_sha256=robot_sha,
        target_flat=cell,
        preregistration_sha256=digest(out / "preregistration.json"),
        predictor_source_sha256=contract["algorithm_files"],
        original_registered_sha256=expected["prediction_sha256"],
        inputs="Certified timed curve, binding-time map, same-owner CommandStatus and source/TF/fusion clocks; no observed target updates or decoded ToF ranges",
        sessions=outputs,
    )
    immutable(cache, report)
    return report
