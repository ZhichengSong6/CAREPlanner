#!/usr/bin/env python3
"""Write the allowlisted runtime environment of the actual nodes behind ROS, once per window."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from xmlrpc.client import ServerProxy


FLAGS = (
    "CARE_HOLD_REENTRY",
    "CARE_TASK_ATTEMPT_TRACE",
    "CARE_LOADED_CODE_TRACE",
    "CARE_WINDOW_TARGET_SIM_S",
    "CARE_REQUEST_TRANSPORT_FIX",
    "CARE_NAMED_FAILURE_TERMINAL",
    "CARE_IMMUTABLE_MAP_SNAPSHOT",
    "CARE_SOURCE_CLOCK_BARRIER",
    "CARE_WRIST_AUDIT_SPARSE",
    "CARE_PLAN_PHASE_TRACE",
    "CARE_CONSTRAINT_MULTIPLIERS",
    "CARE_MONITOR_PREDICTION_FIX",
    "CARE_TRACKING_GRID_DIAGNOSTICS",
    "CARE_KNOWN_GROUND_ENABLED",
    "CARE_ANALYTIC_GROUND_APPLY",
    "CARE_KNOWN_GROUND_FILE",
    "CARE_ANALYTIC_GROUND_FILE",
    "CARE_VBC_UNKNOWN_POLICY",
    "CARE_RESEARCH_PROFILE",
    "CARE_SIM_CLOCK_DEADLINES",
    "CARE_HOLD_TIMELINE",
    "CARE_REQUEST_INVARIANT",
    "CARE_REQUEST_INVARIANT_RECOVERY",
    "CARE_QP_ITER_FALLBACK",
    "CARE_FIXED_HANDOFF_DIAGNOSTIC",
    "CARE_NO_RETURN_FREE",
    "CARE_NO_RETURN_INTRINSICS",
    "CARE_NO_RETURN_FREE_MAX_DEPTH",
    "CARE_TOF_NEAR_GUARD",
    "CARE_TOF_RENDER_NEAR",
    "CARE_MAP_PIPELINE_DIAGNOSTICS",
    "CARE_ROUTE_HINTS_ALL_FREE",
    "CARE_KINEMATIC_FEASIBLE_BOUNDS",
    "CARE_DIAGNOSTIC_RUN",
    "CARE_DIAGNOSTIC_PRIOR_CELL_FILTER",
    "CARE_PRIOR_DEPENDENCY_TRACE",
    "CARE_GCDF_REVIEW_PRIORITY",
    "CARE_SOLVER_MARGIN_CONSISTENT",
    "CARE_SENSOR_ONLY",
    "CARE_SELF_VOLUME_ONLY",
    "CONFIDENCE_MAP_CONFIG_FILE",
    "CARE_SIM_SEED",
    "CARE_WINDOW_CLOCK",
    "CARE_ENABLE_RGB",
    "CARE_RENDERER",
    "CARE_UNIFIED_MARGIN",
    "CARE_SPEED_CAP_FROM_ENVELOPE",
    "CARE_REPLAN_LADDER",
    "CARE_LIVENESS_WATCHDOG",
    "CARE_FINAL_FAILURE_RECOVERY",
    "ACTUATOR_COMMAND_WATCHDOG",
    "VBC_SWEPT_VOLUME_MARGIN_M",
    "EXECUTION_VBC_SWEPT_VOLUME_MARGIN_M",
    "CARE_BRAKE_START_ENVELOPE_FILE",
    "CARE_CERTIFIED_HANDOFF_OVERLAP_SIM_S",
    "CARE_CERTIFIED_HANDOFF_P99_SIM_S",
    "CARE_CERTIFIED_HANDOFF_PIPELINE",
    "CARE_CERTIFIED_HANDOFF_TRACE",
    "CARE_J1_FINISH_CERTIFIED_PATH",
    "CARE_J1_RECOVER_CERTIFIED_PATH",
    "CARE_J1_REGISTERED_PROFILE_FILE",
)
NODES = (
    "/confidence_map_node",
    "/trajectory_vbc_selector_node",
    "/execution_vbc_audit/trajectory_vbc_selector_node",
    "/local_sparse_scp_planner_node",
    "/optimized_trajectory_continuity",
    "/gazebo",
    "/valid_interval_ray_adapter",
)
PARAMS = (
    "/confidence_map_node/confidence_map/resolution",
    "/confidence_map_node/confidence_map/ray_observation_topic",
    "/confidence_map_node/confidence_map/ray_step",
    "/confidence_map_node/confidence_map/ray_endpoint_guard_distance",
    "/confidence_map_node/current_body_prior/link_inflation_radius",
    "/use_sim_time",
    "/care_arm/arm_group_velocity_controller/type",
)
C5_PUBLISHERS = {
    "/care_planner/local_planner/request_invariant": "/care_request_invariant",
    "/care_planner/local_planner/request_invariant_state": "/local_sparse_scp_planner_node",
    "/care_planner/final_gcdf/priority_timing": "/c5_4_local_scp_cdf_selector",
}


def response(value):
    if value[0] != 1:
        raise RuntimeError(value[1])
    return value[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review_processes(ids, runtime, desired, build):
    sources = {
        "/local_sparse_scp_planner_node": "devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node",
        "/c5_4_local_scp_cdf_selector": "devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node",
        "/care_request_invariant": "src/egocentric_arm_planner/scripts/request_invariant_node.py",
    }
    findings, errors = {}, []
    for node, name in sources.items():
        observed = ids.get("nodes", {}).get(node, {})
        environment = {k: observed.get("environment", {}).get(k) for k in desired}
        source = str(runtime / name)
        if name in build["binaries"]:
            expected = build["binaries"][name]["sha256"]
            actual = observed.get("executable_sha256")
        else:
            expected = build["changed_sources"][name]
            actual = observed.get("scripts", {}).get(source)
        if actual != expected or environment != desired:
            errors.append("c5_active_contract_" + node.lstrip("/"))
        findings[node] = dict(environment=environment, expected_sha256=expected,
                              actual_sha256=actual, pid=observed.get("pid"))
    publishers = ids.get("c5_topic_publishers", {})
    for topic, node in C5_PUBLISHERS.items():
        if node not in publishers.get(topic, []):
            errors.append("c5_missing_active_publisher_" + topic.rsplit("/", 1)[-1])
    return dict(expected_controls=desired, nodes=findings, topic_publishers=publishers, errors=errors)


def await_c5r_processes(runtime, directory, native_file, timeout_s):
    """Complete the active three-node identity check before publishing the real arm token."""
    folder = Path(directory)
    evidence = folder / "active_nodes.json"
    deadline = time.monotonic() + timeout_s
    while not evidence.is_file() and time.monotonic() < deadline:
        time.sleep(.05)
    if not evidence.is_file():
        raise ValueError("The three active C5r process identities were not recorded before arming")
    desired = {k:"true" for k in ("CARE_REQUEST_INVARIANT", "CARE_GCDF_REVIEW_PRIORITY",
                                   "CARE_SOLVER_MARGIN_CONSISTENT")}
    receipt = review_processes(json.loads(evidence.read_text()), Path(runtime), desired,
                               json.loads(Path(native_file).read_text()))
    receipt.update(measured_monotonic_ns=time.monotonic_ns(), source_sha256=digest(evidence))
    (folder / "c5r_prearm.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if receipt["errors"]:
        raise ValueError("Active C5r process identity mismatch before arming: " + ",".join(receipt["errors"]))


def capture(directory):
    target = Path(directory) / "active_nodes.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    caller = "/round11_readonly_identity"
    socket.setdefaulttimeout(0.5)
    master = ServerProxy(os.environ["ROS_MASTER_URI"])
    nodes, parameters = {}, {}
    wanted = tuple(
        node
        for node in NODES
        if node != "/valid_interval_ray_adapter"
        or os.getenv("CARE_ROUND11_PHASE_SCOPE") != "released_1227"
    )
    if os.environ.get("CARE_REQUEST_INVARIANT") == "true":
        wanted = tuple(dict.fromkeys((*wanted, *C5_PUBLISHERS.values())))
    if os.environ.get("CARE_CERTIFIED_HANDOFF_PIPELINE") == "true":
        wanted += ("/trajectory_execution_manager_node", "/vbc_deadline_waypoint_rolling")
    until = time.monotonic() + 15
    # Runs in the existing supervisor's recorder group. This reader has no
    # publishers, changes no ROS parameter, and does not participate in arming.
    while time.monotonic() < until and len(nodes) < len(wanted):
        for name in wanted:
            if name in nodes:
                continue
            try:
                peer = ServerProxy(response(master.lookupNode(caller, name)))
                pid = response(peer.getPid(caller))
                proc = Path("/proc") / str(pid)
                selected = {}
                for part in (proc / "environ").read_bytes().split(b"\0"):
                    k, _, v = part.partition(b"=")
                    if k.decode(errors="replace") in FLAGS:
                        selected[k.decode()] = v.decode(errors="replace")
                exe = (proc / "exe").resolve(strict=True)
                scripts = [
                    os.fsdecode(arg)
                    for arg in (proc / "cmdline").read_bytes().split(b"\0")
                    if arg.endswith(b".py") and Path(os.fsdecode(arg)).is_file()
                ]
                files = {
                    k: digest(Path(selected[k]))
                    for k in FLAGS
                    if k in selected
                    and (k.endswith("_FILE") or k == "CONFIDENCE_MAP_CONFIG_FILE")
                    and Path(selected[k]).is_file()
                }
                nodes[name] = dict(
                    pid=pid,
                    executable=str(exe),
                    executable_sha256=digest(exe),
                    environment=selected,
                    file_sha256=files,
                    scripts={p: digest(Path(p)) for p in scripts},
                    acquired_wall_ns=time.time_ns(),
                )
            except (OSError, RuntimeError, ValueError):
                pass
        for p in PARAMS:
            if p not in parameters:
                try:
                    parameters[p] = response(master.getParam(caller, p))
                except (OSError, RuntimeError, ValueError):
                    pass
        if len(nodes) < len(wanted):
            time.sleep(0.3)
    pubs, subs, _ = response(master.getSystemState(caller))
    ns = "/care_arm/arm_group_velocity_controller/"
    controllers = {
        k: {topic: owners for topic, owners in v if topic.startswith(ns)}
        for k, v in (("publishers", pubs), ("subscribers", subs))
    }
    payload = dict(
        nodes=nodes,
        missing_nodes=sorted(set(wanted) - set(nodes)),
        parameters=parameters,
        controller_transport=controllers,
        c5_topic_publishers={t: names for t, names in pubs if t in C5_PUBLISHERS},
    )
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    capture(parser.parse_args().directory)
