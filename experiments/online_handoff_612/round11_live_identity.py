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
    "CARE_KNOWN_GROUND_ENABLED",
    "CARE_ANALYTIC_GROUND_APPLY",
    "CARE_KNOWN_GROUND_FILE",
    "CARE_ANALYTIC_GROUND_FILE",
    "CARE_VBC_UNKNOWN_POLICY",
    "CARE_RESEARCH_PROFILE",
    "CARE_SIM_CLOCK_DEADLINES",
    "CARE_HOLD_TIMELINE",
    "CARE_REQUEST_INVARIANT",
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
