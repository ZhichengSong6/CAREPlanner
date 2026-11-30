"""Instrument a frozen native planner in place. Verify its exact original contents after removing the probe."""

import argparse
import hashlib
import json
from pathlib import Path
import re

LABEL = "CARE_C1_READONLY"
TOPIC = "/care_planner/local_planner/hold_accounting"
CPP = Path("src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp")
HDR = Path(
    "src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp"
)
LOCAL_HDR = CPP.parent / "c1_hold_probe.hpp"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def section(kind, code):
    return "// %s_%s_BEGIN\n%s\n// %s_%s_END\n" % (LABEL, kind, code, LABEL, kind)


def original(source):
    return re.sub(
        r"// CARE_C1_READONLY_(\w+)_BEGIN\n.*?\n// CARE_C1_READONLY_\1_END\n",
        "",
        source,
        flags=re.S,
    )


OPTIONAL = {
    "native_block": (
        "plan_block_timing_",
        '(plan_block_timing_.current().reason.empty() ? "none" : plan_block_timing_.current().reason)',
    ),
    "monitor_paused": ("monitor_start_refusal_", "monitor_start_refusal_.paused"),
    "monitor_reason": (
        "monitor_start_refusal_",
        '(monitor_start_refusal_.pending_reason.empty() ? "none" : monitor_start_refusal_.pending_reason)',
    ),
    "fixed_state_hold": (
        "fixed_start_clearance_hold_",
        "fixed_start_clearance_hold_.armed",
    ),
    "ground_wait": ("known_ground_hold_", "known_ground_hold_.blocked()"),
    "ground_resource": ("ground_resource_blocked_", "ground_resource_blocked_"),
    "terminal": (
        "liveness_",
        '(liveness_.terminal_reason.empty() ? "none" : liveness_.terminal_reason)',
    ),
    "vbc_no_progress": (
        "final_vbc_no_progress_",
        "final_vbc_no_progress_.progress.blocked()",
    ),
    "repair_no_progress": ("repair_no_progress_", "repair_no_progress_.blocked()"),
    "frontier": ("safe_frontier_recovery_", "safe_frontier_recovery_.blocked()"),
    "execution_block": (
        "execution_response_monitor_",
        "execution_response_monitor_.blocked",
    ),
    "state_retry": (
        "state_evidence_retry_pending_",
        "!state_evidence_retry_pending_.empty()",
    ),
    "replace": ("candidate_replacement_pending_", "candidate_replacement_pending_"),
    "replace_trigger": (
        "candidate_replacement_trigger_pending_",
        "candidate_replacement_trigger_pending_",
    ),
    "request_reason": (
        "plan_request_reason_",
        '(plan_request_reason_.empty() ? "none" : plan_request_reason_)',
    ),
    "goal": ("terminal_goal_revision_", "terminal_goal_revision_"),
    "epoch": ("mode_epoch_", "mode_epoch_"),
    "repair": ("repair_mode_", "repair_mode_"),
    "probe": ("probe_mode_", "probe_mode_"),
    "vbc_hold": ("vbc_execution_hold_", "vbc_execution_hold_"),
    "gcdf_hold": ("gcdf_execution_hold_", "gcdf_execution_hold_"),
}


def instrument(source, header):
    if LABEL in source:
        raise ValueError("Already instrumented")
    marker = "void LocalSparseSCPPlanner::executionSummaryCallback("
    if source.count(marker) != 1:
        raise ValueError("Cannot resolve the native tracker callback")
    start = source.index(marker)
    end = source.index("\nvoid LocalSparseSCPPlanner::", start + len(marker))
    callback = source[start:end]
    entry = "  if (!msg) return;\n"
    lock = "    std::lock_guard<std::mutex> lock(mutex_);\n"
    if callback.count(entry) != 1 or callback.count(lock) < 1:
        raise ValueError("Missing original protected read point")
    required = {
        "running": "plan_running_",
        "requested": "plan_requested_",
        "await_local_cdf": "waiting_for_cdf_",
        "plan": "plan_sequence_",
        "joint_ready": "has_joint_state_",
        "reference_ready": "has_reference_",
    }
    for expression in required.values():
        if not re.search(r"\b" + expression + r"\b", header):
            raise ValueError("Missing core native state " + expression)
    fields = dict(required)
    for key, (name, expr) in OPTIONAL.items():
        if re.search(r"\b" + re.escape(name) + r"\b", header):
            fields[key] = expr
    code = (
        '    if (c1_snapshot.enabled()) {\n      c1_snapshot.stream() << "v=1 ros_ns=" << ros::Time::now().toNSec()'
        '\n          << " mono_ns=" << ros::SteadyTime::now().toNSec()'
    )
    for k, expr in fields.items():
        code += '\n          << " ' + k + '=" << (' + expr + ")"
    code += ";\n    }"
    callback = callback.replace(
        entry,
        entry + section("ENTRY", "  care_hold_accounting::Snapshot c1_snapshot(nh_);"),
        1,
    )
    callback = callback.replace(lock, lock + section("SAMPLE", code), 1)
    out = (
        section("HEADER", '#include "c1_hold_probe.hpp"')
        + source[:start]
        + callback
        + source[end:]
    )
    if original(out) != source:
        raise ValueError(
            "Removing the probe did not reproduce the original source exactly"
        )
    return out, sorted(fields)


def install(tree):
    path = tree / CPP
    source = path.read_bytes()
    hdr = (tree / HDR).read_bytes()
    clean = original(source.decode())
    result, fields = instrument(clean, hdr.decode())
    if LABEL.encode() in source and result.encode() != source:
        raise ValueError("Existing C1 instrumentation differs")
    header = Path(__file__).with_name("c1_hold_probe.hpp").read_bytes()
    dest = tree / LOCAL_HDR
    if dest.exists() and dest.read_bytes() != header:
        raise ValueError("Existing C1 header differs")
    dest.write_bytes(header)
    if result.encode() != source:
        path.write_bytes(result.encode())
    return dict(
        topic=TOPIC,
        switch="CARE_HOLD_TIMELINE",
        original_sha256=digest(clean.encode()),
        instrumented_sha256=digest(path.read_bytes()),
        prior_header_sha256=digest(hdr),
        probe_header_sha256=digest(header),
        stripped_matches_original=original(path.read_text()).encode() == clean.encode(),
        fields=fields,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-tree", required=True, type=Path)
    p.add_argument("--receipt", type=Path)
    a = p.parse_args()
    v = json.dumps(install(a.source_tree), indent=2, sort_keys=True)
    if a.receipt:
        a.receipt.parent.mkdir(exist_ok=True, parents=True)
        a.receipt.write_text(v + "\n")
    print(v)
