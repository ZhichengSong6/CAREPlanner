"""Bind the C5 intervention to its three running processes and native solver events."""

from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re


FLAGS = {
    "request": "CARE_REQUEST_INVARIANT",
    "priority": "CARE_GCDF_REVIEW_PRIORITY",
    "solver": "CARE_SOLVER_MARGIN_CONSISTENT",
}


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def owner(role, name, record):
    binary = Path(record.get("executable", "")).name
    if role == "solver":
        return name == "/local_sparse_scp_planner_node"
    if role == "priority":
        return binary == "cpp_forbidden_voxel_gpu_shadow_node"
    return name == "/care_request_invariant" or any(
        Path(path).name == "request_invariant_node.py"
        for path in record.get("scripts", {})
    )


def bindings(identity, margin):
    expected = {"request": True, "priority": True, "solver": margin}
    by_role = {}
    for role, flag in FLAGS.items():
        matches = {
            name: {
                "value": record.get("environment", {}).get(flag),
                "pid": record.get("pid"),
                "executable_sha256": record.get("executable_sha256"),
                "scripts": record.get("scripts", {}),
            }
            for name, record in identity.get("nodes", {}).items()
            if owner(role, name, record)
        }
        want = expected[role]
        values = [v["value"] for v in matches.values()]
        verdict = None
        if want is not None and values:
            if any(v is not None and v != str(want).lower() for v in values):
                verdict = False
            elif all(v == str(want).lower() for v in values):
                verdict = True
        by_role[role] = {
            "flag": flag,
            "expected": want,
            "owners": matches,
            "matches_expected": verdict,
        }
    return by_role


def margin_rows(lines, begin, end):
    from c1_hold_timeline import fields

    rows = {}
    conflict = set()
    for line in lines:
        if "[SOLVER_MARGIN] " not in line:
            continue
        stamp = re.match(r"(\d+\.\d+) \w+ /local_sparse_scp_planner_node ", line)
        if not stamp:
            continue
        t = int(Decimal(stamp[1]) * 10**9)
        if not begin <= t < end:
            continue
        data = fields(line.partition("[SOLVER_MARGIN] ")[2])
        key = (t, tuple(sorted(data.items())))
        rows[key] = dict(data, ros_ns=t)
        if data.get("mode") not in ("NORMAL", "REPAIR") and "error" not in data:
            conflict.add(key)
    ordered = [rows[key] for key in sorted(rows)]
    return dict(
        events=ordered,
        by_mode=dict(Counter(row["mode"] for row in ordered if row.get("mode"))),
        physical_constraint_events=sum(
            "cap_mps" in row and "rows" in row for row in ordered
        ),
        modes_outside_registered_contract=len(conflict),
        explicit_geometry_errors=sum("error" in row for row in ordered),
    )


def record(root, stage, tag, arm, expected_margin, registered_identity_sha):
    path = stage / "timing" / tag / "active_nodes.json"
    identity = json.loads(path.read_bytes()) if path.is_file() else {}
    observed_sha = file_hash(path) if path.is_file() else None
    if (
        observed_sha
        and registered_identity_sha
        and observed_sha != registered_identity_sha
    ):
        raise ValueError("Live-process evidence changed for " + tag)
    case = stage / "window_inputs" / tag
    if not case.is_dir():
        case = root / ".runtime_tmp" / tag
    logs = case / "baseline/fixed/runtime/outputs/cdf_model_ab" / (tag + "_ros_logs")
    sources = sorted(p for p in logs.rglob("rosout.log*") if p.is_file())

    def lines():
        for source in sources:
            with source.open(errors="replace") as f:
                yield from f

    return dict(
        tag=tag,
        active_node_sha256=observed_sha,
        registered_identity_sha256=registered_identity_sha,
        processes=bindings(identity, expected_margin),
        margin_events=margin_rows(lines(), *arm),
        native_solver_log_sha256={
            str(p.relative_to(case)): file_hash(p) for p in sources
        },
        armed_bounds_ros_ns=list(arm),
        interpretation="Environment is read from the owning live PID. The native solver rows show SCP iterations that exercised the margin constraint; one solve can emit multiple iterations. An empty log or zero opportunities cannot establish invocation.",
    )
