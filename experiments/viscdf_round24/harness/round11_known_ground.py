"""Attribute the optional, source-bound ground model at the cold-start ToF gate."""

import hashlib
import os
from pathlib import Path


def ground_mode(env):
    enabled = env.get("CARE_KNOWN_GROUND_ENABLED")
    applied = env.get("CARE_ANALYTIC_GROUND_APPLY")
    if enabled != applied or enabled not in ("true", "false"):
        raise ValueError("Ground consumers must agree before real ToF forwarding")
    files = [
        env.get(k) for k in ("CARE_KNOWN_GROUND_FILE", "CARE_ANALYTIC_GROUND_FILE")
    ]
    if enabled == "false":
        if any(files):
            raise ValueError(
                "Inactive ground mode still supplies an association surface"
            )
        return dict(enabled=False, source_sha256=None)
    if env.get("CARE_ROUND11_GROUND_COMPARISON") != "true":
        raise ValueError("Unregistered ground comparison at the measurement gate")
    expected = env["CARE_ROUND11_GROUND_SHA256"]
    if len(expected) != 64 or not all(files):
        raise ValueError("Missing geometry identity")
    paths = [Path(p).resolve(strict=True) for p in files]
    if (
        paths[0] != paths[1]
        or hashlib.sha256(paths[0].read_bytes()).hexdigest() != expected
    ):
        raise ValueError(
            "Ground projection and source evidence refer to different surfaces"
        )
    return dict(enabled=True, source_sha256=expected, source_path=str(paths[0]))


def run_ground_mode():
    return ground_mode(os.environ)


def patch_gate(original):
    checks = (
        "    assert os.environ['CARE_KNOWN_GROUND_ENABLED'] == 'false'\n"
        "    assert os.environ['CARE_ANALYTIC_GROUND_APPLY'] == 'false'\n"
    )
    trace = "known_ground=False, environment_source='unchanged_link_ToF_rays'"
    if original.count(checks) != 1 or original.count(trace) != 1:
        raise ValueError("Cannot locate the actual acquisition source gate")
    return original.replace(
        checks,
        "    from round11_known_ground import run_ground_mode\n"
        "    ground_provenance = run_ground_mode()\n",
    ).replace(
        trace,
        "known_ground=ground_provenance['enabled'], ground_source_sha256=ground_provenance['source_sha256'], "
        "environment_source='unchanged_link_ToF_rays'",
    )
