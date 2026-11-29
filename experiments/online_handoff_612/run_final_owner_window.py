"""Freeze and run the single additional F1 owner-return window on the original F2 empty seed."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from zipfile import ZipFile

from audit_final_failure_recovery import STUDY, score as audit, save, sha
from run_baseline import checked_snapshot, round3_switches, run


TAG = "c616ownerempty2"
PREARM_RETRY = "c616ownerrempty2"
CONTROL = "c616f2rempty2"
PRODUCTION = "3ffb518"
PLANNER = "local_sparse_scp_planner_node"
PLANNER_SHA = "e1d5632b6590228ba445bdbd0e5a9205036db66dba1a5cfdc5b27b70946a68dc"
CHANGES = (
    "src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp",
    "src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp",
)
SAFETY = (
    "trajectory_execution_manager_node",
    "trajectory_vbc_selector_temporal_cluster_node",
    "confidence_map_node",
)


def read(path):
    return json.loads(path.read_bytes())


def failed_before_arm(case):
    tag = case.name
    if not (case / "supervisor.cleanup.json").is_file():
        return False
    record = read(case / "baseline/runs" / (tag + ".json"))
    if record["status"] != "ERROR_OR_CONTACT_ABORT" or record.get("result", {}).get(
        "benchmark_window"
    ):
        return False
    error = re.fullmatch(r"AssertionError\((.*)\)", record.get("error", ""))
    if not error:
        return False
    guard = ast.literal_eval(error[1]).get("contact_guard", {})
    return (
        guard.get("finished") is True
        and guard.get("armed") is False
        and guard.get("tripped") is False
    )


def completed_f3_windows(root):
    completed = set()
    for scratch in (root / ".runtime_tmp").glob("c616f3*"):
        match = re.fullmatch(r"c616f3r?(clutter|empty)([1-3])", scratch.name)
        if not match or not (scratch / "supervisor.cleanup.json").is_file():
            continue
        result = scratch / "baseline" / "runs" / (scratch.name + ".json")
        if not result.is_file():
            continue
        trial = read(result)
        if trial.get("status") == "COMPLETE" and trial.get("result", {}).get(
            "benchmark_window", {}
        ).get("valid"):
            completed.add(match.groups())
    return completed


def freeze(root, tag=TAG):
    work = Path(__file__).resolve().parents[2]
    tmp = root / ".runtime_tmp"
    study = root / STUDY
    phase = study / "612_round6"
    dest = tmp / "c616_owner_f2_snapshot"
    base = tmp / "c616_f2_snapshot"
    native = tmp / "c616_f1r_native" / PLANNER
    original = tmp / "c616_f1_native" / PLANNER
    if sha(native) != PLANNER_SHA:
        raise ValueError("F1r native differs from component-tested binary")
    source = checked_snapshot(base, original, sha)
    rev = subprocess.check_output(
        ["git", "rev-parse", PRODUCTION], cwd=work, text=True
    ).strip()
    m = dict(
        source, revision=rev, native_sha256=sha(native), files=dict(source["files"])
    )
    for rel, old in source["files"].items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel in CHANGES:
            target.write_bytes(
                subprocess.check_output(["git", "show", rev + ":" + rel], cwd=work)
            )
        else:
            shutil.copy2(base / rel, target)
        m["files"][rel] = sha(target)
    delta = {k for k in m["files"] if m["files"][k] != source["files"][k]}
    if delta != set(CHANGES):
        raise ValueError("Unexpected change to frozen F2 online sources")
    save(dest / "round3_sources.json", m)
    checked_snapshot(dest, native, sha)
    baseline = phase / "f2/window_inputs" / CONTROL
    comparison = read(baseline / "comparison.json")
    speed = phase / "f2/tracking_speed_envelope.json"
    tracking = study / "612_round5/e1/tracking_envelope.json"
    ref = tmp / "c616_f2_native"
    before = round3_switches("speed_margin")
    after = round3_switches("final_owner_return")
    if after != dict(before, CARE_FINAL_FAILURE_OWNER_RETURN="true"):
        raise ValueError("More than one switch changed")
    out = phase / "f1r"
    save(
        out / ("frozen_inputs.json" if tag == TAG else tag + "_frozen_inputs.json"),
        dict(
            tag=tag,
            control=CONTROL,
            case=comparison["case"],
            scene=comparison["scene"],
            seed=comparison["seed"],
            world_sha256=comparison["world_sha256"],
            revision=rev,
            planned_single_switch={"CARE_FINAL_FAILURE_OWNER_RETURN": "true"},
            planner_sha256=sha(native),
            reference_planner_sha256=sha(original),
            source_delta={k: [source["files"][k], m["files"][k]] for k in CHANGES},
            frozen_source_sha256=sha(dest / "round3_sources.json"),
            f2_source_sha256=sha(base / "round3_sources.json"),
            safety_native_sha256={k: sha(ref / k) for k in SAFETY},
            speed_envelope_sha256=sha(speed),
            tracking_envelope_sha256=sha(tracking),
            separate_from_formal_24=True,
        ),
    )
    return tmp, out, dest, native, ref, tracking, speed


def score(root, out, tag):
    case = out / "window_inputs" / tag
    reference = root / STUDY / "612_round6/f2/window_inputs" / CONTROL
    p = read(case / "comparison.json")
    old = read(reference / "comparison.json")
    if any(p[k] != old[k] for k in ("world_sha256", "seed", "case", "scene")):
        raise ValueError("Different F2 seed, scene or goal")
    cfg = {}
    trial = read(case / "baseline/runs" / (tag + ".json"))["result"]
    bounds = trial["benchmark_window"]
    for folder, t in [(reference, CONTROL), (case, tag)]:
        actual = read(folder / "baseline/runs" / (t + ".json"))["actual_environment"]
        cfg[t] = {k: str(v).replace(t, "{tag}") for k, v in actual.items()}
    delta = {
        k: [cfg[CONTROL].get(k), cfg[tag].get(k)]
        for k in cfg[CONTROL].keys() | cfg[tag].keys()
        if cfg[CONTROL].get(k) != cfg[tag].get(k)
    }
    if delta != {"CARE_FINAL_FAILURE_OWNER_RETURN": [None, "true"]}:
        raise ValueError(f"Unexpected measured environment differences: {delta}")
    frozen = read(
        out / ("frozen_inputs.json" if tag == TAG else tag + "_frozen_inputs.json")
    )
    expected = {
        **frozen["safety_native_sha256"],
        PLANNER: frozen["planner_sha256"],
        "tracking_envelope.json": frozen["tracking_envelope_sha256"],
        "tracking_speed_envelope.json": frozen["speed_envelope_sha256"],
    }
    installed = read(case / "deployment.json")["handoff_612_changes"]
    verified = {}
    for name, digest in expected.items():
        matches = {
            path: value for path, value in installed.items() if Path(path).name == name
        }
        if not matches or any(value != digest for value in matches.values()):
            raise ValueError(f"Installed {name} does not match the frozen input")
        verified.update(matches)
    recovery = audit(root, out, tag, out)
    normal = read(out / "window_scores" / (tag + ".json"))
    c0 = read(out / "c0" / (tag + ".json"))
    bundle = next((case / "baseline/fixed/runtime").glob("*live_" + tag + ".zip"))
    with ZipFile(bundle) as z:
        log = z.read("logs/controlled.log").decode(errors="replace").splitlines()
        replacement = [
            r
            for r in map(
                json.loads,
                z.read("run/projector_traces/candidate_replacement.jsonl").splitlines(),
            )
            if bounds["start_ros_s"] <= r["ros_s"] <= bounds["end_ros_s"]
        ]
        owner_events = {
            "owner_promotion_applied_requires_existing_gates",
            "ancestor_owner_restored_requires_existing_gates",
        }
        owners = [r for r in replacement if r.get("event") in owner_events]
    raw = case / "native_tracker_events.log"
    if raw.is_file():
        log += raw.read_text(errors="replace").splitlines()
    scratch_ros = (
        root
        / ".runtime_tmp"
        / tag
        / "baseline/fixed/runtime/outputs/cdf_model_ab"
        / (tag + "_ros_logs")
    )
    pattern = re.compile(
        r"\[(?:F1_RETURNED_VBC_OWNER|TASK_DISPOSITION|F1_FINAL_RESOLVED)\]"
    )
    for path in sorted(scratch_ros.glob("*/rosout.log*")):
        with path.open(errors="replace") as lines:
            log.extend(line.strip() for line in lines if pattern.search(line))
    selected = []
    for text in log:
        m = re.search(
            r"\[(F1_RETURNED_VBC_OWNER|TASK_DISPOSITION|F1_FINAL_RESOLVED)\] (.*)", text
        )
        if not m or (
            m[1] == "F1_FINAL_RESOLVED" and "outcome=named_terminal" not in m[2]
        ):
            continue
        f = dict(re.findall(r"(\w+)=([^\s]+)", m[2]))
        if not f:
            continue
        if "wall_ns" in f:
            if (
                not bounds["start_wall_unix_s"]
                <= int(f["wall_ns"]) * 1e-9
                <= bounds["end_wall_unix_s"]
            ):
                continue
        elif m[1] == "F1_RETURNED_VBC_OWNER":
            t = float(f["feedback_query_ros_s"])
            if not bounds["start_ros_s"] <= t <= bounds["end_ros_s"]:
                continue
        else:
            continue
        selected.append(dict(event=m[1], fields=f))
    identity = (
        "request_id",
        "lineage",
        "proof_raw_candidate_stamp_ns",
        "stage",
        "raw",
        "audit",
        "seq",
        "wall_ns",
        "trigger_raw",
    )
    events = {
        (row["event"], tuple(row["fields"].get(key) for key in identity)): row
        for row in selected
    }
    matches = []
    for r in events.values():
        if r["event"] != "F1_RETURNED_VBC_OWNER":
            continue
        f = r["fields"]
        same = [
            q["fields"]
            for q in events.values()
            if q["event"] == "TASK_DISPOSITION"
            and q["fields"].get("lineage") == f["lineage"]
            and q["fields"].get("proof_raw_candidate_stamp_ns") == f["owner_raw"]
            and q["fields"].get("proof_audited_trajectory_stamp_ns") == f["owner_audit"]
            and q["fields"].get("reason") == "restored_owner_final_vbc_exhausted"
        ]
        lease = next(
            (
                o
                for o in owners
                if str(o["request_id"]) == f["request_id"]
                and o.get("new_token") == f["restored_token"]
            ),
            None,
        )
        matches.append(
            dict(
                request_id=f["request_id"],
                authenticated_owner_action=lease,
                trigger_raw=f["trigger_raw"],
                restored_proof_raw=f["owner_raw"],
                proof_point_1e5m=f["matched_point_1e5m"],
                named_intent=any(s["stage"] == "intent" for s in same),
                tracker_hold_acknowledged=any(
                    s["stage"] == "tracker_hold_observed" for s in same
                ),
            )
        )
    save(
        out / "outcome.json",
        dict(
            tag=tag,
            control=CONTROL,
            archive_sha256=sha(bundle),
            seed=p["seed"],
            world_sha256=p["world_sha256"],
            actual_switch_delta=delta,
            verified_deployed_hashes=verified,
            separate_from_formal_24=True,
            L1_s=recovery["L1_confirmed_s"],
            L1_possible_s=recovery["L1_possible_s"],
            L2=recovery["L2_within_2s"],
            final_failures=recovery["L2_total"],
            right_censored_before_two_seconds=sum(
                1
                for failure in recovery["final_failures"]
                if failure["wait_wall_s"] is None and failure["censor_lower_wall_s"] < 2
            ),
            M0=normal["metrics"]["M0_60s_qualified"],
            valid_benchmark_window=bounds["valid"],
            elapsed_window_wall_s=bounds["end_monotonic_s"]
            - bounds["start_monotonic_s"],
            signed_execution_segments=trial["commits"],
            position_error_m=trial["final_position_error_m"],
            orientation_error_rad=trial["final_orientation_error_rad"],
            physical_goal=c0["goal"],
            guardrail_basis="C0 fixed-mount and executed-trajectory audit",
            guardrails=c0["absolute"],
            relative_guardrails=c0["relative"],
            guardrails_passed=c0["guardrails_passed"],
            replacement_event_counts=Counter(r["event"] for r in replacement),
            authenticated_owner_actions=len(owners),
            owner_action_receipts=owners,
            returned_owner_evidence_chains=matches,
            terminal_evidence=list(events.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--tag", choices=(TAG, PREARM_RETRY), default=TAG)
    p.add_argument(
        "--action", choices=("freeze", "wait", "run", "score"), required=True
    )
    a = p.parse_args()
    root = a.workspace.resolve()
    if a.action == "wait":
        while len(completed_f3_windows(root)) < 6:
            time.sleep(4)
        raise SystemExit(0)
    tmp, out, snap, native, safety, tracking, speed = freeze(root, a.tag)
    if a.action == "run":
        if len(completed_f3_windows(root)) != 6:
            raise SystemExit(
                "The six valid F3 simulators have not all completed cleanup"
            )
        if a.tag == PREARM_RETRY and not failed_before_arm(tmp / TAG):
            raise ValueError(
                "A separately named retry requires a completed pre-arm failure"
            )
        run(
            root,
            a.tag,
            "empty",
            "final_owner_return",
            native,
            snap,
            safety,
            tracking,
            speed,
        )
    elif a.action == "score":
        score(root, out, a.tag)
