"""Run or score only the registered 16937 windows with the nine audited motion segments."""

import argparse
import fcntl
import json
import os
from pathlib import Path

from round11_directed_build import HANDOFF, freeze
from run_round11_b import gates, trial_score
from run_round8_regression import STUDY, digest, immutable, load, save
from run_round9_directed import run_one


def checked_scope(out):
    decision = out / "scope_decision.json"
    if not decision.is_file() or load(decision).get("approved_mode") not in (
        "handoff_diagnostic_only", "allow_registered_path",
    ):
        raise ValueError("The programmed 16937 ray qualifies only for the original optical contract; directed scope is pending")
    return digest(decision)


def run(workspace, repeat):
    stage = workspace / STUDY / "612_round11"
    out = stage / "d"
    scope = checked_scope(out)
    release = freeze(workspace, Path(__file__).resolve().parents[2])
    original = out / "preregistration.json"
    row = load(original)["rows"][repeat - 1]
    attempts = out / "attempts" / (str(repeat) + ".json")
    prior = load(attempts) if attempts.is_file() else []
    if prior and prior[-1]["valid"]:
        return prior[-1]
    tag = "c621dcclutter" + str(repeat) + ("retry" + str(len(prior)) if prior else "")
    registered = out / "inputs" / (tag + ".json")
    immutable(registered, dict(tag=tag, row=row, registration_sha256=digest(original)))
    for key, value in gates(workspace, row)["launch_env"].items():
        os.environ[key] = str(value)
    os.environ.update(HANDOFF, CARE_ROUND11_DIRECTED_RESULTS="true", CARE_WINDOW_CLOCK="sim",
                      CARE_WINDOW_CLOCK_DIRECTORY=str(out / "timing" / tag),
                      CARE_SIM_CLOCK_DEADLINES="true", CARE_HOLD_TIMELINE="true",
                      CARE_ROUND11_NATIVE_BUILD=str(out / "native.json"),
                      CARE_ROUND11_TRIAL_FILE=str(registered))
    result = run_one(workspace, "c", repeat, release=release, full_path=True,
                     tag_prefix="c621d", contact_stage=stage)
    if result["valid"]:
        scientific = trial_score(workspace, out, row, tag)
        actual = load(out / "timing" / tag / "active_nodes.json")["nodes"]
        tracker = actual.get("/trajectory_execution_manager_node", {})
        if tracker.get("executable_sha256") != release["binaries"]["trajectory_execution_manager_node"]:
            scientific.update(valid=False, reason="different_registered_tracker")
        for key in ("/optimized_trajectory_continuity", "/vbc_deadline_waypoint_rolling"):
            observed = actual.get(key, {})
            if (any(observed.get("environment", {}).get(k) != v for k,v in HANDOFF.items()) or
                    observed.get("file_sha256", {}).get("CARE_J1_REGISTERED_PROFILE_FILE") !=
                    load(original)["forecasts"][repeat-1]["profile_sha256"]):
                scientific.update(valid=False, reason="different_registered_handoff_controls_" + key.lstrip("/"))
        if not scientific["valid"] or scientific["archive_sha256"] != result["archive_sha256"]:
            result.update(valid=False, reason=scientific["reason"])
        result["registered_runtime"] = scientific
    result.update(registered=row, scope_decision_sha256=scope)
    latest = load(attempts)
    if latest[-1]["tag"] != tag:
        raise ValueError("The current attempt is not the registered 16937 source")
    latest[-1] = result
    save(attempts, latest)
    return result


def score(workspace, repeat):
    from j1_handoff_score import assess
    from round11_segment_delays import write
    from score_round9_directed import score as optical_score
    from score_round11_b import score as window_metrics
    from slow_motion_attribution import archive_case

    out = workspace / STUDY / "612_round11/d"
    original = load(out / "preregistration.json")
    expected = original["forecasts"][repeat - 1]
    os.environ["CARE_ROUND11_DIRECTED_RESULTS"] = "true"
    optical_score(workspace, "c", repeat)
    result = assess(workspace, "c", repeat, out, execution_profile=Path(expected["execution_profile"]))
    if result["required_handoffs"] != 8:
        raise ValueError("Incomplete registered denominator")
    tag = result["tag"]
    attempts = load(out / "attempts" / (str(repeat) + ".json"))
    selected, = [a for a in attempts if a["valid"]]
    physical = dict(selected["registered_runtime"], registered=selected["registered"])
    window_metrics(workspace, out, physical)
    _, archive, _ = archive_case(workspace, tag)
    delays = out / (tag + "_double_clock.json")
    write(archive, out / "timing" / tag / "clock_pairs.csv", out / (tag + "_start_motion.json"), delays)
    details = load(out / (tag + "_result.json"))
    summaries = []
    for s in result["sessions"]:
        p1 = s["max_P1_rad"]
        qualified = s["registered_curve_and_knots_match"] and s["native_completed"] and s["physical_owners"] == 9
        observed = s["actual_writer_fused_s"]
        summaries.append(dict(token=s["token"], path_id=s["path_id"], measured_first_write_s=observed,
            historical_prediction_s=expected["first_predicted_fused_s"], confirmed_handoffs=s["tracker_strict_prebrake"],
            P4=bool(qualified and s["signed_and_audited"]==9 and details["safety_pass"]),
            P3=bool(qualified and s["tracker_strict_prebrake"]==8),
            P1_max_rad=p1, P1_pass=bool(qualified and p1 is not None and p1<=1.e-6),
            O4_original_prediction=observed is not None and abs(observed-expected["first_predicted_fused_s"])<=.5,
            raw_ray_ledger=tag+"_target_rays.json"))
    output = dict(tag=tag, archive_sha256=result["archive_sha256"], registered_complete_segments=9,
                  required_handoffs=8, dual_clock_sha256=digest(delays), sessions=summaries,
                  confirmed_handoffs=max((s["confirmed_handoffs"] for s in summaries), default=0),
                  P4=any(s["P4"] for s in summaries), P3=any(s["P3"] for s in summaries),
                  P1=any(s["P1_pass"] for s in summaries), O4=any(s["O4_original_prediction"] for s in summaries),
                  actual_input_blind_evaluation=details.get("mission_success"),
                  eligible_25mm_rays_from_registration=0, did_qualify_as_new_observation_target=False)
    save(out / (tag + "_round11.json"), output)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, required=True)
    cli.add_argument("action", choices=("freeze", "run", "score"))
    cli.add_argument("--repeat", type=int, choices=(1,2,3))
    args = cli.parse_args()
    workspace = args.workspace.resolve()
    if args.action == "freeze":
        print(freeze(workspace, Path(__file__).resolve().parents[2])["source_manifest_sha256"])
    elif args.action == "score":
        for i in ([args.repeat] if args.repeat else [1,2,3]):
            print(json.dumps(score(workspace, i)), flush=True)
    else:
        with (workspace / STUDY / "612_round11/gazebo_series.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            for i in ([args.repeat] if args.repeat else [1,2,3]):
                row = run(workspace, i)
                print(json.dumps({k:row.get(k) for k in ("tag","valid","reason")}), flush=True)
                if not row["valid"]:
                    raise SystemExit(2)
