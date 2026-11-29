"""Rebuild the c617g2clutter1 #91 veto and bounded retry on an isolated native planner."""
import argparse
import json
import os
import re
from pathlib import Path
from zipfile import ZipFile

from replay_observation_wait import flatten, latest, original_state, rows
from run_disposition_component import build, digest, exercise
from slow_motion_attribution import messages
from slow_motion_solves import trajectories


def extract(case, out):
    rt = case / "baseline/fixed/runtime"
    archive, = rt.glob("*RESULT*.zip")
    obs = rt / "outputs/cdf_model_ab" / (case.name + "_observation.jsonl")
    with ZipFile(archive) as z:
        _, wire = next((t, f) for t, f in messages(z, "verification_outcome") if f.get("seq") == "91")
        if (wire["safety_gate"], wire["result"], wire["blocker_cell"]) != ("monitor_infeasible", "unsafe", "21,20,11"):
            raise ValueError("different incident")
        logs = z.read("logs/controlled.log").decode(errors="replace").splitlines()
        failure, = [line for line in logs if "[F1_FINAL_FAILURE]" in line and " seq=91 " in line]
        native = dict(re.findall(r'(\w+)=([^\s\x1b]+)', failure.split("[F1_FINAL_FAILURE]", 1)[1]))
        stamp = int(native["ros_ns"])
        owner = int(native["owner_plan"])
        duplicate, = [line for line in logs if "[MONITOR_REFUSAL] action=raw_not_resubmitted" in line and
                      f"plan={owner+1} " in line and "reason=rejected_candidate_duplicate" in line]
        attempt = int(re.search(r'raw_candidate_stamp_ns=(\d+)', duplicate)[1])
        raw, audit = int(wire["raw_candidate_stamp_ns"]), int(wire["audited_trajectory_stamp_ns"])
        paths = trajectories(z, "raw_candidate_trajectory")
        if attempt in paths or str(raw) != native["raw"] or str(audit) != native["audit"]:
            raise ValueError("inconsistent veto identity or duplicate was actually sent")
        measured = original_state(z, stamp)
        bound = latest(rows(z, "repair_prefix_selection"), stamp)
        if bound["field.session"] != wire["planned_prefix_session"] or bound["field.revision"] != wire["planned_prefix_revision"]:
            raise ValueError("missing original executable prefix")
        actions = [e["fields"] for line in obs.read_text().splitlines() if
                   (e := json.loads(line))["stage"] == "scheduled" and e["ros_s"] <= stamp / 1.e9]
        action = actions[-1]
        original, = [s for _, s in messages(z, "local_planner_summary") if
                     s["event"] == "plan_started" and s.get("plan_seq") == str(owner + 1)]
        observed = original["observation_token"]
        if original["init"] != "repair_viscdf_aligned_prefix":
            raise ValueError("different historical initialization")
        if action["observation_token"] != observed:
            raise ValueError("alternate R1 identity")
        cell, = action["points"]
        text = ["CONTEXT " + flatten((stamp, attempt, measured["measured_stamp_ns"], measured["reference_stamp_ns"],
                                      raw, audit, owner, native["owner_epoch"], observed, original["frontier_active"],
                                      original["frontier_horizon_step"], original["frontier_weight_scale"],
                                      original["frontier_qvis_weight_scale"])),
                flatten(measured["q"] + measured["dq"] + measured["goal_q"] + measured["goal_xyz"] + measured["goal_quat"]),
                flatten([action["obligation_id"], *cell, *action["q_vis"], *action["q_vis_joint_mask"]]),
                flatten([bound["field." + key] for key in ("session", "revision", "prefix_s", "brake_dt_s", "brake_steps")]
                        + [bound["field.acceleration" + str(j)] for j in range(7)])]
        text.extend(flatten(row) for row in paths[raw])
        text.append(" ".join(k + "=" + v for k, v in wire.items()))
        _, clearance = next((t, f) for t, f in messages(z, "verification_outcome") if f.get("seq") == "34")
        if (clearance["safety_gate"], clearance["unified_check"], clearance["failure_kind"]) != (
                "vbc", "tracking_clearance", "unified_tracking_clearance"):
            raise ValueError("missing independent original clearance-only failure")
        text.append(" ".join(k + "=" + v for k, v in clearance.items()))
    out.write_text("\n".join(text) + "\n")
    return dict(archive_sha256=digest(archive), event_file_sha256=digest(out), observation_sha256=digest(obs),
                rejected_raw=raw, audited_stamp=audit, suppressed_stamp=attempt, veto_log=failure,
                suppression_log=duplicate, original_signature=wire["path_signature"], original_target_token=observed,
                second_receipt=dict(real_seq=34, raw=int(clearance["raw_candidate_stamp_ns"]),
                                    audit=int(clearance["audited_trajectory_stamp_ns"]),
                                    cell=clearance["blocker_cell"], kind=clearance["failure_kind"],
                                    scope="Original unmodified final wire, with an isolated alternate-owner fixture for routing only"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "work", "native", "runtime", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--run-only", action="store_true")
    a = p.parse_args()
    case, scratch, native, runtime, output = (getattr(a, k).resolve() for k in ("case", "work", "native", "runtime", "output"))
    scratch.mkdir(parents=True, exist_ok=True)
    out = scratch / "incident_91.txt"
    receipt = extract(case, out)
    src = Path(__file__).resolve().parents[2]
    fixture = src / "scripts/test_phase_e_monitor_duplicate_component.cpp"
    exe = scratch / "disposition_fixture"
    if not a.run_only:
        build(src, native, runtime, scratch, fixture)
    if a.build_only:
        return
    geometry = case / "baseline/fixed/runtime/src/arm_description/urdf"
    query_file = scratch / "alternate_query.txt"
    os.environ.update(CARE_G2_SOURCE=str(out), CARE_G2_GEOMETRY=str(geometry), CARE_G2_QUERY_WIRE=str(query_file))
    exercise(exe, native, fixture, output, [
        "Recorded pre-sign veto, published raw, original prefix, measured q/dq, target and genuine R1 direction",
        "Historical suppressed shape is replayed using its last identical published raw; the suppressed bytes were never sent",
        "Switch off retains the duplicate hold; switch on withholds duplicate and publishes a new slower CDF query",
        "Original token, goal, epoch, cell and audit are preserved; unsuccessful bounded solve waits for fresh evidence",
        "Original #34 pure tracking-clearance VBC receipt never consumes an unrelated trial; under a constructed matching alternate ownership, the same wire consumes exactly one level"])
    result = json.loads(output.read_text())
    result.update(receipt, actual_query_sha256=digest(query_file), actual_query_scope="Delivered native CDF seed before solver, signer and actuator", scope="Historical-input native component on an independent loopback master. The native CDF query is observed by a real subscriber. The final failure of the alternate is injected to exercise its bounded fallback. No signing, motion, or field release is claimed.")
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
