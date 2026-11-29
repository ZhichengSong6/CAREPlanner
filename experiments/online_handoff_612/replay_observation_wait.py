"""Reconstruct the two delayed final receipts and run the G3 component against their task and robot state."""
import argparse
import csv
import json
import os
import re
from pathlib import Path
from zipfile import ZipFile

from run_disposition_component import build, digest, exercise
from slow_motion_attribution import messages


def rows(z, name):
    content = z.read("run/" + name + ".csv").decode().splitlines()
    return list(csv.DictReader(line for line in content if line.startswith("%") or line[:1].isdigit()))


def latest(rows, stamp):
    return next(row for row in reversed(rows) if int(row["%time"]) <= stamp)


def values(row, prefix):
    return [float(row[prefix + str(i)]) for i in range(7)]


def original_state(z, stamp):
    m = latest(rows(z, "joint_states"), stamp)
    n = latest(rows(z, "task_trajectory"), stamp)
    pose = latest(rows(z, "ee_target_pose"), stamp)
    points = sorted(int(key.rsplit(".", 1)[0].split("points")[1]) for key in n
                    if re.fullmatch(r'field\.points\d+\.positions0', key))
    return dict(measured_stamp_ns=int(m["field.header.stamp"]), q=values(m, "field.position"),
                dq=values(m, "field.velocity"), reference_stamp_ns=int(n["field.header.stamp"]),
                goal_q=values(n, "field.points" + str(points[-1]) + ".positions"),
                goal_xyz=[float(pose["field.pose.position." + a]) for a in "xyz"],
                goal_quat=[float(pose["field.pose.orientation." + a]) for a in "xyzw"])


def flatten(seq):
    return " ".join(map(str, seq))


def extract(case, score_path, folder):
    archive = next((case / "baseline/fixed/runtime").glob("*RESULT*.zip"))
    obs_path = next(case.rglob(case.name + "_observation.jsonl"))
    score = json.loads(score_path.read_text())
    if score["archive_sha256"] != digest(archive):
        raise ValueError("L2 and source bundle must have the same SHA256")
    obs = [json.loads(line) for line in obs_path.read_text().splitlines()]
    output, events = [], []
    with ZipFile(archive) as z:
        control = z.read("logs/controlled.log").decode(errors="replace").splitlines()
        wires = dict((int(r["seq"]), (t, r)) for t, r in messages(z, "verification_outcome"))
        summaries = list(messages(z, "local_planner_summary"))
        tracker = list(messages(z, "tracker_summary"))
        for seq in (15, 67):
            receipt, r = wires[seq]
            # Prefer the exact native callback, independent ROS topic receipt and subscriber delivery can differ.
            pattern = re.compile(r'\[F1_FINAL_FAILURE\].*?\bseq=' + str(seq) + r'\b')
            line = next(line for line in control if pattern.search(line))
            fields = dict(re.findall(r'(\w+)=([^\s\x1b]+)', line.split("[F1_FINAL_FAILURE]", 1)[1]))
            stamp = int(fields["ros_ns"])
            actual = next(n for n in score["actual_starts"] if int(n["ros_ns"]) >= stamp)
            actual_ros = int(actual["ros_ns"])
            actual_wall = (int(actual["wall_ns"]) - int(fields["wall_ns"])) / 1.e9
            state = original_state(z, stamp)
            resolution = next(((n, d) for n, d in summaries if n >= stamp and
                               d.get("event") == "candidate_replacement_trigger_retired"), None)
            guard_rows = [x for x in control if "[PLAN_BLOCKED]" in x or "[PLAN_START_FAILED]" in x or
                          "[candidate_replacement_trigger_retired]" in x or "[F1_PLAN_STARTED]" in x]
            def relevant(x):
                m = re.search(r',\s*(\d+\.\d+)\]', x)
                return m and stamp/1.e9-.05 <= float(m[1]) <= actual_ros/1.e9+.08
            states = [(t, {k:v for k,v in f.items() if k in
                       {"event","plan_requested","plan_running","plan_request_reason","query_stamp_ns",
                        "candidate_replacement_trigger_pending","candidate_replacement_pending",
                        "state_evidence_retry_pending","final_vbc_hold","final_vbc_failures",
                        "repair_no_progress_hold","safe_stall_active","observation_token","mode_epoch"}})
                      for t, f in summaries if stamp-.05e9 <= t <= actual_ros+.02e9]
            tracker_sample = next((v for t,v in reversed(tracker) if t <= stamp), {})
            selected = [e for e in obs if stamp/1.e9-.2 <= e["ros_s"] <= actual_ros/1.e9+.02 and
                        e["stage"] in ("local_r1_observation_direction","waypoint_generated","scheduled",
                                      "local_r1_refused","r1_joint_freshness","generation_started")]
            last_schedule = next((e["fields"] for e in reversed(obs) if e["ros_s"] <= stamp/1.e9 and
                                  e["stage"] == "scheduled"), None)
            token = (last_schedule or {}).get("observation_token", "none")
            seen = json.loads(r["vbc_evidence"])
            events.append(dict(seq=seq, receipt_ros_ns=receipt, native_failure=fields, actual_start=actual,
                               elapsed_wall_s=actual_wall, tracker_at_failure=tracker_sample,
                               measured_and_reference=state, actual_r1=selected, planner_snapshots=states,
                               native_events=[x for x in guard_rows if relevant(x)],
                               vbc_violations=seen["violations"]))
            # The private component uses the original clock, observed state, token, and untouched wire payload.
            output.extend(["CASE " + flatten((seq, fields["owner_plan"], fields["owner_epoch"], stamp,
                           state["measured_stamp_ns"], state["reference_stamp_ns"], token)),
                           "STATE " + flatten(state["q"] + state["dq"] + state["goal_q"] +
                                              state["goal_xyz"] + state["goal_quat"])])
            if seq == 67:
                if not resolution: raise ValueError("missing original trigger retirement")
                scheduled = last_schedule
                point, = scheduled["points"]
                output.append("TARGET " + flatten((scheduled["obligation_id"], *point, *scheduled["q_vis"],
                                                   *scheduled["q_vis_joint_mask"])))
                retirement = next(line for line in guard_rows if "[candidate_replacement_trigger_retired]" in line and
                                  str(last_schedule["observation_token"]) in line and relevant(line))
                native_stamps = re.findall(r',\s*(\d+\.\d+)\]',retirement.split("[candidate_replacement_trigger_retired]")[0])
                t = round(float(native_stamps[-1])*1e9); m = original_state(z, t)
                output.append("RETIRE " + flatten((t, m["measured_stamp_ns"], *m["q"], *m["dq"])))
            output.append("FINAL " + " ".join(k + "=" + v for k,v in r.items()))
    folder.mkdir(parents=True, exist_ok=True)
    event_file = folder / "source_events.txt"
    event_file.write_text("\n".join(output) + "\n")
    return event_file, dict(archive_sha256=digest(archive), original_l2_sha256=digest(score_path),
                            observation_sha256=digest(obs_path), source_events_sha256=digest(event_file),
                            incidents=events)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("case", "score", "work", "native", "runtime", "output"):
        p.add_argument("--" + label, type=Path, required=True)
    p.add_argument("--extract-only", action="store_true")
    args=p.parse_args()
    case=args.case.resolve(); output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    events, sources=extract(case,args.score.resolve(),args.work.resolve())
    (output/"historical_incidents.json").write_text(json.dumps(sources,indent=2)+"\n")
    if args.extract_only: return
    root=Path(__file__).resolve().parents[2]; fixture=root/"scripts/test_phase_e_observation_wait_component.cpp"
    geometry=case/"baseline/fixed/runtime/src/arm_description/urdf"
    os.environ.update(CARE_G3_SOURCE=str(events),CARE_G3_GEOMETRY=str(geometry))
    exe=build(root,args.native.resolve(),args.runtime.resolve(),args.work.resolve(),fixture)
    receipt=output/"native_component.json"
    exercise(exe,args.native.resolve(),fixture,receipt,[
        "Both original final VBC payloads, actual measured q,dq, task reference endpoint and goal",
        "Missing q_vis keeps R1 bootstrap active; blocked existing target keeps token and VBC ledger",
        "Real replacement trigger blocks until retirement before a new measured task solve",
        "Actual published local CDF request carries rejected cell centers at native task and braking knots",
        "No raw, signed trajectory or execution granted by the fixture",
        "Disabled switch, wrong stamp and repeated geometry cannot create another overlap trial"])
    proof=json.loads(receipt.read_text())
    proof.update(archive_sha256=sources["archive_sha256"], source_events_sha256=sources["source_events_sha256"],
                 geometry={p.name:digest(p) for p in geometry.glob("*.urdf")},
                 scope="Source-bound native component. The private timer uses the historical ROS times. Historical waits remain measured in the original window. The component does not run the CDF worker, signer, or actuator.")
    receipt.write_text(json.dumps(proof,indent=2)+"\n")


if __name__=="__main__": main()
