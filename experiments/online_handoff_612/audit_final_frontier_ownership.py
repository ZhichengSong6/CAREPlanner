"""Follow an unresolved exact VBC receipt through the existing point owner and observation pin."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_final_failure_recovery import paths, save, sha
from slow_motion_attribution import messages


def points(values):
    return sorted({tuple(round(float(x), 6) for x in row) for row in values})


def compact(row, keys):
    return {k: row[k] for k in keys.split() if k in row}


def run(root, stage, tag, seq):
    runtime, archive, window = paths(root, stage, tag)
    observations = runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
    result = json.loads((stage / "windows" / (tag + ".json")).read_bytes())
    failure = next(r for r in result["final_failures"] if r["seq"] == seq)
    end = window["end_ros_s"]
    with ZipFile(archive) as z:
        triggers = list(messages(z, "candidate_replacement_trigger"))
        _, trigger = next((s, f) for s, f in triggers
                          if int(f["raw_candidate_stamp_ns"]) == failure["raw"] and
                          int(f["audited_trajectory_stamp_ns"]) == failure["audit"])
        stream = [json.loads(row) for row in z.read("run/projector_traces/candidate_replacement.jsonl").splitlines()]
        handoffs = []
        for line in z.read("logs/controlled.log").decode(errors="replace").splitlines():
            match = re.search(r"\[(\d+\.\d+),\s*(\d+\.\d+)\]: \[LOCAL_R1_HANDOFF\] (.*)", line)
            if match and float(match[2]) <= end:
                fields = dict(x.split("=", 1) for x in match[3].split() if "=" in x)
                if fields.get("event") == "received":
                    handoffs.append(dict(ros_s=float(match[2]), **fields))
    token = trigger["observation_token"]
    finish = next(x for x in stream
                  if x.get("query_stamp_ns") == trigger["query_stamp_ns"] and x.get("old_token") == token and
                  x.get("event","").startswith("geometry_rejected:"))
    sensor = finish["selected_sensor_id"]
    signed_points = points(p.split(",") for p in trigger["repeated_points"].split(";"))
    lease_points = points(finish["application_points"])
    with observations.open() as stream_file:
        after = [x for x in map(json.loads, stream_file) if finish["ros_s"] <= x["ros_s"] <= end]
    published = [x for x in after if x["stage"] == "acquisition_published"]
    seen = [x for x in after if x["stage"] == "seen_query" and x["fields"]["observation_token"] == token]
    refresh = [x for x in after if x["stage"] == "final_vbc_recovery" and x["fields"].get("observation_token") == token]
    owners = [x for x in stream if x["event"] in
              ("owner_promotion_requested","owner_promotion_applied_requires_existing_gates",
               "ancestor_owner_restored_requires_existing_gates","point_owner_promotion_exhausted")]
    all_receipts = {x["raw"]:x for x in result["final_failures"]}
    repeated = []
    for _, row in triggers:
        raw = int(row["raw_candidate_stamp_ns"])
        identified = all_receipts.get(raw)
        grid = points(p.split(",") for p in row["repeated_points"].split(";")) if row.get("repeated_points") else []
        if identified and row.get("observation_token") == token and grid == signed_points:
            repeated.append(dict(seq=identified["seq"], raw=raw, audit=identified["audit"], result=identified["result"]))
    geom = finish["application_geometry"]
    return dict(tag=tag, window_end_ros_s=end,archive_sha256=sha(archive),
        source_observation_jsonl_sha256=sha(observations), final_receipt=failure, exact_VBC_trigger=trigger,
        other_native_final_triggers_on_same_points=repeated, native_final_cells_m=signed_points,
        replacement_cells_m=lease_points, common_cells_m=sorted(set(signed_points) & set(lease_points)),
        replacement=compact(finish,"event request_id old_token mode_epoch query_stamp_ns ros_s new_token grant"),
        replacement_geometry=dict(sensor=sensor, **compact(geom,"reject_reason min_conservative_g "
                "minimum_conservative_g_required direction_start_margin_m direction_target_margin_m")),
        owner_history=[compact(row, "ros_s event request_id active_id owner_id point query_stamp_ns "
                                    "trigger_raw_candidate_stamp_ns new_token ancestor") for row in owners],
        published_acquisition_pairs_and_count=[
            dict(active=k[0], feedback=k[1], count=n) for k,n in Counter(
                (x["fields"]["active_observation_token"], x["fields"]["active_feedback_token"])
                for x in published).items()],
        same_token_seen_query_count=len(seen), same_token_true_sightings=sum(x["fields"]["actual_seen"] for x in seen),
        refreshed_local_rows=[dict(ros_s=x["ros_s"],**compact(x["fields"],"reason attempted_sensors"))
                              for x in refresh],
        last_native_direction_receipt=max(handoffs, key=lambda row:row["ros_s"]) if handoffs else None,
        missing_native_rebind=not any(r["ros_s"]>=finish["ros_s"] for r in handoffs),
        code_paths=dict(owner_promotion="CandidateReplacement.offer_final_vbc / owner_promotions",
            acquisition_selection="BlockerAwareVisibilityAcquisitionWaypointNode._ordered_obligations / _dependency_pins",
            terminal_evidence="LocalSparseSCPPlanner::candidateReplacementCallback and finalVerificationCallback",
            measured_boundary="L2 is censored at the physical 60 s wall-clock trial end"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--stage",type=Path,required=True)
    parser.add_argument("--tag",required=True)
    parser.add_argument("--seq",type=int,required=True)
    args=parser.parse_args()
    save(args.stage / f"{args.tag}_seq{args.seq}_frontier_ownership.json",
         run(args.workspace,args.stage,args.tag,args.seq))
