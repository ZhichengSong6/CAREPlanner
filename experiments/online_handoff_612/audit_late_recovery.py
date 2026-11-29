"""Recover owners, blocked states and replacement outcomes after real late or censored final refusals."""

import json
from zipfile import ZipFile

from audit_final_failure_recovery import markers, paths
from score_replacement_evidence import grid_index
from slow_motion_attribution import messages


def changes(records, keys):
    result = []
    for row in records:
        same = {k: row.get(k) for k in keys}
        if result and same == result[-1]["state"]:
            result[-1]["last_wall_s"] = row["wall"]
            result[-1]["samples"] += 1
        else:
            result.append(dict(first_wall_s=row["wall"], last_wall_s=row["wall"], samples=1, state=same))
    return result


def owned_replacements(raw, requests, grants):
    names = ("request_id", "mode_epoch", "query_stamp_ns")
    def key(f): return tuple(f.get(k) for k in names)
    owners = {key(r): r for _, r in requests if r.get("action") == "reserve"
              and r.get("trigger_raw_candidate_stamp_ns") == str(raw)}
    out = []
    for identity, reserve in owners.items():
        response = [(t, f) for t, f in grants if key(f) == identity]
        finish = [(t, f) for t, f in requests if f.get("action") == "finish" and key(f) == identity
                  and f.get("observation_token") == reserve.get("observation_token")
                  and f.get("obligation_id") == reserve.get("obligation_id")]
        out.append(dict(reserve=reserve, grant=response, finish=finish))
    return out


def write_chains(root, stage, case, details, out):
    tag = case["tag"]
    file = out / "late_recovery_chains" / (tag + ".json")
    if file.is_file() and json.loads(file.read_bytes()).get("archive_sha256") == case["archive_sha256"]:
        return
    late = [f for f in details["final_failures"] if not f["within_2s"]]
    result = []
    if late:
        run, archive, w = paths(root, stage, tag)
        with ZipFile(archive) as z:
            events = markers(run, tag, z, w)
            signed = {(int(f["seq"]), int(f["raw_candidate_stamp_ns"]), int(f["audited_trajectory_stamp_ns"])):f
                      for _, f in messages(z, "verification_outcome")}
            requests, grants = list(messages(z,"candidate_replacement_request")), list(messages(z,"candidate_replacement_grant"))
        for f in late:
            seq, raw, audit = f["seq"], f["raw"], f["audit"]
            wire = signed[seq, raw, audit]
            records = [e for e in events if e["event"] == "F1_FINAL_FAILURE" and
                       all(e.get(k) == str(x) for k, x in (("seq",seq),("raw", raw),("audit",audit)))]
            receipt = records[0] if records else None
            lo = receipt["wall"] if receipt else f["receipt_wall_bounds_s"][0]
            end = min(details["window_wall_s"], lo + f["wait_wall_s"]) if f["wait_wall_s"] is not None else details["window_wall_s"]
            matched = [e for e in events if lo <= e["wall"] <= end]
            evidence = wire.get("vbc_evidence","none")
            spatial = json.loads(evidence) if evidence.startswith("{") else {}
            cells = []
            if spatial.get("trajectory_stamp_ns") == str(audit):
                cells = [dict(cell=grid_index(v["point"]),point_m=v["point"],link=v.get("sweeping_link"),
                              layer=v.get("layer"),refinement=v.get("refinement_status"))
                         for v in spatial.get("violations",[]) if "point" in v]
            token = next((a for a in reversed(case["actions"])
                          if a["valid_from_ros_ns"] <= f["ros_ns"] < a["valid_until_ros_ns"]), None)
            r1 = dict(token=token["token"],cells=token["grid_cells"],head=token["sensor"],
                      first_ros_ns=token["valid_from_ros_ns"],last_ros_ns=token["valid_until_ros_ns"]) if token else None
            result.append(dict(failure=f, native_failure=receipt, audited_frontier=cells,
                r1_at_receipt=r1, r1_publications_during_wait=[
                    dict(token=a["token"],cells=a["grid_cells"],relative_wall_s=a["wall_from_s"])
                    for a in case["actions"] if lo <= a["wall_from_s"] <= end],
                replacement_owned_by_this_refusal=owned_replacements(raw,requests,grants),
                physical_and_planning_states=changes([e for e in matched if e["event"] == "F1_LIVENESS"],
                        ("holding","outside","terminal","plan_requested","plan_running","plan_request_reason",
                         "candidate_replacement_pending","replacement_trigger_pending","state_retry_pending","tracker_state",
                         "tracker_source","terminal_reason")),
                native_blocked_states=changes([e for e in matched if e["event"] in ("LIVENESS_SAMPLE","LIVENESS_STALL")],
                        ("plan_block_reason","plan_request_reason","candidate_replacement_pending","state_evidence_retry_pending",
                         "state_evidence_retry_used","remaining","safe_frontier_state","terminal_reason"))))
    file.parent.mkdir(parents=True,exist_ok=True)
    file.write_text(json.dumps(dict(tag=tag,archive_sha256=case["archive_sha256"],chains=result),indent=2)+"\n")
