"""Score the physical, map and packet outcomes of one directed G4 step under its actual E4 token."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from audit_viewpoint_windows import audit, ros_fields
from calibrate_tracking_envelope import save_json, sha
from monitor_grid_replay import GRID, states_from_grid
from observation_gain import STUDY, read
from score_hard_floor import score as physical_score
from score_start_motion import applied_samples, score as start_score
from slow_motion_attribution import archive_case, rows
from run_baseline import verify_calibration_controller


def map_gain(sequence, flat):
    if not sequence or sequence[0][1][flat] != 0:
        raise ValueError("Directed step requires its own native initially UNKNOWN map")
    original = sequence[0][1]
    after = np.zeros(original.shape, bool)
    first = None
    for stamp,state in sequence[1:]:
        after |= state!=0
        if first is None and state[flat]!=0:
            first = dict(stamp_ns=stamp, state=int(state[flat]))
    return np.flatnonzero((original==0) & after).tolist(),first


def compare_gain(predicted, observed):
    ref,actual=set(predicted),set(observed)
    if not ref:
        raise ValueError("Oracle predicted no new cells")
    relative=abs(len(actual)-len(ref))/len(ref)
    return dict(expected=len(ref), observed=len(actual), relative_count_error=relative,
                within_20_percent=relative<.20, same_ids=len(actual&ref),
                only_simulated=sorted(ref-actual),only_online=sorted(actual-ref))


def nearest_stop(t,velocity,applied,target,lo,hi,require_target=False):
    near=(t>=lo)&(t<=hi)&(velocity<=.01)
    if require_target:near &= target<=.02
    for i in np.flatnonzero(near):
        prev=applied[applied[:,0]<=t[i]]
        if len(prev) and t[i]-prev[-1,0]<=50000000 and prev[-1,1]<=1e-6:
            return int(t[i])
    return None


def report_sessions(root, out, tags):
    """Preserve all original and corrected attempts with their actual ownership and decisions."""
    table = []
    details = []
    for tag in tags:
        case, archive, _ = archive_case(root, tag)
        score_record = read(out/(tag+"_directed.json"))
        audit_record = read(out/(tag+"_viewpoint.json"))
        receipt = read(case/"baseline/runs"/(tag+".json"))
        if receipt["result"]["archive_sha256"] != score_record["archive_sha256"]:
            raise ValueError("Score belongs to a different archive for " + tag)
        with ZipFile(archive) as z:
            reviews = list(ros_fields(z, "verification_outcome"))
        offers = {int(o["id"]):o for o in audit_record["sessions"]}
        for session in score_record["sessions"] or [{}]:
            offer = offers.get(int(session.get("id", 0)), {})
            raws = set(offer.get("raw_segments", []))
            decisions = []
            for at, fields in reviews:
                if int(fields.get("raw_candidate_stamp_ns", 0)) not in raws:
                    continue
                decisions.append(dict(stamp_ns=at, **{k:fields.get(k) for k in
                    ("raw_candidate_stamp_ns", "audited_trajectory_stamp_ns", "execution_stamp_ns", "committed",
                     "result", "safety_gate", "failure_kind", "blocker_cell", "unified_check", "path_signature")}))
            gain = session.get("gain", {})
            proofs = session.get("raw_packet_proofs", [])
            ray_file = out/(tag+"_target_rays.json")
            photon_records = read(ray_file) if ray_file.is_file() else {}
            if photon_records and photon_records["archive_sha256"] != score_record["archive_sha256"]:
                raise ValueError("Ray evidence belongs to a different archive")
            photons = next((r for r in photon_records.get("sessions", [])
                            if r["id"] == session.get("id")), {})
            counts = photons.get("totals", {})
            row = dict(tag=tag, id=offer.get("id"), offer_epoch=offer.get("epoch"),
                       reference_ready_epoch=offer.get("reference_ready_epoch"),
                       first_exposure_ns=offer.get("first_exposure_ns"),
                       initial_known_cells=offer.get("source_known_count"), accepted=session.get("accepted", False),
                       token_ms=(session["end_ns"]-session["begin_ns"])/1e6 if session.get("accepted") else None,
                       raw_candidates=len(raws), signed=session.get("issued_segments", 0),
                       first_applied_ns=session.get("first_applied_nonzero_ns"),
                       signed_to_first_command_ms=session.get("signed_to_first_nonzero_ms"),
                       reached_q1_ns=session.get("first_measured_arrival_ns"), settled_at_q1_ns=session.get("settled_at_q1_ns"),
                       d_min_mm=score_record["whole_window_d_min_m"]*1000,
                       execution_violations=score_record["execution_audit_unsafe"],
                       map_first_known_ns=(session.get("target_first_known_snapshot") or {}).get("stamp_ns"),
                       joined_head_frames=photons.get("unique_physical_head_frames"),
                       aimed_raw_rays=counts.get("raw_aimed"), crossed_raw_rays=counts.get("raw_traversal"),
                       in_cell_raw_hits=counts.get("raw_hit"), end_guard_clipped=counts.get("clipped_by_endpoint_guard"),
                       between_mapper_samples=counts.get("no_sample_in_free_interval"), filtered_free_write_rows=counts.get("free_write_rows"),
                       filtered_occupied_write_rows=counts.get("occupied_write_rows"),
                       proven_packets=len(proofs), predicted_gain=gain.get("expected"),
                       actual_gain=gain.get("observed"), gain_relative_error=gain.get("relative_count_error"),
                       end=session.get("end_reason", "no_accepted_directed_step"), O2=session.get("success", False))
            table.append(row)
            details.append(dict(**row, archive_sha256=score_record["archive_sha256"],
                                raw_candidates_ns=sorted(raws), signed_reviews=decisions,
                                packet_witnesses=proofs, native_outcomes=offer.get("native", [])))
    save_json(out/"step_evidence.json", details)
    with (out/"directed_results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    return table


def score(root,out,tag,oracle):
    case,path,_=archive_case(root,tag)
    record=read(case/"baseline/runs"/(tag+".json"))
    verify_calibration_controller(record)
    spec=read(oracle);truth=read(oracle.with_name("q1_step_first_sources.json"))
    if (spec["q1_star"]!=truth["q1_star"] or spec["suggested_cell"]["flat"]!=truth["target_flat"]
            or sha(case/"baseline/fixed/runtime/oracle_step.json")!=sha(oracle)):
        raise ValueError("Unexpected G4 target in directed run")
    safe=physical_score(root,tag,out,case/"baseline/fixed/runtime/brake_start_envelope.json")
    signed=start_score(root,tag,out)
    m=audit(root,tag)
    save_json(out/(tag+"_viewpoint.json"),m)
    with np.load(out/(tag+"_physical.npz")) as physical:
        t,q,dq,d=physical["t_ns"],physical["q"],physical["dq"],physical["distances_m"]
    speed=np.max(np.abs(dq),axis=1)
    qdist=np.linalg.norm(q-np.asarray(spec["q1_star"]),axis=1)
    flat=truth["target_flat"]
    sessions=[];lo,hi=m["window_ros_ns"]
    with ZipFile(path) as z:
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            # Use the map version explicitly named by the offer, then monotonically
            # join every map revision observed during the accepted operation.
            timeline={}
            for _,msg,_ in bag.read_messages(topics=[GRID]):
                stamp=msg.header.stamp.to_nsec()
                key=stamp,msg.header.seq
                timeline[key]=states_from_grid(msg)
            grids=sorted(timeline.items())
        applied=np.column_stack(applied_samples(rows(z, "actuator_watchdog_state"),
                                               "field.header.stamp", "field.applied_velocity"))
        if not len(applied):
            raise ValueError("Missing real actuator outputs")
    for o in m["sessions"]:
        events=o["native"]
        starts=[int(e["ros_ns"]) for e in events if e["event"] in ("request_normal","started")]
        if not starts:
            sessions.append(dict(id=o["id"],accepted=False,native=events,success=False))
            continue
        begin=min(starts)
        ends=[e for e in events if e["event"] not in ("request_normal","started","at_view")]
        finish=min([int(e["ros_ns"]) for e in ends]+[hi])
        owned={i["execution_ns"] for i in o["issued"] if i["tracker_received"]}
        motion=sorted((a["first_nonzero_command_ns"],a["execution_stamp_ns"]) for a in signed["owners"]
            if a["execution_stamp_ns"] in owned and a["first_nonzero_command_ns"] is not None
            and begin<=a["first_nonzero_command_ns"]<=finish)
        first,owner=motion[0] if motion else (None,None)
        source=[(stamp[0],state) for stamp,state in grids if stamp[0]==int(o["frontier_stamp_ns"])]
        if not source:
            raise ValueError("Missing native monitored map named by the offer")
        at_start=[(stamp[0],state) for stamp,state in grids if stamp[0]<=begin]
        changing=[(stamp[0],state) for stamp,state in grids if begin<stamp[0]<=finish]
        observed,when=map_gain([at_start[-1]]+changing,flat)
        matched=compare_gain(truth["full_motion_new_cells"],observed)
        use=(t>=begin)&(t<=finish)
        closest=float(qdist[use].min()) if use.any() else None
        arrival=t[use & (qdist<=.02)]
        moved=t[use & (speed>.01)]
        native_arrival=[int(e["ros_ns"]) for e in events if e["event"]=="at_view"]
        stopped=nearest_stop(t,speed,applied,qdist,int(moved[0]),finish) if len(moved) else None
        at_view_stop=nearest_stop(t,speed,applied,qdist,int(arrival[0]),finish,True) if len(arrival) else None
        evidence=[p for p in o["observations"] if p["replay"]["qualified"]]
        passes=bool(first and when and evidence and safe["d_min_m"]>=.005 and matched["within_20_percent"]
                    and record["result"]["execution_vbc"]["unsafe"]==0)
        sessions.append(dict(id=o["id"],token=o["token"],accepted=True,begin_ns=begin,
            end_ns=finish,end_reason=ends[0]["event"] if ends else "window_end_without_native_termination",
            issued_segments=len(owned),first_applied_nonzero_ns=first,first_signed_owner_ns=owner,
            signed_to_first_nonzero_ms=(first-owner)/1e6 if first else None,
            first_measured_motion_ns=int(moved[0]) if len(moved) else None,
            closest_q_distance_rad=closest,first_measured_arrival_ns=int(arrival[0]) if len(arrival) else None,
            native_at_view_ns=native_arrival, first_rest_after_motion_ns=stopped,settled_at_q1_ns=at_view_stop,
            d_min_during_token_m=float(d[use].min()) if use.any() else None,
            initial_unknown_source_map_ns=source[-1][0],starting_map_at_native_acceptance_ns=at_start[-1][0],
            target_first_known_snapshot=when,raw_packet_proofs=evidence, gain=matched,
            online_new_flat_ids=observed, success=passes,
            physically_arrived_and_settled=bool(len(arrival) and at_view_stop)))
    result=dict(tag=tag,archive_sha256=sha(path),g4_sha256=sha(oracle),
        oracle_selection=spec.get("selection_source","Shortest G4 first motion plus endpoint exposure among the three height_clutter seeds"),
        q1=spec["q1_star"],cell=spec["suggested_cell"],whole_window_d_min_m=safe["d_min_m"],
        max_50mm_cube_depth_m=safe["max_cell_penetration_m"],strict_task_goal_reached=record["result"]["strict_success"],
        execution_audit_unsafe=record["result"]["execution_vbc"]["unsafe"],sessions=sessions,
        confirmed_packets=sum(len(x.get("raw_packet_proofs",[])) for x in sessions),
        succeeded=any(x["success"] for x in sessions))
    save_json(out/(tag+"_directed.json"),result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--oracle",type=Path,required=True);p.add_argument("tags",nargs="+")
    p.add_argument("--summary-only",action="store_true",help="Join completed scores to original raw candidate verdicts")
    a=p.parse_args()
    if not a.summary_only:
        for tag in a.tags:
            x=score(a.workspace.resolve(),a.output.resolve(),tag,a.oracle.resolve())
            print(tag,x["succeeded"],len(x["sessions"]),x["confirmed_packets"],flush=True)
    report_sessions(a.workspace.resolve(),a.output.resolve(),a.tags)
