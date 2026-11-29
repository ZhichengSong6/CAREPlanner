"""Compare the G4 first path and the actual NORMAL candidates on a G5 offer's native map."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from audit_viewpoint_windows import ros_fields
from calibrate_tracking_envelope import MODEL, save_json, sha
from monitor_grid_replay import GRID, states_from_grid
from observation_gain import read
from oracle_path import ACCEL, motion_samples, profile
from slow_motion_attribution import archive_case
from slow_motion_solves import trajectories


def first_edge_queries(selection):
    lines = []
    base = 0.0
    for step in selection["execution"]:
        if step.get("action") == "certified_endpoint_hold":
            q = step["q"]
            lines.append(("sign", base, q, np.zeros(7)))
            continue
        a, b = np.asarray(step["start_q"]), np.asarray(step["end_q"])
        peak, duration = profile(a, b)
        if not np.allclose(peak, step["peak_dq"]) or not np.isclose(duration, step["time_s"]):
            raise ValueError("G4 path speed differs from its recorded profile")
        qq, times, _ = motion_samples(a, b, 0., np.arange(0., duration, .010))
        ramp = np.max(np.abs(peak))/ACCEL
        for q,t in zip(qq,times):
            v = peak * max(0., min(1., t/ramp, (duration-t)/ramp))
            lines.append(("sign",base+t,q,v))
        base += duration
    return lines


def native_decisions(binary, model, table, state, queries, occupied_margins):
    header = [*replay.SHAPE, *replay.LO, replay.RES]
    data = [" ".join(map(str,header))]
    data.extend(" ".join(map(str,[mode,t,*q,*v])) for mode,t,q,v in queries)
    with tempfile.TemporaryDirectory() as tmp:
        cells = Path(tmp)/"grid"
        cells.write_bytes(state.tobytes())
        proc = subprocess.run([binary, "replay", model, table, cells],input="\n".join(data)+"\n",
            capture_output=True,text=True,check=True,env=dict(os.environ,CARE_TRACKING_ENVELOPE_FILE=str(occupied_margins)))
    answers = [l.split() for l in proc.stdout.splitlines() if l.startswith("decision ")]
    if len(answers) != len(queries):
        raise ValueError("Incomplete native knot replay")
    return [x[2:] for x in answers if x[3] != "pass"]


def audited_variants(p, axis, oracle_peak):
    """Use explicit native knots in each comparison; any single veto suffices at this grid."""
    q, v, t = p[:,:7], p[:,7:14], p[:,-1]*1e-9
    projector = np.outer(axis,axis)
    for geometry, positions, speeds in (("issued_for_audit",q,v),
            ("projected_to_g4_direction",q[0]+(q-q[0])@projector,v@projector)):
        scale = max(1.,float(np.abs(speeds).max())/oracle_peak)
        for rate, stretch in (("archived_timing",1.),("at_most_g4_peak_speed",scale)):
            yield geometry,rate,stretch,[("sign",a*stretch,b,c/stretch) for a,b,c in zip(t,positions,speeds)]


def comparison(root, stage, spec, binary, tag):
    evidence = read(stage/"g5"/(tag+"_viewpoint.json"))
    case, archive, _ = archive_case(root,tag)
    if sha(archive) != evidence["archive_sha256"]:
        raise ValueError("Directed archive hash mismatch")
    model = case/"baseline/fixed/runtime"/MODEL
    table = stage/"g1/brake_start_envelope.json"
    selection = read(spec.with_name("selections.json"))[0]
    queries = first_edge_queries(selection)
    occupied = stage.parent/"612_round5/e1/tracking_envelope.json"
    displacement = np.asarray(selection["q"])-selection["start_q"]
    axis = displacement/np.linalg.norm(displacement)
    peak = max(np.abs(edge["peak_dq"]).max() for edge in selection["execution"] if "peak_dq" in edge)
    result = []
    with ZipFile(archive) as z, open_bag(z.read("run/geometry_observations.bag")) as bag:
        raws = trajectories(z, "raw_candidate_trajectory")
        audited = trajectories(z,"audited_candidate_trajectory")
        reviews = list(ros_fields(z,"verification_outcome"))
        for session in evidence["sessions"]:
            if session["oracle_sha"] != sha(spec) or not np.array_equal(selection["q"],session["q"]):
                raise ValueError("G4 and G5 target differ")
            related = [v for _,v in reviews if int(v.get("raw_candidate_stamp_ns",0)) in session["raw_segments"]]
            wanted = {session["frontier_stamp_ns"]} | {int(v["map_stamp_ns"]) for v in related if v.get("map_stamp_ns","").isdigit()}
            maps = {}
            for _,m,_ in bag.read_messages(topics=[GRID]):
                ns=m.header.stamp.to_nsec()
                if ns not in wanted:
                    continue
                state=states_from_grid(m)
                if ns in maps and not np.array_equal(state,maps[ns]):
                    raise ValueError("Ambiguous native grid timestamp")
                maps[ns]=state
            pose_map = maps[session["frontier_stamp_ns"]]
            if np.count_nonzero(pose_map) != session["source_known_count"]:
                raise ValueError("G5 recorded offer differs from native map")
            vetoes = native_decisions(binary,model,table,pose_map,queries,occupied)
            candidates = []
            for raw in session["raw_segments"]:
                p = raws.get(raw)
                if p is None:
                    candidates.append(dict(raw=raw,positions_logged=False))
                    continue
                delta = p[-1,:7]-p[0,:7]
                alignment = float((np.asarray(session["q"])-p[0,:7]) @ delta)
                candidates.append(dict(raw=raw,positions_logged=True,planned_delta_rad=delta.tolist(),
                                       q_error_reduction_rad=float(np.linalg.norm(np.asarray(session["q"])-p[0,:7])
                                           -np.linalg.norm(np.asarray(session["q"])-p[-1,:7])),goal_dot_delta=alignment))
            alternatives=[]
            for f in related:
                audit_ns=int(f.get("audited_trajectory_stamp_ns",0))
                stamp=f.get("map_stamp_ns","")
                map_ns=int(stamp) if stamp.isdigit() else None
                record=dict(audit_ns=audit_ns, raw_ns=int(f["raw_candidate_stamp_ns"]),map_ns=map_ns,
                            native_verdict=f["result"],native_gate=f.get("safety_gate"),comparisons=[])
                if map_ns in maps and audit_ns in audited:
                    for geometry,rate,stretch,items in audited_variants(audited[audit_ns],axis,peak):
                        failures=native_decisions(binary,model,table,maps[map_ns],items,occupied)
                        record["comparisons"].append(dict(geometry=geometry,rate=rate,time_scale=stretch,
                            tested=len(items),vetoed=len(failures),first_veto=failures[:1]))
                alternatives.append(record)
            result.append(dict(id=session["id"],token=session["token"],source_map_ns=session["frontier_stamp_ns"],
                known_cells=int(np.count_nonzero(pose_map)),offered_q=session["measured_q"],
                checked_sample_count=len(queries),vetoed_sample_count=len(vetoes),first_veto=vetoes[:1],
                normal_candidates=candidates,audited_knot_counterfactuals=alternatives))
    out=dict(tag=tag,archive_sha256=sha(archive), g4_sha256=sha(spec), native_sha256=sha(binary),
             calibration_sha256=sha(table), sessions=result,
             scope="Pointwise G2 signer at native G5 offer map, for the logged G4 trapezoid. Does not model between-sample enclosures, GCDF, future revisions, or actual execution.")
    save_json(stage/"g5"/(tag+"_first_edge.json"),out)
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--oracle",type=Path,required=True)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("tags",nargs="+")
    a=p.parse_args()
    for tag in a.tags:
        v=comparison(a.workspace.resolve(),a.stage.resolve(),a.oracle.resolve(),a.binary.resolve(),tag)
        print(tag,[(x["vetoed_sample_count"],x["checked_sample_count"]) for x in v["sessions"]],flush=True)
