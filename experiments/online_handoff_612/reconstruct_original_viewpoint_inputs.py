"""Recover admissible inputs to the six archived E4 worker requests from original sensors and map counters."""
import argparse
from bisect import bisect_left, bisect_right
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from evaluate_viewpoint_search import STUDY, save, sha
from score_tracking_stops import joint_stream, native_knowledge, possible_inputs
from slow_motion_attribution import messages
from unknown_distance_tracking import PRIOR_TOPIC, RAY_TOPIC

TAGS=("c615e4target1c","c615e4target2","c615e4target3")
MODEL_SHA="c4fbc78fbcb57e6e8eef02b46c7a367e528a8771d772644b717bae70223639f9"
JOINTS=("joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3")


def distinct_float32(values):
    unique = {}
    for stamp,row in values:
        value=np.ascontiguousarray(row,np.float32)
        key=value.tobytes()
        if key not in unique:unique[key]=dict(q_rad=value.tolist(),joint_stamps=[])
        unique[key]["joint_stamps"].append(stamp)
    return list(unique.values())


def worker_settings(root,tag,configured):
    runtime=root/".runtime_tmp"/tag/"baseline/fixed/runtime"
    logs=runtime/"outputs/cdf_model_ab"/(tag+"_ros_logs")
    log=next(logs.glob("*/master.log"))
    lines=log.read_text(errors="replace").splitlines()
    def registration(marker):
        line=next(l for l in lines if marker in l)
        stamp=re.search(r"(\d{4}-\d+-\d+ \d+:\d+:\d+,\d+)",line)[1]
        return datetime.strptime(stamp,"%Y-%m-%d %H:%M:%S,%f"),line
    # The request publisher is constructed after from_node returns, hence after
    # both ROS get_param calls and the worker's geometry/config handshake.
    ready,rline=registration("+PUB [/care_planner/viewpoint/request] /vbc_deadline_waypoint_rolling")
    param,pline=registration("+PARAM [/trajectory_vbc_selector_node/trajectory_vbc/swept_volume_margin_m]")
    occ,oline=registration("+PARAM [/optimized_trajectory_continuity/final_occupied_hard_margin_m]")
    if not ready < min(param,occ):
        raise ValueError("Start order cannot establish missing-parameter defaults")
    return dict(e1_worker_unknown_floor_m=.025,f2_configured_unknown_floor_m=configured,occupied_floor_m=0.,
                worker_start_order=dict(master_log_sha256=sha(log),publisher_registration=rline,
                first_unknown_margin_param=pline,first_occupied_margin_param=oline,
                unknown_param_after_worker_ready_s=(param-ready).total_seconds(),
                occupied_param_after_worker_ready_s=(occ-ready).total_seconds()))


def prepare(root,out,tag):
    stage=root/STUDY/"612_round5/e4"
    case=stage/"window_inputs"/tag
    rt=case/"baseline/fixed/runtime"
    archive=next(rt.glob("*live_"+tag+".zip"))
    deployed=root/".runtime_tmp"/tag/"baseline/fixed/runtime/src/care_visibility_cdf/scripts/viewpoint_search.py"
    if sha(deployed)!=MODEL_SHA:raise ValueError("Actual sampled solver differs from pinned E4 programme")
    meta=json.loads((stage/"frontiers/c614d2clutter1.json").read_bytes())
    c0=json.loads((stage/"c0"/(tag+".json")).read_bytes())["unknown_distance"]["source"]
    ledger=stage/"voxel_ledger"/(tag+".npz")
    opts=json.loads((case/"baseline/runs"/(tag+".json")).read_bytes())["actual_environment"]
    if opts["CARE_ANALYTIC_GROUND_APPLY"]!="false" or opts["CARE_KNOWN_GROUND_ENABLED"]!="false":
        raise ValueError("Raw/R1 replay requires the retained unpartitioned map epoch")
    with np.load(ledger) as f:
        prior,first,hit=[np.array(f[k]) for k in ["initial_map_known","first_tof_known_ros_ns","first_tof_hit_ros_ns"]]
    with ZipFile(archive) as z:
        sp=sorted(joint_stream(z,list(JOINTS)).items())
        rows=list(messages(z,"e3_summary"))
        queries=[q for q in map(json.loads,z.read("run/projector_traces/viewpoint_goal.jsonl").splitlines()) if q.get("event")=="search"]
        if len(queries)!=2:raise ValueError("Exactly two genuine search replies expected")
        ord_times=[t for t,_ in rows];ordinals=[int(f["ray_packet_count"]) for _,f in rows]
        timing=[];headers=[]
        initial_occupied=np.zeros(len(prior),bool)
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            recorded=list(bag.get_type_and_topic_info().topics)
            for topic,msg,rec in bag.read_messages(topics=[PRIOR_TOPIC,RAY_TOPIC]):
                if topic==PRIOR_TOPIC:
                    d=replay.array(msg);idx=replay.indices(np.column_stack([d[k] for k in "xyz"]))
                    initial_occupied[idx[d["occupancy"]>.5]]=True
                else:
                    t=msg.header.stamp.to_nsec();headers.append(t);timing.append(max(t,rec.to_nsec()))
        if len(headers)!=c0["input_packets"] or len(sp)==0:raise ValueError("Missing physical input stream")
        known_by,last_unknown,occupied_by,_=native_knowledge(case,prior,c0["initial_snapshot_ros_ns"])
        _,potential,potential_hit,complete=possible_inputs(z,stage,tag)
    archive_sha=sha(archive)
    for query in queries:
        token=query["token"];map_stamp=query["map_ns"];dispatch=int(token.split("_")[-1])
        trace_counts=query["result"]["counts"]
        if map_stamp!=query["result"]["snapshot_stamp_ns"]:raise ValueError("Wrong map header")
        states=distinct_float32((t,s[1]) for t,s in sp if 0<=dispatch-t<=150_000_000)
        if not states:raise ValueError("No source measurement within original 150 ms gate")
        before=bisect_right(ord_times,map_stamp)-1
        after=bisect_left(ord_times,map_stamp)
        if not 0<=before<=after<len(rows):raise ValueError("Missing bracketing native map reports")
        # A report already received bounds completed packets from below. A report received
        # later cannot by itself bound the earlier source upper (transport can lag).
        # Independently cap by all real source headers physically not later than the grid.
        max_possible=sum(t<=map_stamp for t in headers)
        min_ordinal=ordinals[before]
        if max_possible<min_ordinal:raise ValueError("Clock contradicts E3 packet counts")
        grids={}
        grid_meta={}
        known=(known_by<=map_stamp)
        unknown=(last_unknown>=map_stamp)|((~prior)&(potential>map_stamp)) if map_stamp<complete else last_unknown>=map_stamp
        occ=(occupied_by<=map_stamp)
        for k in range(min_ordinal,max_possible+1):
            t=timing[k-1] if k else -1
            flat=np.zeros(len(prior),np.uint8)
            flat[prior|(first<=t)]=1;flat[initial_occupied|(hit<=t)]=2
            if (unknown&(flat!=0)).any() or (known&(flat==0)).any() or (occ&(flat!=2)).any():
                continue
            grid=flat.reshape(replay.SHAPE)
            key=hashlib.sha256(grid.tobytes()).hexdigest()
            grids[key]=grid
            grid_meta.setdefault(key,dict(ordinals=[],known_cells=int((flat>0).sum()),occupied_cells=int((flat==2).sum())))
            grid_meta[key]["ordinals"].append(k)
        if not grids:raise ValueError("Native/physical whole-grid reconstruction conflicts at "+token)
        bundle=out/"inputs"/(token+".npz")
        bundle.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(bundle,**grids)
        proof=out/"center_proofs"/(token+".npz");proof.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(proof,unknown_proven=unknown.reshape(replay.SHAPE),known_proven=known.reshape(replay.SHAPE),
                            occupied_direct=occ.reshape(replay.SHAPE))
        sensor_guarantees=dict(known_centers_direct=int(known.sum()),unknown_centers_proven=int(unknown.sum()),
                               status_unresolved=int((~(known|unknown)).sum()),occupied_centers_direct=int(occ.sum()),
                               whole_grid_recorded="/care_planner/confidence_map/tracking_evidence" in recorded)
        result=dict(tag=tag,token=token,map_stamp_ns=map_stamp,dispatch_stamp_ns=dispatch,
                    source_archive_sha256=archive_sha,source_ledger_sha256=sha(ledger),deployed_search_sha256=sha(deployed),
                    collision_model=meta["collision_model"],optical_model=meta["optical_model"],cell=query["cell"],
                    e1_unknown_floor_m=float(opts["VBC_SWEPT_VOLUME_MARGIN_M"]),occupied_floor_m=0.,
                    origin=replay.LO.tolist(),resolution=float(replay.RES),shape=list(map(int,replay.SHAPE)),
                    e1_envelope_path=str(root/STUDY/"612_round5/e1/tracking_envelope.json"),
                    f2_envelope_path=str(root/STUDY/"612_round6/f2/tracking_speed_envelope.json"),
                    original=trace_counts,grid_meta=grid_meta,grid_source_bounds=sensor_guarantees,
                    native_before=[ord_times[before],ordinals[before]],first_native_after=[ord_times[after],ordinals[after]],
                    largest_physically_possible_input_ordinal=max_possible,
                    assumed_packet_sequence="Native packet-count prefix of recorded source arrivals; no full grid bytes or R1 joint callback header were archived",
                    states=states,bundle_sha256=sha(bundle),center_proofs_sha256=sha(proof))
        result.update(worker_settings(root,tag,result.pop("e1_unknown_floor_m")))
        save(bundle.with_suffix(".json"),result)
        print(tag,token,len(grids),len(states),sensor_guarantees["status_unresolved"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--tags",nargs="+",default=TAGS)
    p.add_argument("--refresh-settings",action="store_true")
    a=p.parse_args()
    if a.refresh_settings:
        for path in (a.output/"inputs").glob("*.json"):
            d=json.loads(path.read_bytes())
            if sha(path.with_suffix(".npz"))!=d["bundle_sha256"]:raise ValueError("Frozen physical inputs changed")
            original=d.pop("e1_unknown_floor_m",d.get("f2_configured_unknown_floor_m"))
            d.update(worker_settings(a.workspace.resolve(),d["tag"],original));save(path,d)
    else:
        for tag in a.tags:prepare(a.workspace.resolve(),a.output.resolve(),tag)
