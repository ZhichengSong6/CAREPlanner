"""Replay complete signed intervals through the production G2 selector on original evidence."""
import argparse
import hashlib
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import xmlrpc.client
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from calibrate_tracking_envelope import MODEL, save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from monitor_grid_replay import GRID, states_from_grid
from oracle_exploration import read
from replay_f3_braking_decision import inputs
from replay_oracle_first_edge import first_edge_queries
from slow_motion_attribution import archive_case
from slow_motion_solves import trajectories


def grid_file(folder, state):
    cells=state.tobytes()
    path=folder/(hashlib.sha256(cells).hexdigest()+".grid")
    if not path.exists():
        path.write_bytes(cells)
    return str(path)


def historical(root, stage, folder, tag):
    former=read(stage/"g2"/(tag+"_unified_replay.json"))
    _,archive,_=archive_case(root,tag)
    if former["archive_sha256"]!=sha(archive):
        raise ValueError("Historical archive hash mismatch")
    native=read(stage.parent/"612_round6/f3/grid_traces"/(tag+".json"))
    owners={x["owner"] for x in former["records"]}
    events=[v["source_event"] for v in native["stops"] if v["execution_stamp_ns"] in owners]
    with ZipFile(archive) as z:
        signed=trajectories(z,"committed_trajectory")
        geom=RobotGeometry(archive_case(root,tag)[0]/"baseline/fixed/runtime"/MODEL)
        grids,joints=inputs(z.read("run/geometry_observations.bag"),geom.joints,events)
    trials=[]
    for e in events:
        ident=e["execution_stamp_ns"];stamp=e["joint_stamp_ns"]
        q,v=joints[stamp];state,_,_=grids[e["grid_stamp_ns"],e["grid_seq"]]
        knots=[dict(t_ns=int(p[-1]),q=p[:7].tolist(),v=p[7:14].tolist()) for p in signed[ident]]
        trials.append(dict(id=f"{tag}_{ident}",map_ns=e["grid_stamp_ns"],joint_ns=stamp,now_ns=e["decision_ros_ns"],
                           q=q.tolist(),v=v.tolist(),grid=grid_file(folder,state),knots=knots))
    if len(trials)!=len(owners):raise ValueError("Missing historical decision")
    return former["archive_sha256"],trials


def directed(root, stage, folder, tag, selection):
    events=read(stage/"g5"/(tag+"_viewpoint.json"))
    _,archive,_=archive_case(root,tag)
    if events["archive_sha256"]!=sha(archive):raise ValueError("Different directed archive")
    qs={}
    for _,t,q,v in first_edge_queries(selection):
        key=int(round(t*1e9))
        if key in qs and not np.allclose(qs[key]["q"],q,rtol=0,atol=2e-12):
            raise ValueError("Inconsistent G4 path at the same instant")
        qs[key]=dict(t_ns=key,q=np.asarray(q).tolist(),v=np.asarray(v).tolist())
    hold=selection["execution"][-1]
    if hold.get("action")!="certified_endpoint_hold":raise ValueError("Missing endpoint exposure")
    end=max(qs)+round((hold["end_s"]-hold["start_s"])*1e9)
    qs[end]=dict(t_ns=end,q=hold["q"],v=[0.]*7)
    trials=[]
    with ZipFile(archive) as z,open_bag(z.read("run/geometry_observations.bag")) as bag:
        for offer in events["sessions"]:
            source=offer["frontier_stamp_ns"]
            states=[states_from_grid(m) for _,m,_ in bag.read_messages(topics=[GRID]) if m.header.stamp.to_nsec()==source]
            if not states or any(not np.array_equal(states[0],s) for s in states[1:]):
                raise ValueError("Missing or ambiguous offer grid")
            trials.append(dict(id=f"{tag}_{offer['id']}",map_ns=source,joint_ns=offer["measured_stamp_ns"],
                now_ns=offer["ros_ns"],q=offer["measured_q"],v=offer["measured_dq"],
                grid=grid_file(folder,states[0]),knots=list(qs.values())))
    return events["archive_sha256"],trials


def execute_selector(binary, request, env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    uri="http://127.0.0.1:"+str(port)
    env.update(ROS_MASTER_URI=uri,ROS_IP="127.0.0.1",ROS_LOG_DIR=str(request.parent))
    env.pop("ROS_HOSTNAME",None)
    with (request.parent/"private_master.log").open("w") as log:
        master=subprocess.Popen(["roscore","-p",str(port)],env=env,stdout=log,stderr=log,start_new_session=True)
        try:
            for _ in range(100):
                if master.poll() is not None:raise RuntimeError("Private ROS master exited")
                try:
                    if xmlrpc.client.ServerProxy(uri).getPid("/offline_unified_selector")[0]==1:break
                except OSError:
                    pass
                time.sleep(.1)
            else:raise RuntimeError("Private ROS master timed out")
            return subprocess.run([binary,request],env=env,capture_output=True,text=True,check=True,timeout=90)
        finally:
            if master.poll() is None:os.killpg(master.pid,signal.SIGINT)
            master.wait(timeout=15)


def invoke(root, stage, binary, tags):
    case,_,_=archive_case(root,"c616f3empty1")
    urdf=case/"baseline/fixed/runtime"/MODEL
    table=stage/"g1/brake_start_envelope.json"
    design=stage/"g4/exploration/height_clutter_6171403/selections.json"
    sources={};trials=[]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for tag in tags:
            archive,records=(historical(root,stage,folder,tag) if tag.startswith("c616") else
                             directed(root,stage,folder,tag,read(design)[0]))
            sources[tag]=archive;trials.extend(records)
        config=dict(shape=list(map(int,replay.SHAPE)),origin=replay.LO.tolist(),res=float(replay.RES),
                    primitive=str(urdf),robot=str(urdf.with_name("Arm.urdf")),table=str(table),trials=trials)
        request=folder/"request.json";save_json(request,config)
        env=dict(os.environ,CARE_TRACKING_ENVELOPE_FILE=str(stage.parent/"612_round5/e1/tracking_envelope.json"))
        proc=execute_selector(binary,request,env)
    answers={}
    for line in proc.stdout.splitlines():
        if not line.startswith("offline_decision "):continue
        _,ident,status,blocker,link,x,y,z,phase,d,pred,reserve=line.split()
        answers[ident]=dict(status=status,blocker=blocker,link=link,cell=[int(i) for i in (x,y,z)] if link!="none" else None,
                            phase_s=float(phase),clearance_m=float(d) if link!="none" else None,
                            predicted_stop_clearance_m=float(pred) if link!="none" else None,
                            reserve_m=float(reserve) if link!="none" else None)
    if set(answers)!={t["id"] for t in trials}:raise ValueError("Incomplete production selector decisions")
    for tag in tags:
        stage_key="g2" if tag.startswith("c616") else "g5"
        rows=[]
        for t in trials:
            if not t["id"].startswith(tag+"_"):continue
            rows.append(dict(id=t["id"],map_ns=t["map_ns"],joint_ns=t["joint_ns"],now_ns=t["now_ns"],
                             raw_grid_sha256=Path(t["grid"]).stem,knots=len(t["knots"]),**answers[t["id"]]))
        save_json(stage/stage_key/(tag+"_full_selector_replay.json"),dict(tag=tag,source_archive_sha256=sources[tag],
            selector_source_sha256=sha(Path(__file__).resolve().parents[2]/"src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp"),
            executable_sha256=sha(binary),calibration_sha256=sha(table),g4_selection_sha256=sha(design) if stage_key=="g5" else None,
            scope="Actual certifyUnifiedPath function, current physical state, archived clock and full grid. Includes continuous swept enclosures, start monitoring and planning reserve. Other gates and future map changes are independent.",decisions=rows))
        print(tag,{s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("tags",nargs="+")
    a=p.parse_args();invoke(a.workspace.resolve(),a.stage.resolve(),a.binary.resolve(),a.tags)
