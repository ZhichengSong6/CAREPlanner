"""Bind a rolling NORMAL reference to a live frontier and a source-proven map change."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from task_deadlines import task_now

import numpy as np

from local_chain_rays import RawRayJoin, raw_cloud, ray_counts, cell_key, cell_center, ORIGIN, CELL


def save_search_input(directory,token,grid,q,cell,result):
    directory.mkdir(parents=True,exist_ok=True)
    dest=directory/(token+".npz")
    meta=dict(token=token,cell=list(cell),stamp_ns=grid["stamp_ns"],origin=list(grid["origin"]),
              resolution=grid["resolution"],frame=grid["frame"],result=result)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,state=grid["state"],joint_positions=q,metadata=json.dumps(meta))
    dest.with_suffix(".tmp").replace(dest)



def read_oracle_step(path, expected):
    contents = Path(path).read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError("G4 viewpoint artifact hash differs")
    record = json.loads(contents)
    q = np.asarray(record["q1_star"], dtype=float)
    selected = record["suggested_cell"]
    cell = tuple(selected["index"])
    sources = selected["predicted_source_rays"]
    if (not record.get("offline_endpoint_reached") or q.shape != (7,) or not np.isfinite(q).all()
            or len(cell) != 3 or any(type(i) is not int or i < 0 for i in cell)
            or not np.allclose(selected["center_m"], cell_center(cell), atol=1e-10, rtol=0)
            or not sources or not .05 <= sources[0]["finite_depth_m"] <= 1.5):
        raise ValueError("Incomplete G4 reachable viewpoint or optical witness")
    return dict(cell=cell, center=selected["center_m"], q=q.tolist(),
                sha=expected, sensor=int(sources[0]["head"]), experiment=record.get("experiment"),
                speed=float(record.get("certified_joint_speed",.1)))


def stationary_oracle_start(state, now_ns):
    if state is None or len(state) != 3 or state[1] is None:
        return False
    velocity = np.asarray(state[1], dtype=float)
    return bool(velocity.shape == (7,) and np.isfinite(velocity).all()
                and np.max(np.abs(velocity)) <= .01 and 0 <= now_ns - round(state[2]*1e9) <= 50000000)


def read_grid(message):
    fields={f.name:f for f in message.fields}
    nz=fields["state"].count
    if (message.header.frame_id!="base_link" or message.is_bigendian or nz<1 or
            fields["state"].offset!=32 or message.point_step!=32+nz or
            message.row_step!=message.width*message.point_step or
            len(message.data)!=message.height*message.row_step):
        raise ValueError("invalid native tracking map")
    first=np.frombuffer(message.data,dtype="<f8",count=4)
    if not np.allclose(first,np.r_[ORIGIN,CELL],atol=1e-10,rtol=0):
        raise ValueError("native map differs from raw ToF lattice")
    state=np.ndarray((message.height,message.width,nz),dtype=np.uint8,buffer=message.data,
                     offset=32,strides=(message.row_step,message.point_step,1)).copy()
    return dict(origin=first[:3].copy(),resolution=float(first[3]),state=state,
                stamp_ns=message.header.stamp.to_nsec(),frame="base_link")


def frontier_cell(history,tried,snapshot,start,goal,ee,requested=None):
    segment=goal-start
    candidates=set().union(*history) - tried if history else set()
    ranked=[]
    for key in sorted(candidates):
        if requested is not None and key!=requested:
            continue
        if any(i<0 or i>=n for i,n in zip(key,snapshot["state"].shape)) or snapshot["state"][key]!=0:
            continue
        point=cell_center(key)
        along=np.clip(np.dot(point-start,segment)/max(np.dot(segment,segment),1e-15),0.,1.)
        # Same two-cell corridor and cell-intersection allowance as the O3 ROI.
        if np.linalg.norm(point-(start+along*segment))<=2*CELL+np.sqrt(3)*CELL/2:
            ranked.append((float(np.linalg.norm(point-ee)),key))
    return min(ranked)[1] if ranked else None


def match_update(event, raw, filtered, ready_sources, cell):
    """Join the native map-write row to its original sensor packet."""
    if event["filtered_sha"]!=filtered[0] or raw[0] not in ready_sources:
        return None
    ri=int(event["row"]);sid=int(event["sensor"]);ts=int(event["source_ns"])
    if ri<0 or ri>=len(filtered[1]):return None
    row=filtered[1][ri]
    if int(row["sensor_id"])!=sid or int(row["source_stamp_sec"])*10**9+int(row["source_stamp_nsec"])!=ts:
        return None
    records=raw[1]
    no_return = "evidence_kind" in filtered[1].dtype.names and int(row["evidence_kind"]) == 2
    if no_return and (event["state"] != "free" or row["hit"] != 0):
        return None
    same=(records["sensor_id"]==sid)&(records["hit"]==int(not no_return))&(records["source_stamp_sec"]==row["source_stamp_sec"])&(records["source_stamp_nsec"]==row["source_stamp_nsec"])
    if no_return:
        ids = np.flatnonzero(same)
        start = np.column_stack([records["origin_"+k][ids] for k in "xyz"]).astype(float)
        tip = np.column_stack([records[k][ids] for k in "xyz"]).astype(float)
        path = tip - start
        length = np.linalg.norm(path, axis=1)
        selected = length > 0.
        clipped = tip[selected] - path[selected] / length[selected, None] * .025
        matches = np.all(clipped.astype(np.float32) == [row[k] for k in "xyz"], axis=1)
        original = ids[selected][matches]
        if len(original) != 1:
            return None
        i = int(original[0])
        return dict(raw_sha=raw[0], filtered_sha=filtered[0], raw_row=i, filtered_row=ri,
                    source_ns=ts, fused_ns=int(event["fused_ns"]), sensor=sid,
                    map_ns=int(event["map_ns"]), map_revision=int(event["revision"]),
                    map_instance=event["instance"], state="free", ray_kind="no_return_free",
                    origin=[float(row["origin_"+k]) for k in "xyz"],
                    endpoint=[float(row[k]) for k in "xyz"])
    for axis in "xyz": same &= records[axis]==row[axis]
    kind="source_hits" if event["state"]=="occupied" else "free_traversals"
    for i in np.flatnonzero(same):
        if ray_counts(records[i:i+1],sid,cell)[kind]:
            return dict(raw_sha=raw[0],filtered_sha=filtered[0],raw_row=int(i),filtered_row=ri,
                        source_ns=ts,fused_ns=int(event["fused_ns"]),sensor=sid,
                        map_ns=int(event["map_ns"]),map_revision=int(event["revision"]),
                        map_instance=event["instance"],state=event["state"],
                        ray_kind="terminal" if kind=="source_hits" else "traversal",
                        origin=[float(records["origin_"+k][i]) for k in "xyz"],
                        endpoint=[float(records[k][i]) for k in "xyz"])
    return None


def remember(mapping,key,value,limit=32):
    mapping[key]=value
    mapping.move_to_end(key)
    while len(mapping)>limit:mapping.popitem(last=False)


class ViewpointRuntime:
    def __init__(self,node):
        import rospy
        import tf2_ros
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String
        from viewpoint_search import ViewpointSearch
        self.node=node
        self.lock=threading.RLock()
        self.trace=Path(node.output_root)/"viewpoint_goal.jsonl"
        self.input_writer=None
        if os.getenv("CARE_VIEWPOINT_REPLAY_INPUTS")=="true":
            self.input_writer=ThreadPoolExecutor(max_workers=1)
            rospy.on_shutdown(self.input_writer.shutdown)
        self.trace_lock=threading.Lock()
        self.history=OrderedDict();self.sources={}
        self.token=None;self.cells=set();self.epoch=None
        self.grid=None;self.start=None;self.goal=None;self.active=None
        self.tried=set();self.last_id=0;self.scan_key=None;self.last_bundle=None
        value=os.getenv("CARE_VIEWPOINT_TARGET_CELL")
        self.requested=tuple(map(int,value.split(","))) if value else None
        self.raw_frames=OrderedDict();self.filtered=OrderedDict();self.ready=OrderedDict()
        self.raw=RawRayJoin(self)
        self.tf=tf2_ros.Buffer(cache_time=rospy.Duration(3))
        self.listener=tf2_ros.TransformListener(self.tf)
        self.oracle = None
        self.oracle_finished = False
        self.oracle_wait_start = None
        self.oracle_ready_start = os.getenv("CARE_ORACLE_READY_START") == "true"
        self.oracle_reference_epoch = None
        self.oracle_first_exposure_ns = None
        self.finish_certified_path = os.getenv("CARE_J1_FINISH_CERTIFIED_PATH") == "true"
        self.fixed_handoff_diagnostic = os.getenv("CARE_FIXED_HANDOFF_DIAGNOSTIC") == "true"
        if self.fixed_handoff_diagnostic and not (self.finish_certified_path and os.getenv("CARE_J1_REGISTERED_PROFILE_SHA256")):
            raise ValueError("The fixed handoff diagnostic requires a registered certified path")
        if self.finish_certified_path and any(os.getenv(k) != "true" for k in (
                "CARE_ORACLE_STEP", "CARE_CERTIFIED_PATH_EXEC", "CARE_CERTIFIED_SPEED_PROFILE", "CARE_UNIFIED_MARGIN")):
            raise ValueError("J1 requires the directed certified path and unified safety checks")
        if os.getenv("CARE_ORACLE_STEP") == "true":
            if os.getenv("CARE_UNIFIED_MARGIN") != "true":
                raise ValueError("The directed G4 step requires G2 auditing")
            self.oracle = read_oracle_step(os.environ["CARE_ORACLE_STEP_FILE"], os.environ["CARE_ORACLE_STEP_SHA256"])
            self.searcher = None
        else:
            self.searcher=ViewpointSearch.from_node(node,os.environ["CARE_TRACKING_ENVELOPE_FILE"])
        self.request=rospy.Publisher("/care_planner/viewpoint/request",String,queue_size=8)
        self.subs=[
            rospy.Subscriber("/care_planner/confidence_map/tracking_evidence",PointCloud2,self.map_cb,queue_size=1,buff_size=2**21),
            rospy.Subscriber("/care_planner/ee_target_pose",PoseStamped,self.goal_cb,queue_size=1),
            rospy.Subscriber("/care_planner/viewpoint/frontiers",String,self.frontiers_cb,queue_size=1),
            rospy.Subscriber("/care_planner/local_planner/summary",String,self.plan_cb,queue_size=8),
            rospy.Subscriber("/care_planner/viewpoint/event",String,self.event_cb,queue_size=32),
            rospy.Subscriber("/care_planner/viewpoint/map_update",String,self.update_cb,queue_size=16),
            rospy.Subscriber("/care_planner/perception/task_tof_ray_observations",PointCloud2,self.raw_cb,queue_size=8,buff_size=2**23),
            rospy.Subscriber("/care_planner/perception/valid_interval_tof_rays",PointCloud2,self.filtered_cb,queue_size=8,buff_size=2**23),
            rospy.Subscriber("/care_planner/perception/tof_ray_observations/source_provenance",String,self.provenance_cb,queue_size=32)]
        self.timer=rospy.Timer(rospy.Duration(.04),self.tick)
        if self.finish_certified_path:
            self.subs.append(rospy.Subscriber("/care_planner/certified_path/events",String,self.certified_event_cb,queue_size=32))
        self.log("configured",oracle_step=self.oracle,directed_cell=self.oracle["cell"] if self.oracle else self.requested,history_plans=8,
                 gpu=getattr(self.searcher,"receipt",{"device":str(self.node.device)}))

    def log(self,event,**data):
        import rospy
        with self.trace_lock,self.trace.open("a") as f:
            f.write(json.dumps(dict(event=event,ros_ns=rospy.Time.now().to_nsec(),wall=time.monotonic(),**data),
                               default=lambda value:value.item() if isinstance(value,np.generic) else value.tolist())+"\n")

    def map_cb(self,msg):
        grid=read_grid(msg)
        with self.lock:self.grid=grid

    def goal_cb(self,msg):
        if msg.header.frame_id.lstrip("/")=="base_link":
            p=msg.pose.position
            with self.lock:self.goal=np.array([p.x,p.y,p.z])

    def plan_cb(self,msg):
        f=dict(x.split("=",1) for x in msg.data.split() if "=" in x)
        if f.get("mode_epoch","").isdigit():
            with self.lock:
                epoch=int(f["mode_epoch"])
                if epoch!=self.epoch:self.tried.clear()
                self.epoch=epoch
                if self.oracle and self.oracle_ready_start:
                    if f.get("normal_reference_refresh_pending") == "1":
                        self.oracle_reference_epoch = None
                    elif (f.get("event") in ("cdf_query_armed", "plan_started")
                          and f.get("normal_reference_refresh_pending") == "0"
                          and int(f.get("normal_reference_refresh_count", "0")) > 0
                          and int(f.get("plan_seq", "0")) > 0):
                        self.oracle_reference_epoch = epoch

    def provenance_cb(self, msg):
        self.raw.provenance(msg)
        if not self.oracle or not self.oracle_ready_start or self.oracle_first_exposure_ns is not None:
            return
        try:
            packet = json.loads(msg.data)
            heads = {int(s["sensor_id"]) for s in packet["sources"]
                     if int(s["ray_count"]) > 0 and
                     (s["source_stamp_sec"], s["source_stamp_nsec"]) ==
                     (s["tf_request_stamp_sec"], s["tf_request_stamp_nsec"])}
            stamp = int(packet["fused_stamp_sec"])*10**9 + int(packet["fused_stamp_nsec"])
        except (KeyError, TypeError, ValueError):
            return
        if heads == set(range(8)) and stamp > 0 and packet.get("base_frame") == "base_link":
            with self.lock:
                if self.oracle_first_exposure_ns is None:
                    self.oracle_first_exposure_ns = stamp

    def frontiers_cb(self,msg):
        history=OrderedDict();sources={}
        for entry in json.loads(msg.data):
            stamp=int(entry["stamp"])
            history[stamp]=set()
            for name in ("vbc","soft_gcdf"):
                for item in entry[name]:
                    cell=tuple(item);history[stamp].add(cell)
                    sources.setdefault((stamp,cell),[]).append(name)
        with self.lock:
            self.history=history;self.sources=sources
            self.last_bundle=next(reversed(history),None)

    def publication(self,ob,target):
        # R1 remains an independent consumer of the same scene.
        with self.lock:
            self.token=target.get("observation_token");self.cells={cell_key(p) for p in ob["points"]}

    def ee(self):
        import rospy
        try:
            v=self.tf.lookup_transform("base_link","EE_link",rospy.Time(0)).transform.translation
            return np.array([v.x,v.y,v.z])
        except Exception:
            return None

    def end(self,s,reason):
        self.request.publish(json.dumps(dict(action="end",id=s["id"],token=s["token"],reason=reason)))
        self.log("end_requested",id=s["id"],reason=reason)
        s["ended"]=True

    def certified_event_cb(self,msg):
        f=json.loads(msg.data)
        with self.lock:
            s=self.active
            if not s or not s.get("finish_registered") or s["ended"] or f.get("token")!=s["token"]:
                return
            if f.get("event")=="committed" and f.get("segment")==0 and f.get("execution_ns",0)>0:
                s["certified_path_id"]=f["path_id"]

    def check_latched_map(self,s,now_ns):
        proof=s.get("first_path_observation")
        if proof is None:
            return False
        if (self.grid is None or not 0<=now_ns-self.grid["stamp_ns"]<=100000000 or
                self.grid["stamp_ns"]>=proof["map_ns"] and self.grid["state"][s["cell"]]==0):
            self.end(s,"certified_path_invalidated")
        return True

    def offer_oracle_locked(self, now_ns, wall):
        if self.oracle_finished or self.goal is None or self.epoch is None or self.grid is None:
            return
        if self.oracle_wait_start is None:
            self.oracle_wait_start = wall
        spec = self.oracle
        cell = spec["cell"]
        source = self.grid["stamp_ns"]
        if not 0 <= now_ns - source <= 100000000 or self.request.get_num_connections() == 0:
            return
        target_state = int(self.grid["state"][cell])
        if target_state != 0 and not (getattr(self,"fixed_handoff_diagnostic",False) and target_state == 1):
            self.log("directed_step_unavailable", reason="target_already_known", cell=cell, map_ns=source)
            self.oracle_finished = True
            return
        if wall-self.oracle_wait_start > 8.:
            self.log("directed_step_unavailable", reason="start_not_admitted_within_8s", cell=cell)
            self.oracle_finished = True
            return
        if self.oracle_ready_start:
            # The paired G4 experiment starts after the eight-head exposure at q0.
            # Bootstrap alone marks only free cells. In this scene a mapped
            # occupied return proves that a real exposure reached the map writer.
            if (self.oracle_reference_epoch != self.epoch or self.oracle_first_exposure_ns is None
                    or source < self.oracle_first_exposure_ns or not np.any(self.grid["state"] == 2)):
                return
        actual = getattr(self.node, "_activation_measured_state", None)
        if not stationary_oracle_start(actual, now_ns):
            return
        ident = max(now_ns, self.last_id+1)
        self.last_id = ident
        token = f"care_viewpoint_v1_{self.epoch}_{source}_{ident}"
        self.active = dict(id=ident, token=token, cell=cell, sensor=None, start_ns=ident,
                           wall=wall, accepted=False, updates=[], ended=False, proven=set(), counts={})
        request = dict(action="offer", id=ident, token=token, epoch=self.epoch, q=spec["q"],
                       center=spec["center"], cell=list(cell), frontier_stamp_ns=source,
                       oracle_sha=spec["sha"], oracle_map_state="free" if target_state else "unknown")
        if os.getenv("CARE_CERTIFIED_PATH_EXEC")=="true" and (self.oracle.get("experiment")=="target_sequence" or os.getenv("CARE_CERTIFIED_SPEED_PROFILE")=="true"):
            request["experiment"]="target_sequence"
            request["certified_joint_speed"]=self.oracle["speed"]
            if getattr(self,"finish_certified_path",False):
                self.active["finish_registered"]=True
                request["finish_registered_path"]=True
        self.request.publish(json.dumps(request))
        self.log("offered", **request, measured_q=actual[0], measured_dq=actual[1],
                 measured_stamp_ns=round(actual[2]*1e9), source_known_count=int((self.grid["state"]!=0).sum()),
                 reference_ready_epoch=self.oracle_reference_epoch, first_exposure_ns=self.oracle_first_exposure_ns)

    def tick(self,_):
        import rospy
        ee=self.ee()
        if ee is None:return
        with self.lock:
            if self.start is None:self.start=ee.copy()
            if self.active:
                self.resolve()
                if (self.active and self.active["accepted"] and not self.active["ended"] and
                        not getattr(self,"fixed_handoff_diagnostic",False) and
                        not (self.active.get("first_path_observation") and self.check_latched_map(self.active,rospy.Time.now().to_nsec())) and
                        self.grid is not None and self.grid["state"][self.active["cell"]]!=0):
                    # The map writer and original packet may be delivered in
                    # either order. Leave a single ROS delivery interval to join
                    # their receipts, then retire the reference even if unproven.
                    first=self.active.setdefault("known_wall",task_now())
                    if task_now()-first>=.10:
                        self.end(self.active,"map_known_without_provenance")
                if (self.oracle and self.active and not self.active["accepted"]
                        and task_now()-self.active["wall"]>.5):
                    self.log("offer_unacknowledged",id=self.active["id"])
                    self.active=None
                    return
                if self.active and task_now()-self.active["wall"]>(21. if self.oracle and (self.oracle.get("experiment")=="target_sequence" or os.getenv("CARE_CERTIFIED_SPEED_PROFILE")=="true") and os.getenv("CARE_CERTIFIED_PATH_EXEC")=="true" else 9.):
                    self.log("offer_expired",id=self.active["id"],accepted=self.active["accepted"])
                    self.active=None
                return
            if self.oracle:
                self.offer_oracle_locked(rospy.Time.now().to_nsec(), task_now())
                return
            state=getattr(self.node,"_trace_measured",None)
            if state is None or self.grid is None or self.goal is None or self.epoch is None:return
            now=rospy.Time.now()
            if not (0<=now.to_sec()-state[1]<=.15 and 0<=now.to_nsec()-self.grid["stamp_ns"]<=100000000):return
            grid=self.grid;parent=self.token;epoch=self.epoch
            cells=frontier_cell(list(self.history.values()),self.tried,grid,self.start,self.goal,ee,self.requested)
            scan=(self.last_bundle,epoch,parent,cells)
            if scan!=self.scan_key:
                self.scan_key=scan
                self.log("frontier_scan",epoch=epoch,parent_r1_token=parent,source_plan=self.last_bundle,
                         goal=self.goal.tolist(),start=self.start.tolist(),ee=ee.tolist(),
                         recent_cells=sorted(set().union(*self.history.values())) if self.history else [],
                         obligation_cells=sorted(self.cells),already_tried=sorted(self.tried),
                         selected=cells,requested=self.requested,map_ns=grid["stamp_ns"])
            if cells is None:return
            source=next(stamp for stamp in reversed(self.history) if cells in self.history[stamp])
            kinds=self.sources[(source,cells)]
            ident=max(now.to_nsec(),self.last_id+1);self.last_id=ident
            token=f"care_viewpoint_v1_{epoch}_{source}_{ident}"
            self.tried.add(cells)
            q=state[0].copy()
        answer=self.searcher.search(grid,q,cells,deadline_monotonic=time.monotonic()+.300)
        if self.searcher.stationary_contract:
            answer["stationary_contract"]=self.searcher.stationary_contract
        if self.input_writer is not None:
            receipt=self.input_writer.submit(save_search_input,self.trace.parent/"viewpoint_search_inputs",token,
                                             grid,q,cells,answer)
            receipt.add_done_callback(lambda f: rospy.logerr("Viewpoint input recording failed: %s",f.exception())
                                      if f.exception() else None)
        self.log("search",token=token,epoch=epoch,cell=cells,frontier_stamp_ns=source,source_kind=kinds,
                 parent_r1_token=parent,map_ns=grid["stamp_ns"],result=answer)
        if answer["status"]!="found":return
        with self.lock:
            if self.epoch!=epoch or cells not in self.history.get(source,()) or self.grid["state"][cells]!=0:
                self.log("search_retired",token=token,cell=cells,reason="source_epoch_or_cell_changed")
                return
            s=dict(id=ident,token=token,cell=cells,sensor=int(answer["sensor_id"]),start_ns=ident,
                   wall=task_now(),accepted=False,updates=[],ended=False,proven=set(),counts={})
            self.active=s
            request=dict(action="offer",id=ident,token=token,epoch=epoch,q=answer["q_view"],center=cell_center(cells).tolist(),frontier_stamp_ns=source)
            self.request.publish(json.dumps(request));self.log("offered",**request,cell=cells)

    def event_cb(self,msg):
        f=dict(x.split("=",1) for x in msg.data.split() if "=" in x)
        with self.lock:
            s=self.active
            if not s or str(s["id"])!=f.get("id"):return
            if s.get("finish_registered") and f.get("observation_token")!=s["token"]:return
            self.log("native",id=s["id"],receipt=f,counts=s["counts"])
            if f["event"] in ("started","request_normal"):
                if not s["accepted"]:s["start_ns"]=int(f["ros_ns"])
                s["accepted"]=True
                if self.oracle:
                    self.oracle_finished = True
            elif f["event"]!="at_view":
                self.resolve()
                self.active=None

    def update_cb(self,msg):
        f=dict(x.split("=",1) for x in msg.data.split() if "=" in x)
        with self.lock:
            s=self.active
            if s and str(s["id"])==f["id"]:
                s["updates"].append(f);self.log("map_update",id=s["id"],receipt=f);self.resolve()

    def ray_interest(self):
        with self.lock:
            s=self.active
            if s and not s["ended"]:return (s["start_ns"],s["sensor"],s["cell"],s["id"])
    def source_problem(self,reason):self.log("raw_invalid",reason=reason)

    def measured_rays(self,owner,sid,source_ns,packet,counts,witness=None):
        with self.lock:
            s=self.active
            if not s or s["id"]!=owner:return
            key=(packet[0],sid,source_ns)
            if key in s["proven"]:return
            s["proven"].add(key)
            remember(self.ready,key,packet[1],512)
            for name,n in counts.items():s["counts"][name]=s["counts"].get(name,0)+n
            self.resolve()

    def raw_cb(self,msg):
        if not self.ray_interest():return
        group=raw_cloud(msg);stamp=msg.header.stamp.to_nsec()
        with self.lock:remember(self.raw_frames,stamp,(hashlib.sha256(msg.data).hexdigest(),group))
        self.raw.cloud(msg)

    def filtered_cb(self,msg):
        if not self.ray_interest():return
        with self.lock:
            remember(self.filtered,msg.header.stamp.to_nsec(),(hashlib.sha256(msg.data).hexdigest(),raw_cloud(msg)))
            self.resolve()

    def resolve(self):
        s=self.active
        if not s or s["ended"] or not s["accepted"] or s.get("first_path_observation"):return
        for f in s["updates"]:
            stamp=int(f["fused_ns"]);source=int(f["source_ns"]);sid=int(f["sensor"])
            if not s["start_ns"]<=source<=stamp<=int(f["map_ns"]):continue
            if int(f["flat"])!=np.ravel_multi_index(s["cell"],self.grid["state"].shape):continue
            if stamp not in self.raw_frames or stamp not in self.filtered:continue
            sha=self.ready.get((stamp,sid,source))
            proof=match_update(f,self.raw_frames[stamp],self.filtered[stamp],{sha},s["cell"])
            if proof:
                self.log("observed",id=s["id"],token=s["token"],cell=s["cell"],counts=s["counts"],evidence=proof)
                if s.get("finish_registered") and s.get("certified_path_id"):
                    s["first_path_observation"]=proof
                    self.log("first_observation_retained",id=s["id"],token=s["token"],
                             path_id=s["certified_path_id"],fused_ns=proof["fused_ns"],map_ns=proof["map_ns"])
                    return
                self.end(s,"observed");return
