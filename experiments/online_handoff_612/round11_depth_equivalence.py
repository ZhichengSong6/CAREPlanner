"""Compare twenty frozen, physically replayed poses across actual Gazebo renderers."""
import argparse
from collections import OrderedDict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import xmlrpc.client

import numpy as np
from round11_host import ogre_receipt,save,sha,snapshot
from round11_layer_probe import (JOINTS,NAMES,Processes,REL,ROOT,STUDY,W,default_runtime,render,setup_env)


def poses(root,folder):
    path=folder/"poses.json"
    if path.exists():return json.loads(path.read_text())["poses"]
    source=[];candidates=[]
    for name in ("c620agclutter1retry1","c620agclutter2retry1","c620agclutter3","c616f2clutter1","c616f2clutter2","c616f2clutter3"):
        sources=list((root/".runtime_tmp"/name/"baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime").glob("*/run/joint_states.csv"))
        if not sources:continue
        f=sources[0];source.append(dict(tag=name,path=str(f),sha256=sha(f)))
        with f.open() as stream:
            for i,row in enumerate(csv.DictReader(stream)):
                if i%20:continue
                assert tuple(row["field.name"+str(j)] for j in range(7))==JOINTS
                candidates.append(dict(tag=name,stamp_ns=int(row["field.header.stamp"]),q=[float(row["field.position"+str(j)]) for j in range(7)]))
    data=np.array([p["q"] for p in candidates]);chosen=[0];distance=np.full(len(data),np.inf)
    while len(chosen)<20:
        distance=np.minimum(distance,np.linalg.norm(data-data[chosen[-1]],axis=1))
        chosen.append(int(np.argmax(distance)))
    if len(set(chosen))!=20:raise RuntimeError("Historical measured paths contain fewer than 20 distinct poses")
    cohort=[candidates[i] for i in chosen]
    save(path,dict(sources=source,poses=cohort,rule="Farthest Euclidean joint-space sample from every 20th actual measured joint frame, starting at the first recorded pose.",minimum_separation_rad=float(distance[chosen[-1]])))
    return cohort


def image_depth(msg):
    if msg.encoding not in ("32FC1","16UC1"):raise ValueError("Unsupported real depth encoding: "+msg.encoding)
    dtype=np.dtype((">" if msg.is_bigendian else "<")+("f4" if msg.encoding=="32FC1" else "u2"))
    pixels=np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,strides=(msg.step,dtype.itemsize))
    return pixels.astype(np.float32)*(1. if msg.encoding=="32FC1" else .001)


def pixel_metrics(a,b):
    with np.errstate(invalid="ignore"):
        va=np.isfinite(a)&(a>=.15)&(a<=.75);vb=np.isfinite(b)&(b>=.15)&(b<=.75)
    both=va&vb;union=va|vb;d=np.zeros(a.shape,dtype=np.float32)
    np.subtract(a,b,out=d,where=both);bad=(va^vb)|(both&(np.abs(d)>.001))
    return dict(valid_union=int(union.sum()),both_valid=int(both.sum()),valid_only_left=int((va&~vb).sum()),
                valid_only_right=int((~va&vb).sum()),outside_tolerance_both=int((both&bad).sum()),
                bad=int(bad.sum()),max_finite_difference_m=float(np.max(abs(d))),total=a.size),bad


class Capture:
    def __init__(self,dest):
        import rospy
        from gazebo_msgs.srv import SetModelConfiguration
        from sensor_msgs.msg import Image, JointState, PointCloud2
        from geometry_msgs.msg import Point
        from std_msgs.msg import String,Bool
        from care_confidence_map.srv import QueryConfidenceSnapshot
        self.dest=dest;self.rospy=rospy;self.lock=threading.Lock()
        self.raw={n:OrderedDict() for n in NAMES};self.sources=OrderedDict();self.filtered=OrderedDict()
        self.q=None;self.conversions=OrderedDict();self.trace_offset=0
        self.trace_file=dest/"rays.jsonl"
        rospy.init_node("round11_depth_equivalence",disable_signals=True)
        def store(buffer,key,value,limit):
            with self.lock:
                buffer[key]=value
                while len(buffer)>limit:buffer.popitem(last=False)
        self.subscriptions=[rospy.Subscriber("/"+n+"/tof/depth_raw",Image,
                    lambda m,n=n:store(self.raw[n],m.header.stamp.to_nsec(),m,16),queue_size=4,buff_size=2**23,tcp_nodelay=True) for n in NAMES]
        def joints(m):
            if tuple(m.name)==JOINTS:self.q=(m.header.stamp.to_nsec(),np.array(m.position),np.array(m.velocity))
        self.subscriptions.append(rospy.Subscriber("/care_arm/joint_states",JointState,joints,queue_size=2))
        def provenance(m):
            r=json.loads(m.data);t=int(r["fused_stamp_sec"])*10**9+int(r["fused_stamp_nsec"])
            store(self.sources,(t,r["ray_data_sha256"]),r,28)
        self.subscriptions.append(rospy.Subscriber("/care_planner/perception/tof_ray_observations/source_provenance",String,provenance,queue_size=4))
        self.subscriptions.append(rospy.Subscriber("/care_planner/perception/valid_interval_tof_rays",PointCloud2,
               lambda m:store(self.filtered,(m.header.stamp.to_nsec(),hashlib.sha256(m.data).hexdigest()),m,24),queue_size=4,buff_size=2**23))
        self.pub=rospy.Publisher("/round11/one_real_packet_for_map",PointCloud2,queue_size=1)
        srv="/care_planner/confidence_map/query_snapshot"
        rospy.wait_for_service(srv,45);self.snapshot=rospy.ServiceProxy(srv,QueryConfidenceSnapshot,persistent=True)
        rospy.wait_for_service("/gazebo/set_model_configuration",45)
        self.set_state=rospy.ServiceProxy("/gazebo/set_model_configuration",SetModelConfiguration)
        ready=threading.Event()
        self.subscriptions.append(rospy.Subscriber("/care_planner/confidence_map/initial_prior_ready",Bool,
                                 lambda m:ready.set() if m.data else None,queue_size=1))
        if not ready.wait(55):raise ValueError("Native prior did not complete")
        deadline=time.monotonic()+15
        while self.q is None or not self.pub.get_num_connections():
            if time.monotonic()>deadline:raise RuntimeError("No native mapper receiver or physical joint state")
            time.sleep(.04)
        initial=self.snapshot([],0.,.5,"",0,0);shape=tuple(initial.grid_size)
        if not all(shape):raise ValueError("Native map metadata is unavailable")
        self.bounds=dict(shape=shape,origin=[initial.map_min.x,initial.map_min.y,initial.map_min.z],
                         maximum=[initial.map_max.x,initial.map_max.y,initial.map_max.z],resolution=initial.resolution)
        ix=np.indices(shape).reshape(3,-1).T
        centres=np.minimum(self.bounds["maximum"],np.array(self.bounds["origin"])+ix*self.bounds["resolution"])
        self.points=[Point(*p) for p in centres]
        start=self.snapshot(self.points,0.,.5,"",0,0)
        if not start.valid or not all(start.inside_map):raise RuntimeError("Missing full initial native grid: "+start.reason)
        initial_provenance=np.frombuffer(bytes(start.provenance),dtype=np.uint8)
        self.bounds["initial_prior_cell_ids"]=np.flatnonzero(initial_provenance&2).tolist()
        self.bounds["initial_sensor_cell_ids"]=np.flatnonzero(initial_provenance&1).tolist()
        save(dest/"grid.json",self.bounds)

    def read_conversions(self):
        if not self.trace_file.exists():return
        with self.trace_file.open("rb") as stream:
            stream.seek(self.trace_offset)
            for line in stream:
                if not line.endswith(b"\n"):break
                row=json.loads(line);self.trace_offset+=len(line)
                if row.get("output_sha256"):
                    key=(int(row["input_stamp_ns"]),row["output_sha256"])
                    hashes=self.conversions.setdefault(key,set());hashes.add(row["input_sha256"])
                    while len(self.conversions)>96:self.conversions.popitem(last=False)

    def grab(self,item,i):
        q=np.asarray(item["q"]);instant=self.q[0]
        if abs(self.rospy.Time.now().to_nsec()-instant)>500000000:
            raise RuntimeError("Pose source and measurement node use different clocks")
        result=self.set_state("care_arm","robot_description",list(JOINTS),q.tolist())
        if not result.success:raise RuntimeError(result.status_message)
        earliest=instant+400000000;limit=time.monotonic()+30
        observation=None
        while time.monotonic()<limit and observation is None:
            if self.q is None or self.q[0]<earliest or np.max(abs(self.q[1]-q))>3e-4 or np.max(abs(self.q[2]))>1e-3:
                time.sleep(.03);continue
            self.read_conversions()
            with self.lock:
                for filtered_key in reversed(self.filtered):
                    stamp,_=filtered_key
                    if stamp<earliest:continue
                    source_keys=[(stamp,key) for key in self.conversions.get(filtered_key,()) if (stamp,key) in self.sources]
                    if len(source_keys)!=1:continue
                    src=self.sources[source_keys[0]]
                    pairs={int(row["sensor_id"]):int(row["source_stamp_sec"])*10**9+int(row["source_stamp_nsec"]) for row in src["sources"]}
                    if set(pairs)!=set(range(8)) or min(pairs.values())<earliest:continue
                    if not all(pairs[j] in self.raw[n] for j,n in enumerate(NAMES)):continue
                    observation=(stamp,self.filtered[filtered_key],src,pairs,[self.raw[n][pairs[j]] for j,n in enumerate(NAMES)])
                    break
            if observation is None:time.sleep(.02)
        if observation is None:
            with self.lock:
                rows=[dict(stamp_ns=t,sources=self.sources[t].get("sources"),has_filtered=t in self.filtered) for t in list(self.sources)[-3:]]
                save(self.dest/"missing_camera_pair.json",dict(pose=i,requested=q.tolist(),actual=self.q[1].tolist(),
                     earliest=earliest,source=rows,filtered=list(self.filtered),depth={n:list(buf) for n,buf in self.raw.items()}))
            raise RuntimeError("No common measured pose, eight depth frames and their real source-stamped mapper input; source/filtered/heads="+str((len(self.sources),len(self.filtered),[len(self.raw[n]) for n in NAMES],self.q)))
        stamp,packet,source,stamps,images=observation
        # Querying every grid centre can take longer than a camera frame. No
        # other input is connected to this map. Read its starting revision without delaying broadcast.
        before=self.snapshot([],0.,.5,"",0,0)
        self.pub.publish(packet)
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            small=self.snapshot([],0.,.5,"",0,0)
            if small.revision>before.revision:break
            time.sleep(.01)
        final=self.snapshot(self.points,0.,.5,"",0,0)
        if not final.valid:raise ValueError("Native grid query failed: "+final.reason)
        seen=np.asarray(final.last_seen_s);wrote=np.flatnonzero(np.abs(seen-stamp*1e-9)<0.5e-9)
        if not len(wrote):raise ValueError("The selected source-stamped packet produced no native map writes")
        occ=np.asarray(final.occupancy,dtype=np.float32);depth=np.asarray([image_depth(x) for x in images])
        prefix=self.dest/("pose_%02d"%i)
        np.savez_compressed(str(prefix)+".npz",depth_m=depth,written=wrote.astype(np.int32),occupied_written=wrote[occ[wrote]>.5].astype(np.int32))
        save(str(prefix)+".json",dict(pose=item,measured_q=self.q[1].tolist(),measured_dq=self.q[2].tolist(),joint_stamp_ns=self.q[0],
            packet_stamp_ns=stamp,original_ray_source=source,valid_interval_packet_sha256=hashlib.sha256(packet.data).hexdigest(),
            input_depth_stamps_ns=stamps,input_depth_sha256=[hashlib.sha256(x.data).hexdigest() for x in images],
            revisions=[before.revision,final.revision],native_writes=len(wrote),native_occupied_writes=int((occ[wrote]>.5).sum()),
            optical_frames=[x.header.frame_id for x in images],depth_shape=list(depth.shape),npz_sha256=sha(str(prefix)+".npz")))
        print("captured",i,stamp,len(wrote),flush=True)


def compare(root,left,right,supplement=False):
    base=root/REL/"equivalence"
    if supplement:base=base/"wrist_supplement"
    npose=len(json.loads((base/"poses.json").read_text())["poses"])
    tag=left+"_versus_"+right;out=base/tag;out.mkdir(exist_ok=True)
    pixels=[];grids=[];all_union=set();all_diff=set();native_cell_rows=[]
    shape=json.loads((base/left/"grid.json").read_text())
    peer=json.loads((base/right/"grid.json").read_text())
    if any(shape[k]!=peer[k] for k in ("shape","origin","resolution","maximum","initial_prior_cell_ids")):
        raise ValueError("The physical raster or native prior differs between acquisitions")
    with gzip.open(out/"pixel_disagreements.csv.gz","wt",newline="") as fp:
        writer=csv.writer(fp);writer.writerow(["pose","head","row","column","reference_depth_m","other_depth_m"])
        for i in range(npose):
            path=Path("pose_%02d.npz"%i)
            with np.load(base/left/path) as a,np.load(base/right/path) as b:
                left_depth=a["depth_m"];right_depth=b["depth_m"]
                for h,head in enumerate(NAMES):
                    l=left_depth[h];r=right_depth[h];summary,mask=pixel_metrics(l,r)
                    pixels.append(dict(pose=i,head=head,**summary))
                    for y,x in zip(*np.nonzero(mask)):writer.writerow([i,head,y,x,l[y,x],r[y,x]])
                a_w=set(a["written"].tolist());b_w=set(b["written"].tolist())
                ao=set(a["occupied_written"].tolist());bo=set(b["occupied_written"].tolist())
                changed=(a_w^b_w)|(ao^bo);union=a_w|b_w
                grids.append(dict(pose=i,left=len(a_w),right=len(b_w),union=len(union),different=len(changed),
                    only_left=sorted(a_w-b_w),only_right=sorted(b_w-a_w),occupied_disagreements=sorted(ao^bo)))
                for cell in sorted(changed):
                    index=[int(v) for v in np.unravel_index(cell,shape["shape"])]
                    xyz=(np.asarray(shape["origin"])+np.asarray(index)*shape["resolution"]).tolist()
                    native_cell_rows.append([i,cell,*index,*xyz,cell in a_w,cell in b_w,cell in ao,cell in bo])
                all_union.update(union);all_diff.update(changed)
    with (out/"native_grid_disagreements.csv").open("w",newline="") as fp:
        writer=csv.writer(fp);writer.writerow(["pose","flat","ix","iy","iz","x","y","z","left_written","right_written","left_occupied","right_occupied"])
        writer.writerows(native_cell_rows)
    den=sum(x["valid_union"] for x in pixels);bad=sum(x["bad"] for x in pixels);gd=sum(x["union"] for x in grids);gn=sum(x["different"] for x in grids)
    total=dict(poses=npose,heads=8,left=left,right=right,depth_valid_union=den,depth_bad=bad,depth_fraction_within_1mm=(den-bad)/den,
       grid_pose_union=gd,grid_pose_differences=gn,grid_difference_fraction=gn/gd,
       max_per_pose_grid_difference=max(x["different"]/x["union"] for x in grids),any_affected_cell_ids=sorted(all_diff),
       distinct_cells_written=len(all_union),pixel_pose_heads=pixels,grid_pose_disagreements=grids,
       pose_head_bad=[{"pose":v["pose"],"head":v["head"]} for v in pixels if v["valid_union"] and v["bad"]>0.001*v["valid_union"]],
       pose_head_no_valid=[{"pose":v["pose"],"head":v["head"]} for v in pixels if not v["valid_union"]],
       pose_grid_bad=[v["pose"] for v in grids if v["different"]>.001*v["union"]],
       qualified_aggregate=(bad/den<=.001 and gn/gd<=.001))
    save(out/"comparison.json",total);print(tag,"aggregate",total["depth_fraction_within_1mm"],total["grid_difference_fraction"],flush=True)
    return total


def acquire(root,rt,mode,rgb,port,supplement=False):
    out=root/REL/"equivalence"
    if supplement:
        out=out/"wrist_supplement"
        if not (out/"poses.json").exists():raise RuntimeError("Freeze supplementary real poses before acquisition")
    selected=poses(root,out);dest=out/(mode+("_rgb" if rgb else "_depth"))
    if (dest/"complete.json").exists():return
    dest.mkdir(parents=True,exist_ok=True)
    env=setup_env(rt,dest,mode,port);pre=snapshot(dest/"before.json",env,mode)
    if pre["competing_simulators"]:raise RuntimeError("Another simulation occupies the host")
    ogre=Path.home()/".gazebo/ogre.log";prior=ogre.stat().st_mtime_ns if ogre.exists() else 0
    urdf=rt/"src/arm_description/urdf/Arm.urdf";robot=dest/"spawn.urdf";robot.write_bytes(render(urdf.read_bytes(),enable_rgb=rgb))
    config=root/STUDY/"graduated_initial_prior_100mm_map.yaml";label="ray_observation_topic: /care_planner/perception/valid_interval_tof_rays"
    yaml=config.read_text()
    if yaml.count(label)!=1:raise ValueError("Ambiguous original ray transport")
    target=dest/"map.yaml";target.write_text(yaml.replace(label,"ray_observation_topic: /round11/one_real_packet_for_map"))
    world=root/STUDY/"baseline/fixed/scenes/height_clutter.world"
    if any(dest.glob("pose_*.npz")):raise RuntimeError("Incomplete earlier capture must be separately archived")
    save(dest/"inputs.json",dict(poses_sha256=sha(out/"poses.json"),source_urdf_sha256=sha(urdf),spawn_urdf_sha256=sha(robot),
         rgb=rgb,depth_heads=8,world_sha256=sha(world),renderer=mode,source_map_config_sha256=sha(config),map_config_sha256=sha(target),
         map_change="Only the observed-packet transport name changes. The gate publishes one selected genuine, validated packet per pose."))
    mgr=Processes(dest,env,rt)
    try:
        mgr.add("core",["roscore","-p",str(port)])
        for _ in range(150):
            try:
                if xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/round11_probe")[0]==1:break
            except OSError:pass
            time.sleep(.08)
        else:raise RuntimeError("ROS master did not start")
        master=xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"])
        if master.setParam("/round11_acquisition","/use_sim_time",True)[0]!=1:
            raise RuntimeError("Cannot establish simulation clock before creating evidence subscribers")
        mgr.add("world",["roslaunch","arm_description","gazebo_velocity_control.launch","gazebo_gui:=false","use_rviz:=false",
                      "use_command_watchdog:=true","apply_initial_joint_overrides:=false","robot_urdf:="+str(robot),"world_file:="+str(world)])
        mgr.add("fusion",["roslaunch","care_confidence_map","tof_fusion_self_filter.launch"])
        mgr.add("map",["roslaunch","care_confidence_map","confidence_map.launch","config_file:="+str(target),"body_prior_geometry_backend:=primitive"])
        mgr.add("adapter",["/usr/bin/python3","-B",str(rt/"scripts/valid_ray_node.py"),
                           "_trace:="+str(dest/"rays.jsonl"),"/care_planner/perception/task_tof_ray_observations:=/care_planner/perception/tof_ray_observations"])
        capture=mgr.add("capture",[sys.executable,"-B",str(Path(__file__).resolve()),"capture",str(dest),str(out/"poses.json")])
        if capture.wait()!=0:raise RuntimeError("See "+str(dest/"capture.log"))
        ctx=ogre_receipt(dest/"ogre.json",prior,mode,True)
        if not ctx["mode_matches"]:raise RuntimeError("Actual OGRE context differs")
        accepted={}
        for line in (dest/"rays.jsonl").read_text().splitlines():
            row=json.loads(line)
            if row.get("output_sha256"):accepted[(row["input_stamp_ns"],row["input_sha256"],row["output_sha256"])]=row
        evidence=[]
        for i in range(len(selected)):
            row=json.loads((dest/("pose_%02d.json"%i)).read_text());receipt=accepted[(row["packet_stamp_ns"],row["original_ray_source"]["ray_data_sha256"],row["valid_interval_packet_sha256"])]
            if (row["valid_interval_packet_sha256"]!=receipt["output_sha256"] or
                row["original_ray_source"]["ray_data_sha256"]!=receipt["input_sha256"]):raise ValueError("Lost actual source-to-native ray identity")
            evidence.append(dict(pose=i,stamp_ns=row["packet_stamp_ns"],source_sha256=receipt["input_sha256"],
                                 applied_sha256=receipt["output_sha256"],npz_sha256=row["npz_sha256"]))
        save(dest/"complete.json",dict(poses=len(selected),heads=8,renderer=ctx["renderer"],observations=evidence))
    finally:
        mgr.close();save(dest/"cleanup.json",dict(children={name:p.returncode for name,p in mgr.children},wall_ns=time.time_ns()))


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="capture":
        cap=Capture(Path(sys.argv[2]))
        for idx,item in enumerate(json.loads(Path(sys.argv[3]).read_text())["poses"]):cap.grab(item,idx)
        sys.exit()
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,default=ROOT)
    p.add_argument("--mode",choices=["hardware","software"]);p.add_argument("--rgb",action="store_true")
    p.add_argument("--port",type=int,default=12965);p.add_argument("--compare",nargs=2);p.add_argument("--poses-only",action="store_true")
    p.add_argument("--wrist-supplement",action="store_true",help="Use separately frozen wider wrist-visible measured poses")
    a=p.parse_args();root=a.workspace.resolve()
    if a.poses_only:poses(root,root/REL/"equivalence")
    elif a.compare:compare(root,*a.compare,supplement=a.wrist_supplement)
    else:acquire(root,default_runtime(root),a.mode,a.rgb,a.port,a.wrist_supplement)
