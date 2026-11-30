"""Replay identical archived finite packets into both native mapper binaries."""

import argparse
import hashlib
import os
from pathlib import Path
import time
import xmlrpc.client

import yaml

from round11_host import save, sha
from round11_layer_probe import Processes, STUDY, default_runtime, setup_env
from round12_sensor_preflight import wait_for


def replay(workspace, out, bag_path, old, new, limit):
    rt = default_runtime(workspace)
    port = 13281
    env = setup_env(rt,out,"hardware",port)
    env.update(CARE_NO_RETURN_FREE="false",CARE_TRACKING_SAFETY_MARGIN="true",
               CARE_SIM_CLOCK_DEADLINES="true",CARE_ANALYTIC_GROUND_APPLY="false")
    os.environ.update(env)
    save(out/"inputs.json",dict(bag=str(bag_path),old_sha256=sha(old),new_sha256=sha(new)))
    mgr=Processes(out,env,rt)
    try:
        mgr.add("core",["roscore","-p",str(port)])
        def online():
            try: return xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/map_replay")[0]==1
            except OSError: return False
        wait_for(online,15,"Missing replay ROS master")
        import rospy
        import rosbag
        import tf2_ros
        from geometry_msgs.msg import TransformStamped
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import PointCloud2
        rospy.init_node("care_round12_native_replay",disable_signals=True)
        rospy.set_param("/use_sim_time",True)
        config=yaml.safe_load((workspace/STUDY/"graduated_initial_prior_100mm_map.yaml").read_text())
        config["confidence_map"]["ray_observation_topic"]="/replay/validated"
        file=rt/"src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        config["current_body_prior"].update(geometry_backend="primitive",primitive_urdf_file=str(file))
        # The validated input packets already use base_link. Publish static
        # transforms only to keep FOV visualisation from waiting on a paused clock.
        from round11_layer_probe import NAMES
        broadcaster = tf2_ros.StaticTransformBroadcaster()
        tfs = []
        for frame in NAMES:
            item = TransformStamped()
            item.header.frame_id = "base_link"
            item.child_frame_id = frame + "_tof_link"
            item.transform.rotation.w = 1.
            tfs.append(item)
        broadcaster.sendTransform(tfs)
        pubs=["/care_planner/confidence_map/points","/care_planner/confidence_map/tracking_evidence",
              "/care_planner/confidence_map/query","/care_planner/confidence_map/query_snapshot",
              "/care_planner/confidence_map/refresh_body_prior","/care_planner/confidence_map/deactivate_body_prior"]
        states = {mode: {} for mode in ("old","new")}
        subscribers = []
        for mode,binary in (("old",old),("new",new)):
            name=mode+"_native_map"
            rospy.set_param("/"+name,config)
            def receive(cloud, key):
                if cloud.header.stamp.to_nsec():
                    states[key][cloud.header.stamp.to_nsec()]=cloud
            subscribers.append(rospy.Subscriber("/replay/"+mode+"/points",PointCloud2,receive,
                                                callback_args=mode,queue_size=4,buff_size=2**23))
            mgr.add(mode,[str(binary),"__name:="+name]+[p+":=/replay/"+mode+"/"+p.rsplit("/",1)[1] for p in pubs])
        clock=rospy.Publisher("/clock",Clock,queue_size=2,latch=True)
        packet=rospy.Publisher("/replay/validated",PointCloud2,queue_size=4)
        wait_for(lambda: packet.get_num_connections()==2 and clock.get_num_connections()>=2,20,
                 "Both native map inputs must be online")
        def compare(now):
            old_map,new_map=(states[k][now] for k in ("old","new"))
            layout=lambda m:(m.header.frame_id,m.width,m.height,m.point_step,m.row_step,m.is_bigendian,
                             [(f.name,f.offset,f.datatype,f.count) for f in m.fields])
            return dict(clock_ns=now,bytes=len(old_map.data),
                        same=layout(old_map)==layout(new_map) and old_map.data==new_map.data,
                        previous=hashlib.sha256(old_map.data).hexdigest(),
                        revised=hashlib.sha256(new_map.data).hexdigest())
        evidence=[]
        with rosbag.Bag(str(bag_path)) as bag:
            topic="/care_planner/perception/valid_interval_tof_rays"
            last=0
            for index,(_,data,_) in enumerate(bag.read_messages(topics=[topic])):
                # Select across the full acquisition while leaving enough ROS
                # time for the native 5 Hz point-grid publication.
                if index%28 or data.header.stamp.to_nsec() < last+250_000_000:
                    continue
                t=data.header.stamp
                clock.publish(Clock(clock=t))
                time.sleep(.08)
                packet.publish(data)
                time.sleep(.08)
                future=t+rospy.Duration(.22)
                clock.publish(Clock(clock=future))
                ns=future.to_nsec()
                matched=wait_for(lambda: sorted(s for s in set(states["old"]) & set(states["new"]) if s>=ns),
                                 4,"Both native grids must publish the same simulation timestamp")
                evidence.append(compare(matched[0]))
                last=ns
                if len(evidence)>=limit: break
        if not evidence or any(not r["same"] for r in evidence):
            raise ValueError("Strict mapper changed bytes or did not publish")
        save(out/"byte_replay.json",dict(count=len(evidence),results=evidence))
    finally:
        mgr.close()
        save(out/"cleanup.json",dict(children={name:p.returncode for name,p in mgr.children}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("workspace","out","bag","old","new"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--limit",type=int,default=25)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    replay(args.workspace,args.out,args.bag,args.old,args.new,args.limit)
