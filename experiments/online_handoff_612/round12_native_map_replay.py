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


def replay(workspace, out, bag_path, old, new, limit, *, no_return_free=False, independent_diagnostics=False, immutable_snapshot=False):
    rt = default_runtime(workspace)
    port = 13281
    env = setup_env(rt,out,"hardware",port)
    env.update(CARE_NO_RETURN_FREE=str(no_return_free).lower(),CARE_TRACKING_SAFETY_MARGIN=str(not independent_diagnostics).lower(),
               CARE_TRACKING_GRID_DIAGNOSTICS="false",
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
        from std_msgs.msg import String
        from geometry_msgs.msg import Point
        from care_confidence_map.srv import QueryConfidenceSnapshot
        from score_hard_floor import states_from_point_grid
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
        states = {mode: {} for mode in ("old","new")};counts={}
        pubs.append('/care_planner/confidence_map/e3_summary')
        subscribers = []
        diagnostic_frames=[]
        if independent_diagnostics:
            subscribers.append(rospy.Subscriber('/care_planner/diagnostics/tracking_evidence',PointCloud2,
                lambda m:diagnostic_frames.append(m.header.stamp.to_nsec()),queue_size=4))
        for mode,binary in (("old",old),("new",new)):
            name=mode+"_native_map"
            rospy.set_param("/"+name,config)
            def receive(cloud, key):
                if cloud.header.stamp.to_nsec():
                    states[key][cloud.header.stamp.to_nsec()]=cloud
            subscribers.append(rospy.Subscriber("/replay/"+mode+"/points",PointCloud2,receive,
                                                callback_args=mode,queue_size=4,buff_size=2**23))
            subscribers.append(rospy.Subscriber('/replay/'+mode+'/e3_summary',String,
                lambda msg,key:counts.update({key:dict(v.split('=',1) for v in msg.data.split() if '=' in v)}),callback_args=mode,queue_size=4))
            mgr.env['CARE_TRACKING_GRID_DIAGNOSTICS']=str(independent_diagnostics and mode=='new').lower()
            mgr.env['CARE_IMMUTABLE_MAP_SNAPSHOT']=str(immutable_snapshot and mode=='new').lower()
            mgr.add(mode,[str(binary),"__name:="+name]+[p+":=/replay/"+mode+"/"+p.rsplit("/",1)[1] for p in pubs])
        clock=rospy.Publisher("/clock",Clock,queue_size=2,latch=True)
        packet=rospy.Publisher("/replay/validated",PointCloud2,queue_size=4)
        wait_for(lambda: packet.get_num_connections()==2 and clock.get_num_connections()>=2,20,
                 "Both native map inputs must be online")
        queries={k:rospy.ServiceProxy('/replay/'+k+'/query_snapshot',QueryConfidenceSnapshot) for k in ('old','new')}
        query_times={'old':[],'new':[]}
        def query_result(k):
            begin=time.monotonic_ns()
            reply=queries[k](points=[Point(x/10.,y/10.,z/10.) for x in range(-5,6,2) for y in range(-5,6,2) for z in range(0,10,2)],horizon_s=.05,minimum_confidence=.5)
            query_times[k].append((time.monotonic_ns()-begin)/1e6)
            return {name:getattr(reply,name) for name in reply.__slots__ if name!='instance'}
        def compare(now):
            old_map,new_map=(states[k][now] for k in ("old","new"))
            layout=lambda m:(m.header.frame_id,m.width,m.height,m.point_step,m.row_step,m.is_bigendian,
                             [(f.name,f.offset,f.datatype,f.count) for f in m.fields])
            return dict(clock_ns=now,bytes=len(old_map.data),
                        same=layout(old_map)==layout(new_map) and old_map.data==new_map.data,
                        native_free_cells=int((states_from_point_grid(new_map)==1).sum()),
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
                if not no_return_free and any(f.name=='evidence_kind' for f in data.fields):
                    raise ValueError('Strict replay must use recorded strict/legacy packets without evidence_kind')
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
                if independent_diagnostics:
                    evidence[-1]['snapshot_decision_equal']=query_result('old')==query_result('new')
                    if not evidence[-1]['snapshot_decision_equal']:raise ValueError('Passive grid diagnostics changed native query decisions')
                last=ns
                if len(evidence)>=limit: break
        if not evidence or any(not r["same"] for r in evidence):
            raise ValueError("Strict mapper changed bytes or did not publish")
        clock.publish(Clock(clock=future+rospy.Duration(1.2)))
        wait_for(lambda:all(int(counts.get(k,{}).get('ray_packet_count',-1))==len(evidence) for k in ('old','new')),5,
                 'Native packet counters must acknowledge every replayed packet')
        if any(int(counts[k].get('ray_decode_failure_count',-1)) for k in ('old','new')) or not any(r['native_free_cells'] for r in evidence):
            raise ValueError('Byte equality without successful sensor updates is not a valid replay')
        if independent_diagnostics and not diagnostic_frames:raise ValueError('Independent grid publisher never emitted a frame')
        save(out/"byte_replay.json",dict(count=len(evidence),results=evidence,no_return_free=no_return_free,
            immutable_snapshot=immutable_snapshot,query_wall_ms=query_times,
            independent_diagnostics=independent_diagnostics,diagnostic_frames=len(diagnostic_frames),
            packet_counters={k:int(counts[k]['ray_packet_count']) for k in counts},
            decode_failures={k:int(counts[k]['ray_decode_failure_count']) for k in counts}))
    finally:
        mgr.close()
        save(out/"cleanup.json",dict(children={name:p.returncode for name,p in mgr.children}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("workspace","out","bag","old","new"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--limit",type=int,default=25)
    cli.add_argument('--no-return-free',action='store_true')
    cli.add_argument('--independent-diagnostics',action='store_true')
    cli.add_argument('--immutable-snapshot',action='store_true')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    replay(args.workspace,args.out,args.bag,args.old,args.new,args.limit,no_return_free=args.no_return_free,independent_diagnostics=args.independent_diagnostics,immutable_snapshot=args.immutable_snapshot)
