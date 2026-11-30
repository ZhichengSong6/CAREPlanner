#!/usr/bin/env python3
"""Clock-domain boundary and optional paired /clock receipts for measured ROS task windows."""
import csv
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import xmlrpc.client
import re
from xml.etree import ElementTree


class TaskClock:
    def __init__(self,mode,duration_s):
        if mode not in ("wall","sim") or duration_s<=0:raise ValueError("Invalid benchmark clock")
        self.mode=mode;self.duration_s=duration_s;self.duration_ns=round(duration_s*1e9);self.arm_ros_ns=None

    def arm(self,stamp):
        if self.arm_ros_ns is None:
            self.arm_ros_ns=stamp
            self.arm_monotonic_ns=time.monotonic_ns()
            self.arm_wall_ns=time.time_ns()

    def remaining(self,clock_ns,elapsed_wall_s):
        if self.mode=="sim" and self.arm_ros_ns is not None:
            return (self.arm_ros_ns+self.duration_ns-clock_ns)*1e-9
        return self.duration_s-elapsed_wall_s

    def accepts(self,stamp):
        return self.mode!="sim" or self.arm_ros_ns is None or stamp<=self.arm_ros_ns+self.duration_ns

    def observe_after_success(self,rospy,topic,window,names):
        if self.mode!="sim" or self.arm_ros_ns is None:return
        from sensor_msgs.msg import JointState
        window["original_terminal_observation_end_ros_ns"]=window.get("end_ros_ns")
        start_wait=time.monotonic();latest_clock=rospy.Time.now().to_nsec();latest_progress=start_wait
        while latest_clock<self.arm_ros_ns+self.duration_ns and not rospy.is_shutdown():
            try:msg=rospy.wait_for_message(topic,JointState,timeout=.2)
            except rospy.ROSException:msg=None
            now=rospy.Time.now().to_nsec()
            if now!=latest_clock:latest_progress=time.monotonic()
            elif time.monotonic()-latest_progress>15.:
                raise RuntimeError("Task /clock stopped during terminal observation")
            latest_clock=now
            if msg is None:continue
            stamp=msg.header.stamp.to_nsec()
            if self.accepts(stamp) and stamp>=(window.get("end_ros_ns") or 0):
                raw=dict(zip(msg.name,msg.position))
                if all(n in raw for n in names):
                    window.update(end_measured_q=[raw[n] for n in names],end_ros_ns=stamp,end_ros_s=stamp*1e-9,
                                  end_monotonic_s=time.monotonic(),end_wall_unix_s=time.time())


class Receipt:
    def __init__(self,rospy,folder):
        from rosgraph_msgs.msg import Clock
        self.rospy=rospy;self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.samples=[];self.lock=threading.Lock()
        self.clock=rospy.Subscriber("/clock",Clock,self.sample,queue_size=4,tcp_nodelay=True)
        self.subscription_thread=threading.Thread(target=self.topics,args=("before",),daemon=True)
        self.subscription_thread.start()

    def sample(self,msg):
        stamp=msg.clock.to_nsec();now=time.monotonic_ns();wall=time.time_ns()
        with self.lock:
            if not self.samples or stamp<self.samples[-1][0] or stamp-self.samples[-1][0]>=10000000:
                self.samples.append((stamp,now,wall))

    def topics(self,when):
        master=xmlrpc.client.ServerProxy(os.environ["ROS_MASTER_URI"])
        try:
            pub,sub,_=master.getSystemState("/phase_d_goal_stop_watch")[2]
            result=dict(ros_ns=self.rospy.Time.now().to_nsec(),wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),
                        subscribers=dict(sub),publishers=dict(pub))
            try:
                from gazebo_msgs.srv import GetPhysicsProperties
                service="/gazebo/get_physics_properties"
                self.rospy.wait_for_service(service,timeout=2.)
                physical=self.rospy.ServiceProxy(service,GetPhysicsProperties)()
                result["gazebo_physics"]=dict(time_step_s=physical.time_step,maximum_update_hz=physical.max_update_rate,
                   gravity=[physical.gravity.x,physical.gravity.y,physical.gravity.z],
                   target_period_s=1./physical.max_update_rate if physical.max_update_rate else None,
                   status=physical.status_message,success=physical.success)
            except (OSError,ImportError,self.rospy.ROSException,self.rospy.ServiceException) as exc:
                result["gazebo_physics"]={"unavailable":str(exc)}
            description=master.getParam("/phase_d_goal_stop_watch","/robot_description")
            if description[0]==1:
                value=description[2];sensors=ElementTree.fromstring(value).findall("./gazebo/sensor")
                result["spawned_description_sha256"]=hashlib.sha256(value.encode()).hexdigest()
                result["gazebo_sensors"]=[dict(name=s.get("name"),kind=s.get("type"),
                      hz=s.findtext("update_rate"),width=s.findtext("camera/image/width"),
                      height=s.findtext("camera/image/height")) for s in sensors]
        except (OSError,xmlrpc.client.Error) as exc:result=dict(error=str(exc))
        (self.folder/("ros_topics_"+when+".json")).write_text(json.dumps(result,sort_keys=True))

    def finish(self,clock,window,end_ros_ns,wall_start):
        completion_monotonic_ns=time.monotonic_ns()
        completion_wall_ns=time.time_ns()
        elapsed=(completion_monotonic_ns-clock.arm_monotonic_ns)*1e-9 if clock.arm_ros_ns is not None else time.monotonic()-wall_start
        self.clock.unregister()
        with self.lock:samples=list(self.samples)
        self.topics("after");self.subscription_thread.join(timeout=1)
        with (self.folder/"clock_pairs.csv").open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(["clock_ns","monotonic_ns","wall_unix_ns"]);writer.writerows(samples)
        ros=(end_ros_ns-clock.arm_ros_ns)*1e-9 if clock.arm_ros_ns is not None else None
        payload=dict(clock_domain=clock.mode,arm_clock_ns=clock.arm_ros_ns,completion_clock_ns=end_ros_ns,
            target_sim_duration_s=clock.duration_ns*1e-9,elapsed_sim_s=ros,elapsed_wall_s=elapsed,
            rtf=(ros/elapsed if ros is not None and elapsed>0 else None),last_measured_ns=window.get("end_ros_ns"),
            clock_pairs=len(samples),reported_at_wall_ns=time.time_ns())
        if clock.arm_ros_ns is not None:
            end=clock.arm_ros_ns+clock.duration_ns
            timed=[(clock.arm_ros_ns,clock.arm_monotonic_ns,clock.arm_wall_ns)]+samples+[(end_ros_ns,completion_monotonic_ns,completion_wall_ns)]
            low=[v for v in timed if clock.arm_ros_ns<=v[0]<=end and v[1]>=clock.arm_monotonic_ns]
            high=[v for v in timed if v[0]>=end and v[1]>=clock.arm_monotonic_ns]
            if low and high:
                left=max(low,key=lambda v:(v[0],v[1]));right=min(high,key=lambda v:(v[0],v[1]))
                wall_min=(min(left[1],right[1])-clock.arm_monotonic_ns)*1e-9
                wall_max=(max(left[1],right[1])-clock.arm_monotonic_ns)*1e-9
                if wall_min>0:
                    payload.update(exact_task_sim_s=clock.duration_ns*1e-9,cutoff_ros_ns=end,
                        cutoff_bracket=[left,right],cutoff_rtf_interval=[clock.duration_s/wall_max,clock.duration_s/wall_min],
                        cutoff_wall_s_interval=[wall_min,wall_max],arm_monotonic_ns=clock.arm_monotonic_ns,arm_wall_ns=clock.arm_wall_ns)
        setup=self.folder/"runtime_install.json"
        if setup.exists():
            settings=json.loads(setup.read_text());ogre=Path.home()/".gazebo/ogre.log"
            source=ogre.read_bytes() if ogre.exists() and ogre.stat().st_mtime_ns>settings["ogre_initial_mtime_ns"] else b""
            found=re.findall(rb"GL_RENDERER = ([^\r\n]+)",source)
            renderer=found[-1].decode() if found else None
            (self.folder/"gzserver_ogre.log").write_bytes(source)
            payload.update(gzserver_renderer=renderer,gzserver_log_sha256=hashlib.sha256(source).hexdigest(),
                renderer_matches=bool(renderer and ("NVIDIA" in renderer if settings["requested_renderer"]=="hardware" else "llvmpipe" in renderer)))
        (self.folder/"task_clock.json").write_text(json.dumps(payload,indent=2))
        return payload
