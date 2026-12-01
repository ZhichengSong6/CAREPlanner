"""Check the production ToF fusion binary and near clipping on isolated Gazebo."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import time
import xmlrpc.client

import numpy as np

from round11_host import ogre_receipt, save, sha, snapshot
from round11_layer_probe import JOINTS, NAMES, Processes, STUDY, W, default_runtime, render, setup_env


def wait_for(condition, timeout, message):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(.05)
    raise RuntimeError(message)


def map_guard_probe(root,output,mgr,rt,env,label,pose,frame,native,fixture_setup=None,expected_prior=None):
    """Replay an actual post-box fused packet into a fresh native prior map."""
    import rospy,yaml,tf2_ros
    from std_srvs.srv import Trigger
    from sensor_msgs.msg import PointCloud2
    from valid_ray_node import convert,forward_axis
    from ray_evidence import array
    from monitor_grid_replay import states_from_grid
    from audit_mount_envelope import replay
    from tf.transformations import quaternion_matrix
    name='guard_map_'+label
    namespace='/probe/'+label
    config=yaml.safe_load((root/STUDY/'graduated_initial_prior_100mm_map.yaml').read_text())
    config['confidence_map']['ray_observation_topic']=namespace+'/input'
    config['current_body_prior'].update(geometry_backend='primitive',primitive_urdf_file=str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
    rospy.set_param('/'+name,config)
    topics=['/care_planner/confidence_map/'+s for s in ('points','tracking_evidence','tracking_strict_shadow','query','query_snapshot','refresh_body_prior','deactivate_body_prior')]
    snapshots={s:[] for s in ('tracking_evidence','tracking_strict_shadow')}
    subscribers=[rospy.Subscriber(namespace+'/'+s,PointCloud2,lambda msg,key:snapshots[key].append((msg.header.stamp.to_nsec(),states_from_grid(msg))),callback_args=s,queue_size=8,buff_size=2**23) for s in snapshots]
    publisher=rospy.Publisher(namespace+'/input',PointCloud2,queue_size=1)
    mgr.add(name,[str(native),'__name:='+name]+[topic+':='+namespace+'/'+topic.rsplit('/',1)[1] for topic in topics])
    rospy.wait_for_service(namespace+'/refresh_body_prior',timeout=12)
    proxy=rospy.ServiceProxy(namespace+'/refresh_body_prior',Trigger)
    def initial_prior():
        response=proxy()
        return response if response.success and 'skipped_samples=0' in response.message else None
    response=wait_for(initial_prior,8,'Complete measured TF required for native prior')
    prior_cells=int(re.search(r'updated_cells=(\d+)',response.message).group(1))
    wait_for(lambda:all(values and int((values[-1][1]==1).sum())==prior_cells for values in snapshots.values()) and publisher.get_num_connections(),10,'Native near-guard mapper unavailable')
    before={key:values[-1][1].copy() for key,values in snapshots.items()}
    if expected_prior is not None and any(not np.array_equal(values==1,expected_prior) for values in before.values()):
        raise ValueError('Fixture prior differs cell-by-cell from the registered 291-cell mainline')
    if fixture_setup is not None:fixture_setup()
    # Take a new source packet after map initialization. No synthetic depth rays.
    raw=rospy.wait_for_message('/care_planner/perception/tof_ray_observations',PointCloud2,timeout=8)
    values=array(raw);axes=np.zeros((len(values),3));cache={}
    for sensor in range(8):
        mask=values['sensor_id']==sensor
        if not mask.any():continue
        idx=np.flatnonzero(mask)[0]
        stamp=rospy.Time(int(values['source_stamp_sec'][idx]),int(values['source_stamp_nsec'][idx]))
        transform=frame.lookup_transform('base_link',NAMES[sensor]+'_tof_link',stamp,rospy.Duration(.2)).transform
        axes[mask]=forward_axis(transform.rotation)
    validated=convert(raw,axes,no_return_free=True)
    sent=rospy.Time.now().to_nsec();publisher.publish(validated)
    try:
        wait_for(lambda:all(values[-1][0]>sent and not np.array_equal(values[-1][1],before[key]) for key,values in snapshots.items()),8,'Native near-guard grid did not advance')
    except RuntimeError:
        from care_confidence_map.srv import QueryConfidenceSnapshot
        diagnostic=rospy.ServiceProxy(namespace+'/query_snapshot',QueryConfidenceSnapshot)([],0.,.5,'',0,0)
        save(output/(label+'_query_failure.json'),dict(reply=str(diagnostic),sent_ns=sent,
            source_ns=raw.header.stamp.to_nsec(),last_grid_stamps={key:values[-1][0] for key,values in snapshots.items()}))
        raise
    after={key:values[-1][1] for key,values in snapshots.items()}
    rotation=quaternion_matrix([pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w])[:3,:3]
    center=np.array([pose.position.x,pose.position.y,pose.position.z])
    local=(replay.COORDS-center)@rotation
    # Exact OBB/AABB separating-axis test, including cross products.
    half=np.array([.03,.03,.04]);radius=.025
    intersects=np.ones(len(local),dtype=bool)
    for axis in list(np.eye(3))+list(rotation.T)+[np.cross(a,b) for a in np.eye(3) for b in rotation.T]:
        if np.linalg.norm(axis)<1e-10:continue
        gap=np.abs((replay.COORDS-center)@axis)
        bound=radius*np.abs(axis).sum()+np.dot(half,np.abs(rotation.T@axis))
        intersects&=gap<bound-1e-9
    centers_inside=np.all(np.abs(local)<half-1e-9,axis=1)
    np.savez_compressed(output/(label+'_native_states.npz'),before_main=before['tracking_evidence'],
        after_main=after['tracking_evidence'],before_strict=before['tracking_strict_shadow'],
        after_strict=after['tracking_strict_shadow'],box_center=center,box_rotation=rotation,box_half=half)
    report=dict(placement=label,box_center=center.tolist(),box_rotation=rotation.tolist(),
                cell_centers_inside_box=np.flatnonzero(centers_inside).tolist(),
                prior_response=response.message,packet_rays=raw.width,
                validated_rays=validated.width,packet_stamp_ns=raw.header.stamp.to_nsec(),
                overlap_voxels=np.flatnonzero(intersects).tolist())
    for key in after:
        report[key]=dict(prior_free_cells=int((before[key]==1).sum()),
            existing_free_overlap_ids=np.flatnonzero(intersects&(before[key]==1)).tolist(),
            new_free_overlap_ids=np.flatnonzero(intersects&(after[key]==1)&(before[key]!=1)).tolist(),
            free_overlap_ids=np.flatnonzero(intersects&(after[key]==1)).tolist(),
            new_free_centers_inside_box=np.flatnonzero(centers_inside&(after[key]==1)&(before[key]!=1)).tolist(),
            free_centers_inside_box=np.flatnonzero(centers_inside&(after[key]==1)).tolist())
    import rosbag
    with rosbag.Bag(str(output/(label+'_native.bag')),'w') as bag:
        bag.write('/raw',raw);bag.write('/validated',validated)
    save(output/(label+'_native_guard.json'),report)
    return report


def run(root, output, native, port, render_near=.15, robot_source=None, native_map=None):
    from round11_depth_equivalence import image_depth

    previous = root / STUDY / "task_sweep_handoff/612_round11"
    rt = default_runtime(root)
    env = setup_env(rt, output, "hardware", port)
    env["CARE_NO_RETURN_FREE"] = "true"
    if native_map:env['CARE_TRACKING_SAFETY_MARGIN']='true'
    if render_near == .02:
        env['CARE_TOF_NEAR_GUARD'] = 'true'
    os.environ.update(env)
    host = snapshot(output / "before.json", env, "hardware")
    if host["competing_simulators"]:
        raise RuntimeError("Gazebo host is occupied")
    original = robot_source or rt / "src/arm_description/urdf/Arm.urdf"
    robot = output / "spawn.urdf"
    if render_near == .02:
        import importlib.util
        spec = importlib.util.spec_from_file_location('r13_render', W/'src/arm_description/scripts/render_sensor_urdf.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        robot.write_bytes(module.render(original.read_bytes(), enable_rgb=False, tof_render_near=.02))
    else:
        robot.write_bytes(render(original.read_bytes(), enable_rgb=False, enable_depth=True))
    world = root / STUDY / "baseline/fixed/scenes/height_clutter.world"
    ogre = Path.home() / ".gazebo/ogre.log"
    old_ogre = ogre.stat().st_mtime_ns if ogre.exists() else 0
    save(output / "inputs.json", dict(robot_sha256=sha(robot), world_sha256=sha(world),
                                     fusion_sha256=sha(native)))
    mgr = Processes(output, env, rt)
    try:
        mgr.add("core", ["roscore", "-p", str(port)])
        def online():
            try:
                return xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/care_round12_probe")[0] == 1
            except OSError:
                return False
        wait_for(online, 15, "Private master unavailable")
        mgr.add("world", ["roslaunch", "arm_description", "gazebo_velocity_control.launch",
                          "gazebo_gui:=false", "use_rviz:=false", "use_command_watchdog:=true",
                          "apply_initial_joint_overrides:=false", "robot_urdf:="+str(robot),
                          "world_file:="+str(world)])
        import rospy
        import tf2_ros
        from gazebo_msgs.srv import SetModelConfiguration, SpawnModel
        from geometry_msgs.msg import Pose
        from sensor_msgs.msg import Image, JointState
        import yaml

        wait_for(lambda: xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getParam("/care_round12_probe","/use_sim_time")[2] is True,
                 20,"Gazebo simulation clock parameter must precede rospy initialization")
        rospy.init_node("care_round12_probe", disable_signals=True)
        uri = "/tof_fusion_self_filter"
        robot_description = wait_for(lambda: rospy.get_param("/robot_description", ""), 40,
                                     "Gazebo did not load robot_description")
        (output / "loaded.urdf").write_text(robot_description)
        if robot_description != robot.read_text():
            raise ValueError("Gazebo loaded a different robot description")
        rospy.set_param(uri, yaml.safe_load((W / "src/care_confidence_map/config/tof_fusion_self_filter.yaml").read_text()))
        rospy.set_param(uri + "/self_filter_urdf_file", str(rt / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"))
        rospy.set_param(uri + "/ray_no_return_intrinsics", "gazebo_square")
        # Calibration always begins from fresh measured finite pixels.
        env.pop("CARE_NO_RETURN_OPTICS_RECEIPT", None)
        mgr.add("fusion", [str(native)])
        rospy.wait_for_service("/gazebo/set_model_configuration", timeout=45)
        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=45)
        set_model = rospy.ServiceProxy("/gazebo/set_model_configuration", SetModelConfiguration)
        target = previous / "a/equivalence/wrist_supplement/hardware_depth/pose_00.json"
        wrist_pose = json.loads(target.read_text())["pose"]["q"]
        q = rospy.wait_for_message("/care_arm/joint_states", JointState, timeout=12)
        q0 = [q.position[q.name.index(j)] for j in JOINTS]
        time.sleep(2.)
        initial_ready = rospy.get_param(uri + "/no_return_ready", False)
        if not initial_ready:
            response = set_model("care_arm", "robot_description", list(JOINTS), wrist_pose)
            if not response.success:
                raise ValueError(response.status_message)
        def certificate():
            if rospy.get_param(uri + "/no_return_intrinsics_fault", False):
                raise ValueError("Finite raw Gazebo pixels exceed the 0.01 degree threshold")
            return rospy.get_param(uri + "/no_return_ready", False)
        try:
            wait_for(certificate, 8, "One or more heads supplied no finite calibration points")
        finally:
            save(output / "direction_status.json", dict(initial_pose_ready=initial_ready,
                 any_direction_fault=rospy.get_param(uri + "/no_return_intrinsics_fault", False),
                 all_directions_pass=rospy.get_param(uri + "/no_return_ready", False),
                 wrist_pose=wrist_pose, q0=q0))
        if not initial_ready:
            response = set_model("care_arm", "robot_description", list(JOINTS), q0)
            if not response.success:
                raise ValueError(response.status_message)
        buf = tf2_ros.Buffer()
        listener = tf2_ros.TransformListener(buf)
        camera = "/"+NAMES[0]+"/tof/depth_raw"
        baseline = rospy.wait_for_message(camera, Image, timeout=8)
        optical = baseline.header.frame_id
        transform = buf.lookup_transform("base_link", optical, rospy.Time(0), rospy.Duration(3.)).transform
        r = transform.rotation
        axis = np.array([2*(r.x*r.z+r.w*r.y), 2*(r.y*r.z-r.w*r.x), 1-2*(r.x*r.x+r.y*r.y)])
        center = np.array([transform.translation.x, transform.translation.y, transform.translation.z]) + .15 * axis
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = center
        pose.orientation = r
        geometry = "<geometry><box><size>0.06 0.06 0.08</size></box></geometry>"
        box = ("<sdf version='1.6'><model name='near_plane_box'><static>true</static><link name='body'>"
               "<collision name='box'>" + geometry + "</collision><visual name='box'>" + geometry +
               "</visual></link></model></sdf>")
        spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        response = spawn("near_plane_box", box, "", pose, "care_arm::base_link")
        if not response.success:
            raise ValueError(response.status_message)
        time.sleep(.6)
        measurement = rospy.wait_for_message(camera, Image, timeout=8)
        before, after = image_depth(baseline), image_depth(measurement)
        np.savez_compressed(output / "near_plane_depth.npz", before=before, after=after)
        core = after[after.shape[0]//2-5:after.shape[0]//2+6, after.shape[1]//2-5:after.shape[1]//2+6]
        box_surface = np.isfinite(core) & (core >= (render_near if render_near==.02 else .15)) & (core <= .192)
        save(output / "near_plane.json", dict(sensor=optical, front_axial_m=.11, rear_axial_m=.19,
              core_pixels=core.size, box_visible_pixels=int(box_surface.sum()),
              potential_see_through_pixels=int(core.size-box_surface.sum()),
              finite_range_m=([float(core[np.isfinite(core)].min()),float(core[np.isfinite(core)].max())]
                             if np.isfinite(core).any() else None)))
        if render_near == .02:
            from gazebo_msgs.srv import DeleteModel
            remove = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)
            cases = []
            for label, axial in (('cross_015',.15),('cross_002',.02),('inside_015',.08)):
                response=remove('near_plane_box')
                if not response.success:raise ValueError(response.status_message)
                center=np.array([transform.translation.x,transform.translation.y,transform.translation.z])+axial*axis
                pose.position.x,pose.position.y,pose.position.z=center
                response=spawn('near_plane_box',box,'',pose,'care_arm::base_link')
                if not response.success:raise ValueError(response.status_message)
                time.sleep(.6)
                frame=rospy.wait_for_message(camera,Image,timeout=8)
                depth=image_depth(frame)
                core=depth[depth.shape[0]//2-5:depth.shape[0]//2+6,depth.shape[1]//2-5:depth.shape[1]//2+6]
                np.savez_compressed(output/(label+'_depth.npz'),depth=depth)
                native_result=map_guard_probe(root,output,mgr,rt,env,label,pose,buf,native_map) if native_map else None
                cases.append(dict(native_map=native_result,placement=label,center_axial_m=axial,pixels=core.size,
                    finite_pixels=int(np.isfinite(core).sum()),
                    too_close_pixels=int((np.isfinite(core)&(core<.15)).sum()),
                    minimum_m=float(np.nanmin(core)) if np.isfinite(core).any() else None,
                    map_free_write_test='pending_native_map_join'))
            save(output/'three_placements.json',cases)
        evidence = ogre_receipt(output / "ogre.json", old_ogre, "hardware", True)
        if not evidence["mode_matches"]:
            raise ValueError("Missing real NVIDIA Gazebo renderer")
        # ROS console output can remain in libc's redirected stdout buffer.
        # Stop the measured processes before inspecting complete optical logs.
        mgr.close()
        rows = re.findall(r"\[NO_RETURN_INTRINSICS\] sensor=(\S+) finite=(\d+) max_error_deg=(\S+) status=pass",
                          (output / "fusion.log").read_text())
        heads = {name: dict(finite=int(count), max_error_deg=float(error)) for name,count,error in rows}
        if len(heads) != 8 or max(row["max_error_deg"] for row in heads.values()) > .01:
            raise ValueError("Missing native finite-ray evidence for a calibration head")
        save(output / "optics_receipt.json", dict(robot_sha256=sha(output / "loaded.urdf"),
             renderer=evidence["renderer"], heads=heads, fusion_sha256=sha(native)))
    finally:
        mgr.close()
        save(output / "cleanup.json", dict(children={name: p.returncode for name,p in mgr.children}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("native_fusion", type=Path)
    cli.add_argument("--port", type=int, default=13261)
    cli.add_argument("--render-near", type=float, choices=(.15,.02), default=.15)
    cli.add_argument("--wait-for-host", action="store_true")
    cli.add_argument("--robot-source", type=Path)
    cli.add_argument("--native-map", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.workspace / STUDY / "task_sweep_handoff/612_round11/gazebo_series.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if args.wait_for_host else fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.workspace, args.output, args.native_fusion, args.port,args.render_near,args.robot_source,args.native_map)
