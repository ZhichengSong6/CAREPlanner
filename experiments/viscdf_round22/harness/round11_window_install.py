"""Install the formal ROS-clock watcher and render-only settings on a private frozen deployment."""
from pathlib import Path
import os
import shutil
from round11_host import render_env,save,sha,snapshot
from round11_recording_load import cpu_partition, patch_recorder_load, preserve_model_mask


def replace_text(tgt,source):
    tmp=tgt.with_name(tgt.name+".round11");tmp.write_text(source);shutil.copymode(tgt,tmp);os.replace(tmp,tgt)


def patch_watcher(source):
    if "round11_task_clock = " in source:return source
    def once(old,new):
        nonlocal source
        if source.count(old)!=1:raise ValueError("Unrecognized or ambiguous goal-watcher source: "+old)
        source=source.replace(old,new)
    once("arm_pub = prepare_arm(args.required_recorder)",
         'arm_pub = prepare_arm(args.required_recorder, timeout_s=float(os.environ.get("CARE_ROUND11_PREARM_WALL_S","20")))')
    once("    wall_start = time.monotonic()\n    start_ros_ns",
         '''    from phase_e_window_clock import TaskClock, Receipt
    round11_task_clock = TaskClock(os.environ.get("CARE_WINDOW_CLOCK","wall"),args.timeout_s)
    round11_folder = os.environ.get("CARE_WINDOW_CLOCK_DIRECTORY")
    round11_trace = Receipt(rospy,round11_folder) if round11_folder else None
    wall_start = time.monotonic()
    start_ros_ns''')
    window_publication="publish_task_window(wall_start, args.timeout_s, now_ros_ns, args.arm_token)"
    if window_publication in source:
        once(window_publication,
             'publish_task_window(wall_start, args.timeout_s, round11_task_clock.arm_ros_ns if round11_task_clock.mode=="sim" else now_ros_ns, args.arm_token)')
    once("remaining = args.timeout_s - wall_elapsed",
         "remaining = round11_task_clock.remaining(rospy.Time.now().to_nsec(),wall_elapsed)")
    once("if time.monotonic() - wall_start >= args.timeout_s:",
         'if (round11_task_clock.mode=="wall" and time.monotonic()-wall_start>=args.timeout_s) or not round11_task_clock.accepts(msg.header.stamp.to_nsec()):')
    once('                window["first_measured_q"] = measured_q',
         '''                round11_task_clock.arm(rospy.Time.now().to_nsec())
                window["first_measured_q"] = measured_q''')
    once("remaining = max(0.0, args.timeout_s - (time.monotonic() - wall_start))",
         "remaining = max(0.0,round11_task_clock.remaining(rospy.Time.now().to_nsec(),time.monotonic()-wall_start))")
    once("                    success_latched_wall = time.monotonic()",
         '''                    success_latched_wall = time.monotonic()
                    if round11_task_clock.mode=="sim":
                        window["first_qualified_pose_ros_ns"]=now_ros_ns
                        window["first_qualified_pose_wall_ns"]=time.time_ns()''')
    once("                settled_before_exit = True",
         '''                settled_before_exit = True
                if round11_task_clock.mode=="sim":
                    window["first_confirmed_terminal_rest_ros_ns"]=now_ros_ns
                    window["first_confirmed_terminal_rest_wall_ns"]=time.time_ns()''')
    once("    elapsed = time.monotonic() - wall_start",
         '''    if goal_reached and not scene_guard_abort:
        round11_task_clock.observe_after_success(rospy,args.joint_topic,window,JOINTS)
    if round11_trace is not None:
        window["dual_time"] = round11_trace.finish(round11_task_clock,window,rospy.Time.now().to_nsec(),wall_start)
    elapsed = time.monotonic() - wall_start''')
    return source


def install(runtime,source_tree,data_dir,renderer="hardware",enable_rgb=False):
    runtime,src,dest=map(Path,(runtime,source_tree,data_dir));dest.mkdir(parents=True,exist_ok=True)
    env=render_env(os.environ,renderer)
    before=snapshot(dest/"host_before.json",env,renderer)
    if before["competing_simulators"]:raise RuntimeError("A previous Gazebo or rosmaster still owns the host slot")
    changed=[];records={}
    sensor=Path("src/arm_description/scripts/render_sensor_urdf.py")
    clock=Path("scripts/phase_e_window_clock.py")
    optimized=os.environ.get("CARE_ROUND11_TIMING_OPT","false").lower()=="true"
    partition=cpu_partition(dedicated_cores=int(os.getenv("CARE_GAZEBO_PHYSICAL_CORES","3"))) if optimized else None
    isolate=optimized and os.getenv("CARE_ROUND11_FULL_CPU_ISOLATION","false").lower()=="true"
    extra=(Path("scripts/phase_e_grouped_csv.py"),) if optimized else ()
    for f in (sensor,clock,*extra):
        tgt=runtime/f;tgt.parent.mkdir(parents=True,exist_ok=True)
        tmp=tgt.with_name(tgt.name+".round11");shutil.copy2(src/f,tmp);os.replace(tmp,tgt)
        changed.append(f);records[str(f)]=sha(tgt)
    watcher=Path("scripts/wait_for_phase_d_goal.py");tgt=runtime/watcher
    recorded=sha(tgt);replace_text(tgt,patch_watcher(tgt.read_text()));changed.append(watcher);records[str(watcher)]=sha(tgt)
    # Frozen launches have independent historical features. Insert only the two
    # RGB arguments into their original bytes, leaving each runtime's other controls intact.
    entry=Path("src/arm_description/launch/gazebo_velocity_control.launch")
    loader=Path("src/arm_description/launch/load_robot_description.launch")
    for f in (entry,loader):
        tgt=runtime/f;xml=tgt.read_text()
        if 'name="enable_rgb"' not in xml:
            if f==entry:
                marker='<arg name="robot_urdf" default="$(find arm_description)/urdf/Arm.urdf" />'
                child='<arg name="robot_urdf" value="$(arg robot_urdf)" />'
                if xml.count(marker)!=1 or xml.count(child)!=1:raise ValueError("Unexpected native Gazebo launcher")
                xml=xml.replace(marker,marker+'\n  <arg name="enable_rgb" default="$(optenv CARE_ENABLE_RGB true)" />').replace(child,child+'\n    <arg name="enable_rgb" value="$(arg enable_rgb)" />')
            else:
                marker='<param name="robot_description"'
                if xml.count(marker)!=1:raise ValueError("Unknown robot loader")
                xml=xml.replace(marker,'<arg name="enable_rgb" default="true" />\n  <param if="$(arg enable_rgb)" name="robot_description"').replace("</launch>",'<param unless="$(arg enable_rgb)" name="robot_description" command="/usr/bin/python3 $(find arm_description)/scripts/render_sensor_urdf.py --without-rgb $(arg robot_urdf)" />\n</launch>')
            replace_text(tgt,xml)
        changed.append(f);records[str(f)]=sha(tgt)
    if optimized:
        f=Path("scripts/run_phase_c4_4_verified_regime_smoke.sh");tgt=runtime/f
        replace_text(tgt,patch_recorder_load(tgt.read_text(),partition,isolate));changed.append(f);records[str(f)]=sha(tgt)
        if isolate and partition:
            f=Path("src/egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch");tgt=runtime/f
            source=tgt.read_text()
            if 'deployment_launch.py --role client --' in source:
                replace_text(tgt,preserve_model_mask(source,partition));changed.append(f);records[str(f)]=sha(tgt)
    gases={k:env.get(k,"") for k in ("__GLX_VENDOR_LIBRARY_NAME","__NV_PRIME_RENDER_OFFLOAD","LIBGL_ALWAYS_SOFTWARE","GALLIUM_DRIVER")}
    gases.update(CARE_WINDOW_CLOCK="sim",CARE_WINDOW_CLOCK_DIRECTORY=str(dest),CARE_ENABLE_RGB=str(enable_rgb).lower())
    gz=Path.home()/".gazebo/ogre.log";ogg=gz.stat().st_mtime_ns if gz.exists() else 0
    manifest=dict(files=records,original_watcher_sha256=recorded,ogre_initial_mtime_ns=ogg,requested_renderer=renderer,
                  requested_rgb=enable_rgb,timing_opt=optimized,full_cpu_isolation=isolate,process_affinity=partition,bag_compression="none" if optimized else "bz2",source_robot_sha256=sha(runtime/"src/arm_description/urdf/Arm.urdf"))
    if os.getenv('CARE_ROUND22_PREPARATION')=='true':
        f=Path('scripts/phase_e_window_clock.py');tgt=runtime/f;text=tgt.read_text()
        anchor='        while latest_clock<self.arm_ros_ns+self.duration_ns and not rospy.is_shutdown():\n'
        if text.count(anchor)!=1:raise RuntimeError('Unrecognized terminal observation loop')
        text=text.replace(anchor,anchor+'            import round22_prearm\n            if round22_prearm.poll_stop():\n                window["round22_global_stop"]=True\n                break\n')
        replace_text(tgt,text);changed.append(f);records[str(f)]=sha(tgt)
    save(dest/"runtime_install.json",manifest)
    return dict(changed=changed,environment=gases,manifest=manifest)
