"""Initialize the exact 291-cell prior before any near-field fixture can move the arm."""
import argparse,fcntl,os,time,xmlrpc.client
from pathlib import Path
import numpy as np,yaml
from round12_sensor_preflight import wait_for,map_guard_probe
from round11_layer_probe import default_runtime,setup_env,Processes,NAMES,JOINTS
from round11_host import snapshot,sha,ogre_receipt
from run_round8_regression import STUDY,load,save


def run(root):
    out=root/STUDY/'612_round15/g3';out.mkdir(exist_ok=True,parents=True);rt=default_runtime(root);w=Path(__file__).resolve().parents[2];env=setup_env(rt,out,'hardware',13551)
    receipt=root/STUDY/'612_round14/g/near_fixture/optics_receipt.json';env.update(CARE_NO_RETURN_FREE='true',CARE_TOF_NEAR_GUARD='true',CARE_TRACKING_SAFETY_MARGIN='true',CARE_NO_RETURN_OPTICS_RECEIPT=str(receipt));os.environ.update(env)
    if snapshot(out/'before.json',env,'hardware')['competing_simulators']:raise RuntimeError('Host busy')
    from render_sensor_urdf import render
    robot=out/'render.urdf';robot.write_bytes(render((rt/'src/arm_description/urdf/Arm.urdf').read_bytes(),enable_rgb=False,tof_render_near=.02))
    if sha(robot)!=load(receipt)['robot_sha256']:raise ValueError('Loaded geometry does not match optical receipt')
    fusion=root/'.runtime_tmp/c624_build/fusion_trace/native/tof_fusion_self_filter_node';mapper=root/'.runtime_tmp/c624_build/map_guard_trace/native/confidence_map_node'
    save(out/'inputs.json',dict(robot_sha256=sha(robot),fusion_sha256=sha(fusion),mapper_sha256=sha(mapper),rule='Exact prior before fixture spawn; current sensor evidence afterward'))
    mgr=Processes(out,env,rt)
    try:
        mgr.add('core',['roscore','-p','13551'])
        def online():
            try:return xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getPid('/r15fixture')[0]==1
            except OSError:return False
        wait_for(online,15,'Missing private master')
        mgr.add('world',['roslaunch','arm_description','gazebo_velocity_control.launch','gazebo_gui:=false','use_rviz:=false','use_command_watchdog:=true','apply_initial_joint_overrides:=false','robot_urdf:='+str(robot),'world_file:='+str(rt/'src/arm_description/worlds/maixsense_empty.world')])
        wait_for(lambda:xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getParam('/r15fixture','/use_sim_time')[2] is True,30,'Missing simulation clock')
        import rospy,tf2_ros
        from gazebo_msgs.srv import SpawnModel,DeleteModel,SetModelConfiguration
        from geometry_msgs.msg import Pose
        from sensor_msgs.msg import JointState,Image
        from tf.transformations import quaternion_matrix
        rospy.init_node('round15_guard_fixtures',disable_signals=True)
        cfg=yaml.safe_load((w/'src/care_confidence_map/config/tof_fusion_self_filter.yaml').read_text());rospy.set_param('/tof_fusion_self_filter',cfg);rospy.set_param('/tof_fusion_self_filter/self_filter_urdf_file',str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'));rospy.set_param('/tof_fusion_self_filter/ray_no_return_intrinsics','gazebo_square');mgr.add('fusion',[str(fusion)])
        rospy.wait_for_service('/gazebo/spawn_sdf_model',timeout=40);spawn=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel);remove=rospy.ServiceProxy('/gazebo/delete_model',DeleteModel);set_q=rospy.ServiceProxy('/gazebo/set_model_configuration',SetModelConfiguration)
        rospy.wait_for_message('/care_arm/joint_states',JointState,timeout=45)
        from round14_prior_inputs import TAGS
        buffer=tf2_ros.Buffer();listener=tf2_ros.TransformListener(buffer);expected=np.load(root/STUDY/'612_round14/p1'/TAGS[0]/'native_priors.npz')['small']
        if int(expected.sum())!=291:raise ValueError('Expected full prior has changed')
        records=[];geometry='<geometry><box><size>.06 .06 .08</size></box></geometry>';box='<sdf version="1.6"><model name="round15_near_box"><static>true</static><link name="body"><collision name="box">'+geometry+'</collision><visual name="box">'+geometry+'</visual></link></model></sdf>'
        for label,axial in [('cross_015',.15),('cross_002',.02),('inside_015',.08)]:
            if records:remove('round15_near_box')
            reply=set_q('care_arm','robot_description',list(JOINTS),[0.]*7)
            if not reply.success:raise RuntimeError(reply.status_message)
            time.sleep(.7);frame=rospy.wait_for_message('/'+NAMES[0]+'/tof/depth_raw',Image,timeout=10);transform=buffer.lookup_transform('base_link',frame.header.frame_id,rospy.Time(0),rospy.Duration(3)).transform
            rotation=transform.rotation;R=quaternion_matrix([rotation.x,rotation.y,rotation.z,rotation.w])[:3,:3];center=np.array([transform.translation.x,transform.translation.y,transform.translation.z])+axial*R[:,2];pose=Pose();pose.position.x,pose.position.y,pose.position.z=center;pose.orientation=rotation
            def fixture():
                response=spawn('round15_near_box',box,'',pose,'care_arm::base_link')
                if not response.success:raise RuntimeError(response.status_message)
                time.sleep(.7)
            record=map_guard_probe(root,out,mgr,rt,env,label,pose,buffer,mapper,fixture_setup=fixture,expected_prior=expected)
            states=np.load(out/(label+'_native_states.npz'));overlaps=[]
            # Reproducible 2.5 mm volume quadrature for boundary cubes only.
            delta=(np.arange(20)+.5)*.0025-.025;offset=np.stack(np.meshgrid(delta,delta,delta,indexing='ij'),axis=-1).reshape(-1,3)
            from audit_mount_envelope import replay
            for cell in record['overlap_voxels']:
                local=(replay.COORDS[cell]+offset-center)@R;fraction=float(np.mean(np.all(abs(local)<=np.array([.03,.03,.04]),axis=1)))
                overlaps.append(dict(cell=cell,overlap_volume_fraction=fraction,main_occupied=bool(states['after_main'][cell]==2),strict_occupied=bool(states['after_strict'][cell]==2)))
            record.update(prior_exact=True,boundary_overlap=overlaps,volume_sampling_m=.0025);records.append(record);save(out/'summary.json',dict(placements=records,passed=all(not r[k]['new_free_centers_inside_box'] for r in records for k in ('tracking_evidence','tracking_strict_shadow'))));print(label,record['prior_response'],[(k,len(record[k]['new_free_centers_inside_box'])) for k in ('tracking_evidence','tracking_strict_shadow')],flush=True)
    finally:
        mgr.close();save(out/'cleanup.json',dict(children={n:p.returncode for n,p in mgr.children}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args()
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.workspace)
