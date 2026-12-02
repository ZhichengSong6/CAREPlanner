"""Measure native stationary evidence cost with G off/on; no planner or motion target."""
import argparse,fcntl,os,re,time,xmlrpc.client
from pathlib import Path
import numpy as np,yaml
from round11_layer_probe import setup_env,Processes,NAMES
from round12_sensor_preflight import wait_for
from round11_host import snapshot
from run_round8_regression import STUDY,load,save,digest

def build_fusion(root):
    import shutil
    import round11_build as build
    from round11_sources import copy_tree
    w=Path(__file__).resolve().parents[2];out=root/STUDY/'612_round16/g4';folder=root/'.runtime_tmp/c626_g4';tree=folder/'tree'
    if not tree.exists():copy_tree(Path(load(root/STUDY/'612_round16/c/native_resume.json')['source_tree']),tree)
    rel='src/care_confidence_map/src/tof_fusion_self_filter_node.cpp';shutil.copy2(w/rel,tree/rel)
    build.TARGETS['tof_fusion_self_filter_node']='care_confidence_map';result=build.compile_target(root,folder,'tof_fusion_self_filter_node')
    save(out/'native.json',dict(file=str(folder/'native/tof_fusion_self_filter_node'),sha256=result['sha256'],source_sha256=digest(tree/rel),scope='Current round16 baseline G1 fusion, standalone stationary evidence-cost experiment only'))

def run(root,guard):
    w=Path(__file__).resolve().parents[2];out=root/STUDY/'612_round16/g4'/('on' if guard else 'off');out.mkdir(parents=True,exist_ok=True)
    rt=root/'.runtime_tmp/c626fv014e1/baseline/fixed/runtime'
    if not rt.exists():raise ValueError('Use complete rebuilt F runtime after task cleanup')
    env=setup_env(rt,out,'hardware',13601 if guard else 13611)
    env.update(CARE_NO_RETURN_FREE='true',CARE_TOF_NEAR_GUARD=str(guard).lower(),CARE_TRACKING_SAFETY_MARGIN='true',CARE_MAP_PIPELINE_DIAGNOSTICS='true')
    env.pop('CARE_NO_RETURN_OPTICS_RECEIPT',None);os.environ.update(env)
    if snapshot(out/'host_before.json',env,'hardware')['competing_simulators']:raise RuntimeError('Shared Gazebo host occupied')
    from render_sensor_urdf import render
    robot=out/'render.urdf';robot.write_bytes(render((rt/'src/arm_description/urdf/Arm.urdf').read_bytes(),enable_rgb=False,tof_render_near=.02 if guard else .15))
    receipt=root/STUDY/('612_round14/g/near_fixture/optics_receipt.json' if guard else '612_round12/a/preflight_clutter/optics_receipt.json')
    if digest(robot)!=load(receipt)['robot_sha256']:raise ValueError('No exact-loaded-URDF eight-head direction receipt for this static configuration')
    env['CARE_NO_RETURN_OPTICS_RECEIPT']=str(receipt);os.environ['CARE_NO_RETURN_OPTICS_RECEIPT']=str(receipt)
    native=load(root/STUDY/'612_round16/g4/native.json');mapper=load(root/STUDY/'612_round16/c/native_resume.json')['binaries']['devel/lib/care_confidence_map/confidence_map_node']['file']
    save(out/'inputs.json',dict(robot_sha256=digest(robot),fusion_sha256=native['sha256'],mapper_sha256=digest(Path(mapper)),near_guard=guard,render_near_m=.02 if guard else .15,software_minimum_m=.15,prior_cells=291,task_targets=False))
    mgr=Processes(out,env,rt)
    try:
        mgr.add('core',['roscore','-p','13601' if guard else '13611'])
        def online():
            try:return xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getPid('/r16g4')[0]==1
            except OSError:return False
        wait_for(online,15,'Private master missing')
        mgr.add('world',['roslaunch','arm_description','gazebo_velocity_control.launch','gazebo_gui:=false','use_rviz:=false','use_command_watchdog:=true','apply_initial_joint_overrides:=false','robot_urdf:='+str(robot),'world_file:='+str(rt/'src/arm_description/worlds/maixsense_empty.world')])
        wait_for(lambda:xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getParam('/r16g4','/use_sim_time')[2] is True,30,'Simulation clock missing')
        import rospy,tf2_ros
        from sensor_msgs.msg import PointCloud2,JointState
        from std_srvs.srv import Trigger
        from valid_ray_node import convert,forward_axis
        from ray_evidence import array
        from monitor_grid_replay import states_from_grid
        rospy.init_node('round16_g4_static',disable_signals=True)
        rospy.wait_for_message('/care_arm/joint_states',JointState,timeout=45)
        fusioncfg=yaml.safe_load((w/'src/care_confidence_map/config/tof_fusion_self_filter.yaml').read_text());fusioncfg['self_filter_urdf_file']=str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');fusioncfg['ray_no_return_intrinsics']='gazebo_square';rospy.set_param('/tof_fusion_self_filter',fusioncfg)
        mgr.add('fusion',[native['file']])
        cfg=yaml.safe_load((root/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text());cfg['confidence_map']['ray_observation_topic']='/r16g4/input';cfg['current_body_prior'].update(geometry_backend='primitive',primitive_urdf_file=str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'));rospy.set_param('/r16g4_map',cfg)
        grids={s:[] for s in ('tracking_evidence','tracking_strict_shadow')}
        subscribers=[rospy.Subscriber('/r16g4/'+s,PointCloud2,lambda m,k:grids[k].append((m.header.stamp.to_nsec(),states_from_grid(m))),callback_args=s,queue_size=10,buff_size=2**24) for s in grids]
        pub=rospy.Publisher('/r16g4/input',PointCloud2,queue_size=1)
        topics=['/care_planner/confidence_map/'+s for s in ('points','tracking_evidence','tracking_strict_shadow','query','query_snapshot','refresh_body_prior','deactivate_body_prior')]
        mgr.add('mapper',[mapper,'__name:=r16g4_map']+[topic+':=/r16g4/'+topic.rsplit('/',1)[1] for topic in topics])
        rospy.wait_for_service('/r16g4/refresh_body_prior',timeout=15);proxy=rospy.ServiceProxy('/r16g4/refresh_body_prior',Trigger)
        def prior():
            reply=proxy();return reply if reply.success and 'skipped_samples=0' in reply.message else None
        reply=wait_for(prior,10,'Measured complete prior missing')
        expected=np.load(root/STUDY/'612_round14/p1/c623xf1014e1retry2/native_priors.npz')['small']
        wait_for(lambda:all(v and int((v[-1][1]==1).sum())==291 for v in grids.values()) and pub.get_num_connections(),10,'Native grids not ready')
        if any(not np.array_equal(v[-1][1]==1,expected) for v in grids.values()):raise ValueError('Not exact291-cell prior')
        buffer=tf2_ros.Buffer();listener=tf2_ros.TransformListener(buffer);time.sleep(.5)
        arm=rospy.Time.now().to_nsec();end=arm+5_300_000_000;counts=np.zeros((8,3),np.int64);packets=[];tf_failures=0
        deadline=time.monotonic()+30
        while rospy.Time.now().to_nsec()<end:
            if time.monotonic()>deadline:raise RuntimeError('Stationary simulation clock stopped')
            raw=rospy.wait_for_message('/care_planner/perception/tof_ray_observations',PointCloud2,timeout=5);rays=array(raw)
            source=rays['source_stamp_sec'].astype(np.int64)*10**9+rays['source_stamp_nsec']
            if source.min()<arm:continue
            axes=np.zeros((len(rays),3))
            try:
                for head in range(8):
                    use=rays['sensor_id']==head
                    if not use.any():continue
                    i=np.flatnonzero(use)[0];transform=buffer.lookup_transform('base_link',NAMES[head]+'_tof_link',rospy.Time(int(rays['source_stamp_sec'][i]),int(rays['source_stamp_nsec'][i])),rospy.Duration(.2)).transform;axes[use]=forward_axis(transform.rotation)
                    delta=np.column_stack([rays[s][use]-rays['origin_'+s][use] for s in 'xyz']);depth=delta@axes[i];counts[head]+=[int(use.sum()),int((rays['hit'][use]==2).sum()),int(((rays['hit'][use]!=0)&(depth<.15)).sum())]
            except tf2_ros.TransformException:
                tf_failures+=1;continue
            valid=convert(raw,axes,no_return_free=True);pub.publish(valid);packets.append(dict(source_ns=raw.header.stamp.to_nsec(),publish_ns=rospy.Time.now().to_nsec(),raw_rays=raw.width,valid_rays=valid.width))
            if len(packets)==1:np.savez_compressed(out/'first_packet.npz',raw=rays,validated=array(valid))
        values={}
        for s,records in grids.items():
            values[s]={}
            for sec in (.5,1.,5.):
                candidates=[r for r in records if r[0]<=arm+round(sec*1e9)]
                if not candidates:raise ValueError('Missing grid before checkpoint')
                stamp,state=candidates[-1];values[s][str(sec)]=dict(map_ns=stamp,free=int((state==1).sum()),occupied=int((state==2).sum()))
        save(out/'summary.json',dict(guard=guard,arm_ns=arm,prior_response=reply.message,free=values,head_counts=counts.tolist(),packets=packets,tf_failures=tf_failures,
             scope='Native Gazebo finite/no-return rays, native mapper, exact291-cell prior, post-arm source stamps only; stationary at zero joints, no task target'))
    finally:
        mgr.close();save(out/'cleanup.json',dict(children={name:p.returncode for name,p in mgr.children}))
    text=(out/'mapper.log').read_text(errors='replace');rows=re.findall(r'\[NEAR_GUARD_COUNTS\] source_ns=(\d+) head=(\d+) rays=(\d+) denied=(\d+) strict_denied=(\d+)',text);tot=np.zeros((8,3),np.int64)
    for stamp,head,rays,denied,strict in rows:
        if int(stamp)>=arm:tot[int(head)]+=[int(rays),int(denied),int(strict)]
    s=load(out/'summary.json');s['guard_counts']=tot.tolist();save(out/'summary.json',s);print('G4',guard,s['free'],'guard',tot.sum(axis=0).tolist(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--guard',choices=['off','on']);p.add_argument('--build-only',action='store_true');a=p.parse_args()
    if os.getenv('CARE_G4_STATIC_DIAGNOSTIC')!='true':raise RuntimeError('Static diagnostic defaults off')
    if a.build_only:build_fusion(a.workspace);raise SystemExit(0)
    if not a.guard:p.error('--guard required unless building only')
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (a.workspace/STUDY/'612_round16/online_stop.json').exists():raise RuntimeError('Online stop active')
        run(a.workspace,a.guard=='on')
