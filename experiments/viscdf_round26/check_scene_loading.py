"""Paused Gazebo model-parser check for authorized frozen layouts; no arm or planner.

Only static scene boxes are spawned and verified in the identical empty-world
baseline, then removed. This is the user's load-only facility check, not a task
window, calibration, or evidence of reaching. No motion publisher is created.
"""
import json,os,signal,socket,subprocess,time
from pathlib import Path
from xml.etree import ElementTree as ET
from runtime_common import *

def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]

def stop(p):
    if p.poll()is not None:return
    os.killpg(p.pid,signal.SIGINT)
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()

def run():
    from start_gate import check
    from disk_accounting import watch,wait_ready
    manifest=OUT/'GEN/final_manifest.json';data=json.loads(manifest.read_text());manifest_sha256=sha(manifest)
    from revision_a import manifest_ids
    ids=manifest_ids(data,manifest_sha256)
    if not all(r['feasible']for r in data['scenes']):raise RuntimeError('All frozen feasibility witnesses must exist before loading')
    folder=OUT/'GEN'/('loading_'+str(time.time_ns()));folder.mkdir()
    watch('GEN_load_only',folder);wait_ready();gate=check('GEN_load_only')
    if not gate['allowed']:raise RuntimeError(str(gate['reasons']))
    save(folder/'start_gate.json',gate)
    rosport=port();uri='http://127.0.0.1:'+str(rosport);env=dict(os.environ,ROS_MASTER_URI=uri,ROS_IP='127.0.0.1',GAZEBO_MASTER_URI='http://127.0.0.1:'+str(port()),ROS_HOME=str(folder/'ros'),ROS_LOG_DIR=str(folder/'roslog'),GAZEBO_MODEL_DATABASE_URI='',TMPDIR=str(TMP))
    for k in ('ROS_HOSTNAME','DISPLAY','LD_PRELOAD'):env.pop(k,None)
    os.environ.update(env);children=[];logs=[]
    def spawn(name,args):
        f=(folder/(name+'.log')).open('wb');logs.append(f);p=subprocess.Popen(args,env=env,stdout=f,stderr=f,start_new_session=True);children.append(p);return p
    try:
        spawn('master',['roscore','-p',str(rosport)])
        from xmlrpc.client import ServerProxy
        deadline=time.monotonic()+20
        while True:
            try:ServerProxy(uri).getPid('/round25_gen_loading');break
            except OSError:
                if time.monotonic()>deadline:raise
                time.sleep(.05)
        ServerProxy(uri).setParam('/round25_gen_loading','/use_sim_time',True)
        world=F0_SOURCE/'src/arm_description/worlds/maixsense_empty.world'
        spawn('gazebo',['gzserver','--pause','-s','/opt/ros/noetic/lib/libgazebo_ros_api_plugin.so',str(world)])
        import rospy
        from gazebo_msgs.srv import SpawnModel,DeleteModel,GetModelState,GetWorldProperties,SetModelState
        from gazebo_msgs.msg import ModelState
        from geometry_msgs.msg import Pose
        rospy.init_node('round25_gen_loading',disable_signals=True);rospy.wait_for_service('/gazebo/spawn_sdf_model',60)
        add=rospy.ServiceProxy('/gazebo/spawn_sdf_model',SpawnModel);delete=rospy.ServiceProxy('/gazebo/delete_model',DeleteModel);state=rospy.ServiceProxy('/gazebo/get_model_state',GetModelState);properties=rospy.ServiceProxy('/gazebo/get_world_properties',GetWorldProperties)
        set_state=rospy.ServiceProxy('/gazebo/set_model_state',SetModelState)
        baseline_models=set(properties().model_names);receipts=[]
        baseline_world=ET.tostring(ET.parse(world).getroot())
        for row in data['scenes']:
            source=Path(row['world_file'])
            if sha(source)!=row['scene_sha256']:raise RuntimeError('Scene changed after generation')
            common=ET.parse(source)
            for model in list(common.findall('world/model')):
                if not model.get('name','').startswith('generated_box_'):raise RuntimeError('Unexpected world modification')
                common.find('world').remove(model)
            if ET.tostring(common.getroot())!=baseline_world:raise RuntimeError('Generated common world differs from the actual frozen baseline')
            parsed=subprocess.run(['gz','sdf','-k',str(source)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
            if parsed.returncode or'[Err]'in parsed.stdout or'Error Code'in parsed.stdout:raise RuntimeError('Gazebo rejected full world SDF: '+parsed.stdout)
            models=ET.parse(source).findall('world/model');names=[];observed=[]
            for model in models:
                if not model.get('name','').startswith('generated_box_'):raise RuntimeError('Unexpected generated scene model')
                name='scene_%02d_'%row['index']+model.get('name');model.set('name',name);xml='<sdf version="1.6">'+ET.tostring(model,encoding='unicode')+'</sdf>'
                wanted=list(map(float,model.findtext('pose').split()))[:3]
                model.find('pose').text='0 0 0 0 0 0'
                xml='<sdf version="1.6">'+ET.tostring(model,encoding='unicode')+'</sdf>'
                initial_pose=Pose();initial_pose.orientation.w=1.
                initial_pose.position.x,initial_pose.position.y,initial_pose.position.z=wanted
                answer=add(name,xml,'',initial_pose, 'world')
                if not answer.success:raise RuntimeError('Gazebo refused model '+name+': '+answer.status_message)
                names.append(name);actual=state(name,'world')
                if not actual.success:raise RuntimeError('Spawned geometry not readable')
                got=[getattr(actual.pose.position,k) for k in ('x','y','z')]
                initial_got=got[:];initial_error=max(abs(a-b) for a,b in zip(wanted,got));pose_corrected=False
                # Retain the exact frozen layout. Some spawn implementations
                # round the supplied pose while converting it to SDF text.
                # SetModelState transports doubles directly; keep the original
                # strict tolerance instead of accepting a shifted scene.
                if initial_error>1e-8:
                    exact=ModelState();exact.model_name=name;exact.reference_frame='world';exact.pose=initial_pose
                    reply=set_state(exact)
                    if not reply.success:raise RuntimeError('Exact static scene pose rejected: '+reply.status_message)
                    actual=state(name,'world')
                    if not actual.success:raise RuntimeError('Exact static scene pose not readable')
                    got=[getattr(actual.pose.position,k) for k in ('x','y','z')];pose_corrected=True
                proof=dict(model=name,wanted_position=wanted,spawn_position=initial_got,spawn_max_error_m=initial_error,
                           direct_double_pose_set=pose_corrected,position=got,final_max_error_m=max(abs(a-b)for a,b in zip(wanted,got)),loaded=True)
                save(folder/('%02d_%s_pose.json'%(row['index'],model.get('name'))),proof)
                if proof['final_max_error_m']>1e-8:raise RuntimeError('Gazebo pose differs from scene: '+str(proof))
                observed.append(proof)
            if len(names)!=row['obstacle_count']:raise RuntimeError('Scene lost an obstacle')
            current=set(properties().model_names)
            if current!=baseline_models|set(names):raise RuntimeError('Unexpected overlapping scene models')
            receipt=dict(index=row['index'],seed=row['seed'],scene_sha256=row['scene_sha256'],loaded=True,models=observed,paused=True,benchmark_arm_messages=0,planner_motion_commands=0,
                complete_world_SDF_parser_passed=True,parser_output=parsed.stdout,common_world_bitwise_ET_equal=True,common_world_source_sha256=sha(world))
            save(folder/('%02d.json'%row['index']),receipt);receipts.append(receipt)
            for name in names:
                if not delete(name).success:raise RuntimeError('Could not unload '+name)
            if set(properties().model_names)!=baseline_models:raise RuntimeError('Previous layout remained loaded')
            print('GEN Gazebo load',row['index'],'PASS',len(names),'boxes; no arm',flush=True)
        if sha(manifest)!=manifest_sha256:raise RuntimeError('Frozen scene manifest changed during load-only verification')
        save(OUT/'GEN/loading.json',dict(qualified=True,rows=receipts,manifest_sha256=manifest_sha256,
            frozen_manifest_unchanged=True,formal_start_counted=False,nonformal_start_counted=False,no_robot_or_motion_controller_created=True,method='Gazebo checks every complete world file with gz sdf -k. Its common world XML equals the actual loaded frozen baseline after stripping only generated boxes. Paused Gazebo loads those exact static SDF models, corrects spawn serialization pose loss through the double-valued SetModelState service, verifies exact names/poses and unloads between layouts; no arm. Loading status belongs only to this receipt; the frozen scene manifest is never rewritten.'))
    finally:
        for p in reversed(children):stop(p)
        marker=('ROS_LOG_DIR='+str(folder/'roslog')).encode();master=('ROS_MASTER_URI='+uri).encode();remaining=[]
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                environment=(proc/'environ').read_bytes().split(b'\0');pid=int(proc.name)
                if pid!=os.getpid() and marker in environment and master in environment:
                    os.kill(pid,signal.SIGTERM);remaining.append(pid)
            except (OSError,PermissionError):pass
        save(folder/'cleanup.json',dict(owned_descendants_signaled=remaining,ownership='Exact private ROS_MASTER_URI AND ROS_LOG_DIR'))
        for f in logs:f.close()

if __name__=='__main__':
    with allocation('Gazebo scene load-only facility'):run()
