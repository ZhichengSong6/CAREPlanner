"""Stock-controller identity, historical evidence and live comparison.

Historical ROS launch output abbreviates values; exact parameter values below
are recovered from the SHA-bound frozen configuration, not invented from the
abbreviated display. A live ListControllers/parameter dump is always required.
"""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import os
import struct
import time
from pathlib import Path
from runtime_common import ROOT, WORKTREE, F0_SOURCE, STUDY, OLD, OUT, WINDOWS, JOINTS, sha, save

STOCK='/opt/ros/noetic/lib/libvelocity_controllers.so'
STOCK_SHA='2ea5870637e13d4ae7f17bfea992be95f9f91e577f45ea08b33c0e2c4e7fe7c6'
GAZEBO='/opt/ros/noetic/lib/libgazebo_ros_control.so'
GAZEBO_SHA='41afad298967134d8c48a533a095399db5d075a27477ebe843ff0ec262bf59b8'

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def expected():
    import yaml
    config=F0_SOURCE/'src/arm_description/config/controllers.yaml'
    urdf=F0_SOURCE/'src/arm_description/urdf/Arm.urdf'
    manifest=json.loads((OLD/'c/native_F0.json').read_text())
    for file in (config,urdf):
        rel=str(file.relative_to(F0_SOURCE))
        if sha(file)!=manifest['changed_sources'][rel]:raise RuntimeError('F0 source/configuration changed')
    params=yaml.safe_load(config.read_text())['care_arm']
    plugin=ET.parse(urdf).find('.//plugin[@name="gazebo_ros_control"]')
    if plugin is None:raise RuntimeError('No stock ros_control plugin')
    period=plugin.findtext('controlPeriod')
    return dict(namespace='/care_arm',controllers=[dict(name=n,type=p['type'],state='running',parameters=p)
        for n,p in sorted(params.items())],
        ros_control_plugin=dict(name=plugin.get('name'),filename=plugin.get('filename'),
            robotNamespace=plugin.findtext('robotNamespace'),robotParam=plugin.findtext('robotParam'),
            robotSimType=plugin.findtext('robotSimType','gazebo_ros_control/DefaultRobotHWSim')),
        command_topic='/care_arm/arm_group_velocity_controller/command',
        limiter_rate_hz=100.,joint_state_publish_hz=100.,physics_step_s=.001,physics_max_update_rate_hz=1000.,
        controller_update_period_s=float(period) if period is not None else .001,
        controller_update_period_source='explicit controlPeriod' if period else 'GazeboROSControl default: physics step',
        stock_controller_library_sha256=STOCK_SHA,gazebo_ros_control_library_sha256=GAZEBO_SHA)

def historical():
    value=expected();rows=[]
    for tag in WINDOWS+['c629exg014e'+str(i) for i in (1,2,3)]:
        new=tag in WINDOWS
        archive=OLD/'windows'/tag/'native_original.zip' if new else STUDY/'612_round19/retained'/tag/'native_original.zip'
        attestation=OLD/'windows'/tag/'live_attestation.json' if new else STUDY/'612_round19/fingerprints'/tag/'prearm.json'
        att=json.loads(attestation.read_text())
        loaded=att['nodes']['/gazebo']['sha256'] if new else att['actual_files'].get(STOCK)
        with zipfile.ZipFile(archive) as z:
            gazebo=z.read('logs/gazebo.log').decode(errors='replace')
            tracker=z.read('logs/low_level_tracker.log').decode(errors='replace')
            ready=z.read('logs/common_runner.log').decode(errors='replace')
            match=re.findall(r'\[joint_velocity_rate_limiter\].*?desired=(\S+) actuator=(\S+) rate=([0-9.]+)Hz',tracker)
            startup=[l for l in gazebo.splitlines() if 'Started controllers:' in l]
            if not match or not startup:raise RuntimeError('Historical controller evidence missing '+tag)
            if loaded!=STOCK_SHA or match[0][1]!=value['command_topic'] or float(match[0][2])!=100.:
                raise RuntimeError('Historical binding mismatch '+tag)
            rows.append(dict(tag=tag,archive=str(archive),archive_sha256=sha(archive),
                attestation_sha256=sha(attestation),loaded_stock_sha256=loaded,
                started_controllers=startup,limiter_binding=match[0],
                source_parameter_fingerprint=digest(value),
                runtime_ListControllers_dump_available=False,
                scope='Loaded library + launch/start logs; exact controller parameter values from SHA-bound F0 source configuration'))
    for file,wanted in [(STOCK,STOCK_SHA),(GAZEBO,GAZEBO_SHA)]:
        if sha(file)!=wanted:raise RuntimeError('Installed stock library differs')
    receipt=dict(baseline=value,fingerprint=digest(value),windows=rows,
        historical_cohort_consistent=True,
        historical_limits=['No full controller_manager response/parameter dump was recorded in the six F0 ZIPs. Exact YAML is source-manifest-bound; controller launch values are abbreviated.'],
        qualified=True,live_comparison_required_every_start=True)
    save(OUT/'controller/baseline.json',receipt)
    save(OUT/'qualification/CB.json',dict(qualified=True,fingerprint=receipt['fingerprint'],
         scope='Historical baseline established; every run still requires a fresh live controller receipt.'))
    print(json.dumps(dict(fingerprint=receipt['fingerprint'],windows=len(rows),historical_cohort_consistent=True),indent=2))

def live(output,initialize_node=True,attest_output_gate=True):
    import rospy
    import rosnode
    from controller_manager_msgs.srv import ListControllers
    from gazebo_msgs.srv import GetPhysicsProperties
    if initialize_node:rospy.init_node('round23_controller_identity',anonymous=True,disable_signals=True)
    reference=json.loads((OUT/'controller/baseline.json').read_text());actual=dict(reference['baseline'])
    rospy.wait_for_service('/care_arm/controller_manager/list_controllers',35.)
    deadline=__import__('time').monotonic()+20
    while True:
        controllers=rospy.ServiceProxy('/care_arm/controller_manager/list_controllers',ListControllers)().controller
        if len(controllers)>=len(reference['baseline']['controllers']) and all(c.state=='running' for c in controllers):break
        if __import__('time').monotonic()>deadline:raise RuntimeError('Expected controllers did not start')
        __import__('time').sleep(.05)
    actual['controllers']=[dict(name=c.name,type=c.type,state=c.state,
        parameters=rospy.get_param('/care_arm/'+c.name)) for c in sorted(controllers,key=lambda c:c.name)]
    xml=ET.fromstring(rospy.get_param('/robot_description'))
    plugin=xml.find('.//plugin[@name="gazebo_ros_control"]')
    if plugin is None:raise RuntimeError('Live robot lacks gazebo_ros_control plugin')
    actual['ros_control_plugin']=dict(name=plugin.get('name'),filename=plugin.get('filename'),
        robotNamespace=plugin.findtext('robotNamespace'),robotParam=plugin.findtext('robotParam'),
        robotSimType=plugin.findtext('robotSimType','gazebo_ros_control/DefaultRobotHWSim'))
    physics=rospy.ServiceProxy('/gazebo/get_physics_properties',GetPhysicsProperties)()
    if not physics.success:raise RuntimeError(physics.status_message)
    actual['physics_step_s']=physics.time_step
    actual['physics_max_update_rate_hz']=float(physics.max_update_rate)
    actual['controller_update_period_s']=float(plugin.findtext('controlPeriod',str(physics.time_step)))
    actual['limiter_rate_hz']=float(rospy.get_param('/joint_velocity_rate_limiter/rate'))
    actual['command_topic']=rospy.get_param('/joint_velocity_rate_limiter/output_topic')
    import xmlrpc.client
    lookup=rospy.get_master().lookupNode('/gazebo')
    if lookup[0]!=1:raise RuntimeError('Cannot locate Gazebo node: '+str(lookup))
    uri=lookup[2]
    pid=xmlrpc.client.ServerProxy(uri).getPid('/round23_controller_identity')[2]
    maps=__import__('pathlib').Path(f'/proc/{pid}/maps')
    loaded=maps.read_text()
    for file,key in [(STOCK,'stock_controller_library_sha256'),(GAZEBO,'gazebo_ros_control_library_sha256')]:
        if file not in loaded:raise RuntimeError('Expected stock library not loaded: '+file)
        actual[key]=sha(file)
    if 'libcare_velocity_controller.so' in loaded:raise RuntimeError('Forbidden expiring controller library loaded')
    gate_attestation=None
    if attest_output_gate and os.environ.get('CARE_COMMAND_AUDIT_LOG','false')=='true':
        tb1=os.environ.get('CARE_TB1_ACTUATION_BUILD')
        if os.environ.get('CARE_STOP_OUTPUT_LATCH')=='true' and tb1:
            build=json.loads(Path(tb1).read_text());gate=Path(build['stock_gate']);expected_gate=build['stock_gate_sha256']
        else:
            build=json.loads((OUT/'build/stock_output_gate.json').read_text());gate=Path(build['file']);expected_gate=build['sha256']
        mapped=[line for line in loaded.splitlines() if str(gate) in line]
        if not mapped or any('(deleted)' in line or int(line.split()[4])!=gate.stat().st_ino for line in mapped):
            raise RuntimeError('Stock output gate not mapped from the attested inode')
        if sha(gate)!=expected_gate:raise RuntimeError('Stock output gate fingerprint changed')
        stages={};deadline=time.monotonic()+3
        while True:
            stages={}
            for file in Path(os.environ['CARE_COMMAND_AUDIT_DIR']).glob('commands_cpp_*.bin'):
                data=file.read_bytes();complete=len(data)//120*120
                for offset in range(0,complete,120):
                    record=struct.unpack_from('<8Q7d',data,offset)
                    stages[str(record[4])]=stages.get(str(record[4]),0)+1
            if all(stages.get(str(s),0) for s in (4,6,7)):break
            if time.monotonic()>deadline:raise RuntimeError('Missing real stock callback/update/hardware-write producer evidence: '+str(stages))
            time.sleep(.02)
        gate_attestation=dict(file=str(gate),sha256=sha(gate),stages=stages,
            scope='Real Gazebo interposition activation, not full S2/S3/S4 qualification')
    match=digest(actual)==reference['fingerprint']
    save(output,dict(qualified=match,expected_fingerprint=reference['fingerprint'],actual_fingerprint=digest(actual),
        actual=actual,gazebo_pid=pid,wall_ns=__import__('time').time_ns(),
        output_gate=gate_attestation,
        mismatched_fields=[k for k in actual if actual[k]!=reference['baseline'].get(k)]))
    if not match:raise RuntimeError('Stock controller fingerprint mismatch; launch aborted')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--live-output');a=p.parse_args()
    live(a.live_output) if a.live_output else historical()
