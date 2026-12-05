"""Full frozen node instance for the S3 measured-origin smoothing race."""
import copy,json,sys,time
from xml.etree import ElementTree as ET
from round24_common import *

def prepare(bench):
    import rospy,yaml
    from trajectory_msgs.msg import JointTrajectory
    from roslaunch.substitution_args import resolve_args
    from roslaunch.loader import convert_value
    old=getattr(bench,'smoothing_actor',None)
    if old is not None and old.poll()is None:return bench.smoothing_pub,bench.smoothing_root,old.pid
    launch=F0_SOURCE/'src/egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch'
    cfg=F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml'
    root=bench.trial/'smoothing';root.mkdir();(root/'evidence').mkdir();document=ET.parse(launch).getroot()
    overrides=dict(config_file=str(cfg),geometry_backend='primitive',vbc_geometry_backend='primitive',
        primitive_urdf_file=str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        smooth_handoff_enabled='true',probe_single_flight_enabled='true',repair_prefix_verification_enabled='true',
        final_executable_gcdf_enabled='true',committed_continuation_enabled='false',execution_audit_stream_enabled='true',
        cycle_recovery_enabled='true',vbc_swept_volume_margin_m='0.02',execution_vbc_swept_volume_margin_m='0.02',
        execution_gcdf_hard_margin='0.01',repair_execution_prefix_s='0.25',
        committed_trajectory_topic='/care_planner/execution/committed_trajectory',rejection_snapshot_dir=str(root/'rejections'))
    reference=ROOT/'.runtime_tmp/c633lsan002e1retry3/baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime/phase_e_goal_002_live_c633lsan002e1retry3/run/runtime_semantics.txt'
    semantics=dict(line.split('=',1)for line in reference.read_text().splitlines()if'='in line)
    for name in('vbc_swept_volume_margin_m','execution_vbc_swept_volume_margin_m','execution_gcdf_hard_margin','fixed_start_recovery_enabled','fixed_start_rebase_reaudit_enabled','summary_state_clock_coherent'):
        overrides[name]=semantics[name]
    overrides['raw_mpc_trajectory_topic']=semantics['raw_planner_topic']
    overrides['commit_pipeline_candidate_topic']=semantics['commit_pipeline_candidate_topic']
    args=dict(overrides);pending=list(document.findall('arg'))
    while pending:
        remaining=[]
        for item in pending:
            name=item.get('name')
            if name in args:continue
            value=item.get('value',item.get('default'))
            if value is None:raise RuntimeError('Required frozen launch argument missing '+name)
            try:args[name]=resolve_args(value,context={'arg':args})
            except Exception:remaining.append(item)
        if len(remaining)==len(pending):raise RuntimeError('Frozen launch argument dependency cannot resolve '+str([p.get('name')for p in remaining]))
        pending=remaining
    node=next(n for n in document.findall('node')if n.get('name')=='optimized_trajectory_continuity')
    parameters={}
    for item in node.findall('rosparam'):
        if item.get('command')=='load':parameters.update(yaml.safe_load(__import__('pathlib').Path(resolve_args(item.get('file'),context={'arg':args})).read_text()))
        else:parameters[item.get('param')]=yaml.safe_load(item.text)
    for item in node.findall('param'):
        parameters[item.get('name')]=convert_value(resolve_args(item.get('value'),context={'arg':args}),item.get('type','auto'))
    rospy.set_param('/optimized_trajectory_continuity',parameters)
    save(root/'parameters.json',dict(parameters=parameters,frozen_launch_sha256=sha(launch),frozen_config_sha256=sha(cfg),actual_frozen_runtime_semantics_sha256=sha(reference),resolved_overrides=overrides,
        scope='S3 upstream fixture injection at the exact frozen rebase/publish methods. Frozen smoothing limits and20Hz timer; native GCDF/admission flags retained. Not a replay or test of SCP planning decisions.'))
    extra=dict(CARE_S3_SMOOTH_ROOT=str(root),ROOT_OUT=str(root/'evidence'),CARE_TB2_FINAL_BUILD=str(OUT/'P3/final_build.json'))
    custom=[ROOT/'devel/.private'/name/'lib/python3/dist-packages'for name in('care_confidence_map','care_collision_cdf','egocentric_arm_planner')]
    extra['PYTHONPATH']=':'.join(map(str,custom))+':'+bench.env.get('PYTHONPATH','')
    actor=bench.spawn('S3_exact_production_smoother',['/usr/bin/python3',str(WORKTREE/'experiments/viscdf_round24/s3_smoothing_actor.py')],extra);bench.actors.append(actor)
    bench.samples.wait(lambda:(root/'ready.json').exists()or actor.poll()is not None,25,'Exact frozen smoothing node ready')
    if actor.poll()is not None:raise RuntimeError('Full frozen smoothing node failed to initialize')
    ready=json.loads((root/'ready.json').read_text())
    expected=bench.final['runtime_scripts']['src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py']['sha256']
    if ready['source_sha256']!=expected or ready['native_timer_rate_hz']!=20.:raise RuntimeError('Production smoother identity/timer differs')
    pub=rospy.Publisher('/tb2_bench/smoothing_fixture',JointTrajectory,queue_size=1)
    bench.samples.wait(lambda:pub.get_num_connections()>0,15,'Real smoothing fixture subscriber')
    bench.smoothing_actor=actor;bench.smoothing_pub=pub;bench.smoothing_root=root
    return pub,root,actor.pid
