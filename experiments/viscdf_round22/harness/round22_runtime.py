"""Round22 diagnostic launch/recording hooks; no612 planner is installed."""
import json
import os
from pathlib import Path
import shutil
import sys
from xml.etree import ElementTree as ET
from round22_common import ROOT,WORKTREE,F0_SOURCE,OUT,STUDY,SWITCHES,sha,save


def install(root,runtime,row,controls):
    tag=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).name;folder=OUT/'windows'/tag;folder.mkdir(parents=True,exist_ok=True)
    (folder/'brake_audit/snapshots').mkdir(parents=True,exist_ok=True);(folder/'viscdf_audit').mkdir(exist_ok=True)
    sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
    from shared_stop_latch import create,WORDS
    latch=folder/'stop.latch'
    if not latch.exists():create(latch)
    elif WORDS.unpack(latch.read_bytes())[2] or (latch.with_name(latch.name+'.events.bin').exists() and latch.with_name(latch.name+'.events.bin').stat().st_size):
        raise RuntimeError('Never reset/reuse a live or latched experiment output gate')
    plus=row['stack']=='Fplus';env=controls['environment']
    env.update({name:str(plus).lower() for name in SWITCHES})
    # Round23 correction: preserve F0's analytical FOV/LOS filtering in every
    # formal mode. Learned-only search remains an independent future ablation.
    env['CARE_VISCDF_ONLY_VIEW_SEARCH']='false'
    env.update(CARE_STOP_LATCH_FILE=str(latch),CARE_GLOBAL_STOP_FILE=str(OUT/'global_stop.json'),
        CARE_B3_ARM_FILE=str(folder/'monitor_arm.json'),CARE_PHYSICS_TRACE_FILE=str(folder/'physics.bin'),
        CARE_B3_TABLE=str(OUT/'B3/brake_table_B3.json'),CARE_B3_SHA256=sha(OUT/'B3/brake_table_B3.json'),
        CARE_B3_FIXED_MASK=str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),
        CARE_B3_FK_URDF=str(runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        CARE_B3_PRIMITIVE_URDF=str(runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        CARE_B3_AUDIT_DIR=str(folder/'brake_audit'),CARE_VISCDF_AUDIT_DIR=str(folder/'viscdf_audit'),
        CARE_ROUND22_WINDOW_DIR=str(folder),CARE_ROUND22_STACK=row['stack'],CARE_ROUND22_NATIVE_MANIFEST=os.environ['CARE_ROUND11_NATIVE_BUILD'],
        CARE_ROUND22_MONITOR_BINARY=str(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/brake_safety_monitor_b3_node'),
        CARE_WINDOW_TARGET_SIM_S=str(row['window_sim_s']),CARE_TRACKING_GRID_DIAGNOSTICS='true',
        CARE_IMMUTABLE_MAP_SNAPSHOT='true',CARE_AUDIT_SNAPSHOT_VERSIONS='true',CARE_AUDIT_SNAPSHOT_RECORD='true',
        CARE_AUDIT_SNAPSHOT_PREFIX=str(folder/'float_map'),CARE_POINTCLOUD_DIRECTION_TABLE='false',
        CARE_NO_RETURN_OPTICS_RECEIPT=str(STUDY/'612_round19/xf/exact_g1_optics/optics_receipt.json'),
        CARE_MONITOR_PREDICTION_FIX='false',CARE_DIAGNOSTIC_RUN='true',
        CARE_HOLD_REENTRY='false',CARE_TASK_ATTEMPT_TRACE='false',CARE_PLAN_PHASE_TRACE='false',
        CARE_CONSTRAINT_MULTIPLIERS='false',CARE_TASK_FAILURE_CAPTURE='false')
    # Reuse the observer that hashes modules; never import612 policy modules.
    harness=Path(__file__).resolve().parent;archive=ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'
    env['PYTHONPATH']=':'.join([str(harness),str(archive),str(ROOT/'.worktrees/online-planner-612/scripts'),os.environ.get('PYTHONPATH','')])
    scenesfile=runtime.parent/'scenes.json';scenes=json.loads(scenesfile.read_text());source=Path(scenes['configurations'][row['scene']]['world'])
    before=ET.parse(source);after=ET.ElementTree(ET.fromstring(ET.tostring(before.getroot())))
    world=after.find('world');plugin=ET.SubElement(world,'plugin',dict(name='round22_readonly_physics',filename=str(ROOT/'.runtime_tmp/viscdf_round22/libround22_physics.so')))
    ET.SubElement(plugin,'trace_file').text=str(folder/'physics.bin')
    dest=runtime/'outputs'/('round22_'+row['scene']+'.world');dest.parent.mkdir(exist_ok=True);after.write(dest)
    world.remove(plugin)
    if ET.tostring(after.getroot())!=ET.tostring(before.getroot()):raise RuntimeError('Readonly world observer changed physical SDF')
    scenes['configurations'][row['scene']].update(world=str(dest),world_sha256=sha(dest));save(scenesfile,scenes)
    save(folder/'world_observer.json',dict(source_world=str(source),source_world_sha256=sha(source),instrumented_world=str(dest),
        instrumented_world_sha256=sha(dest),physical_world_unchanged=True,robot_and_camera_source_unchanged=True,
        observer_sha256=sha(ROOT/'.runtime_tmp/viscdf_round22/libround22_physics.so')))
    save(folder/'effective_controls.json',env)


def install_goal_observer(runtime,row):
    from round11_runtime import put
    # Round23: safety switches must NEVER select another controller. The
    # stock controller is independently attested; no expiring/watchdog mode.
    entry=Path('scripts/run_phase_c4_4_verified_regime_smoke.sh')
    shell=(runtime/entry).read_text();anchor='ACTUATOR_COMMAND_WATCHDOG="${ACTUATOR_COMMAND_WATCHDOG:-false}"\n'
    if shell.count(anchor)!=1:raise RuntimeError('Unrecognized actuator selection point')
    shell=shell.replace(anchor,anchor+'if [[ "${ACTUATOR_COMMAND_WATCHDOG}" != "false" ]]; then echo "Round23 requires the F0 stock controller" >&2; exit 2; fi\n')
    put(runtime,entry,shell.encode(),0o755)
    rel=Path('scripts/wait_for_phase_d_goal.py');body=(runtime/rel).read_text();anchor='    args = ap.parse_args()\n'
    if body.count(anchor)!=1:raise RuntimeError('Unrecognized frozen goal watcher arguments')
    body=body.replace(anchor,anchor+'    args.timeout_s = float(os.environ["CARE_WINDOW_TARGET_SIM_S"])\n')
    anchor='            arm_pub = prepare_arm(args.required_recorder'
    if body.count(anchor)!=1:raise RuntimeError('Unrecognized frozen prearm point')
    body=body.replace(anchor,'            import round22_prearm\n            round22_prearm.prearm()\n'+anchor)
    anchor='    while not rospy.is_shutdown():\n'
    if body.count(anchor)!=1:raise RuntimeError('Unrecognized frozen goal loop')
    body=body.replace(anchor,anchor+'        if round22_prearm.poll_stop():\n            scene_guard_abort = dict(reason="round22_global_stop")\n            break\n')
    # Module name must also exist before a pre-arm diagnostic loop runs.
    body=body.replace('    args = ap.parse_args()\n','    import round22_prearm\n    args = ap.parse_args()\n')
    put(runtime,rel,body.encode(),0o755)
    for name,source in [('round22_prearm.py',WORKTREE/'experiments/viscdf_round22/harness/round22_prearm.py'),
                        ('shared_stop_latch.py',WORKTREE/'src/egocentric_arm_planner/scripts/shared_stop_latch.py'),
                        ('round22_start_gate.py',WORKTREE/'src/egocentric_arm_planner/scripts/round22_start_gate.py')]:
        put(runtime,Path('scripts')/name,source.read_bytes(),0o644)
    return [entry,rel,Path('scripts/round22_prearm.py'),Path('scripts/shared_stop_latch.py'),Path('scripts/round22_start_gate.py')]
