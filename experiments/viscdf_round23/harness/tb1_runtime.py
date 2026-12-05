"""F+ only; every actor and parameter must match the eventual P3 receipt."""
import json
import os
from pathlib import Path
from round22_common import OUT,TMP,WORKTREE,F0_SOURCE,STUDY,sha,save

def configure(folder,env):
    parameters=OUT/'TB1/parameters.json';qualified=json.loads((OUT/'qualification/TB1.json').read_text())
    if not qualified.get('qualified') or qualified['parameter_sha256']!=sha(parameters):raise RuntimeError('TB1 parameters not qualified')
    buildfile=OUT/'TB1/actuation_candidate_build.json';build=json.loads(buildfile.read_text())
    if sha(buildfile)!=qualified['actuation_sha256']:raise RuntimeError('Qualified actuation differs')
    for key in ('stock_gate','limiter'):
        if sha(build[key])!=build[key+'_sha256']:raise RuntimeError('TB1 actuation actor changed')
    for path,wanted in build['files'].items():
        if sha(path)!=wanted:raise RuntimeError('TB1 actuation source changed')
    audit=folder/'brake_audit';(audit/'snapshots').mkdir(parents=True,exist_ok=True)
    import sys
    sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
    from shared_stop_latch import create,SharedStopLatch
    from tb1_brake_channel import BrakeChannel
    latch=folder/'stop.latch'
    if not latch.exists():
        create(latch);channel=BrakeChannel(latch);stop=SharedStopLatch(str(latch),force=True)
        with stop.guard() as gate:channel.publish(gate,0,[0.]*7)
        channel.close();stop.close()
    else:
        # Preparation may invoke effective_controls twice. Never reset a
        # retained output latch and never reuse one touched by a live actor.
        stop=SharedStopLatch(str(latch),force=True)
        try:
            with stop.guard() as gate:
                if gate.words[2] or gate.words[7] or gate.words[24]:raise RuntimeError('Used TB1 latch cannot be prepared again')
        finally:stop.close()
    for flag in ('CARE_BRAKE_AWARE_SIGNOFF','CARE_BRAKE_AWARE_MONITOR','CARE_STOP_OUTPUT_LATCH','CARE_REALTIME_GLOBAL_STOP'):env[flag]='true'
    primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    env.update(CARE_STOP_LATCH_FILE=str(latch),CARE_TB1_PARAMETERS=str(parameters),CARE_TB1_SHA256=sha(parameters),
        CARE_TB1_ACTUATION_BUILD=str(buildfile),CARE_STOCK_GATE_LIBRARY=build['stock_gate'],
        CARE_TB1_FK_URDF=str(primitive),CARE_TB1_PRIMITIVE_URDF=str(primitive),
        CARE_TB1_FIXED_MASK=str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),
        CARE_TB1_AUDIT_DIR=str(audit),CARE_TB1_ARM_FILE=str(folder/'monitor_arm.json'),
        CARE_TB1_READY_FILE=str(folder/'tb1_ready.json'),CARE_PHYSICS_TRACE_FILE=str(folder/'physics.bin'),
        CARE_TB1_MONITOR_BINARY=str(TMP/'TB1_native/tb1_monitor_node'),
        CARE_GEOMETRY_LIBRARY=str(TMP/'TB1_native/window_geometry.so'))
    for key in list(env):
        if key.startswith('CARE_B3_') or key.startswith('CARE_TB1_BENCH_'):env.pop(key)

def install_actor_runtime(runtime,row):
    if row['stack']!='Fplus':return []
    from round11_runtime import put
    build=json.loads((OUT/'TB1/actuation_candidate_build.json').read_text());source=Path(build['limiter'])
    if sha(source)!=build['limiter_sha256']:raise RuntimeError('TB1 limiter changed after qualification')
    relative=Path('src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py')
    put(runtime,relative,source.read_bytes(),0o755)
    save(runtime/'tb1_actor_override.json',dict(relative=str(relative),source=str(source),sha256=sha(source),
        base_source_sha256=build['base_limiter_sha256'],actuation_build_sha256=sha(OUT/'TB1/actuation_candidate_build.json')))
    return [relative]
