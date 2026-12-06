"""TB2 task deployment. Missing final-build/physical receipts always blocks.

This module is inert until the P3 harness explicitly calls it. It never clears a
retained latch or any global safety stop, and cannot qualify its own build.
"""
import json,os,sys
from pathlib import Path
from round24_common import *

def qualified_build():
    m=OUT/'qualification/TB2_M.json';q=json.loads(m.read_text())
    if q.get('qualified') is not True:raise RuntimeError('Fresh TB2-M validation not qualified')
    final=OUT/'P3/final_build.json';build=json.loads(final.read_text())
    reader=json.loads((OUT/'qualification/TB2_M_reader.json').read_text())
    if reader.get('qualified') is not True or reader.get('online_library_sha256')!=build['actors']['online']['sha256']or reader.get('e_M_sha256')!=sha(OUT/'TB2/e_M.json'):
        raise RuntimeError('Final measured-state M bin reader not independently qualified')
    pending=json.loads((OUT/'qualification/TB2_M_pending21.json').read_text())
    if pending.get('qualified')is not True or pending.get('online_library_sha256')!=build['actors']['online']['sha256']or pending.get('full_pending21_history')is not True or pending.get('e_M_sha256')!=sha(OUT/'TB2/e_M.json'):
        raise RuntimeError('Full pending-command window of final M reader not qualified')
    for role in ('M','S'):
        if build['role_sha256'][role]!=sha(OUT/'TB2'/('e_'+role+'.json')):raise RuntimeError('Frozen TB2 role changed')
    for name,record in build['actors'].items():
        if sha(record['file'])!=record['sha256']:raise RuntimeError('Final P3 actor changed '+name)
        for file,wanted in record.get('source_dependencies',{}).items():
            if sha(file)!=wanted:raise RuntimeError('Final P3 dependency changed '+file)
    receipt=OUT/'qualification/P3.json';passed=json.loads(receipt.read_text())
    if passed.get('qualified') is not True or passed['final_build_sha256']!=sha(final):raise RuntimeError('Stock-chain S2-S4 not qualified on this exact build')
    for name in ('S2','S3','S4'):
        evidence=json.loads((OUT/'qualification'/(name+'.json')).read_text())
        if evidence.get('qualified') is not True or evidence.get('final_build_sha256')!=sha(final):
            raise RuntimeError(name+' does not qualify this exact final build')
    return build

def configure(folder,env,mode):
    if mode not in ('F+M','F+'):raise ValueError('Explicit TB2 mode required')
    build=qualified_build();audit=folder/'brake_audit';(audit/'snapshots').mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
    from shared_stop_latch import create,SharedStopLatch
    from tb1_brake_channel import BrakeChannel
    import tb2_epoch
    latch=folder/'stop.latch'
    if not latch.exists():
        create(latch);tb2_epoch.initialize(latch);channel=BrakeChannel(latch);stop=SharedStopLatch(str(latch),force=True)
        try:
            with stop.guard() as gate:channel.publish(gate,0,[0.]*7)
        finally:channel.close();stop.close()
    else:
        stop=SharedStopLatch(str(latch),force=True)
        try:
            with stop.guard() as gate:
                if gate.words[2] or gate.words[7] or gate.words[24]:raise RuntimeError('Never prepare a used P3 output latch')
        finally:stop.close()
    primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    env.update(CARE_BRAKE_AWARE_SIGNOFF=str(mode=='F+').lower(),CARE_BRAKE_AWARE_MONITOR='true',CARE_STOP_OUTPUT_LATCH='true',CARE_REALTIME_GLOBAL_STOP='true',
        CARE_TB2_INLINE_MONITOR='true',CARE_TB2_INPUT_AUDIT_LOG='true',CARE_TB2_MONITOR_RENEWAL='true',CARE_TB2_WAIT_DIAGNOSTICS='true',CARE_TB2_LOCAL_RECOVERY='true',CARE_STOP_LATCH_FILE=str(latch),
        CARE_TB1_FK_URDF=str(primitive),CARE_TB1_PRIMITIVE_URDF=str(primitive),CARE_TB1_FIXED_MASK=str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),
        CARE_TB1_AUDIT_DIR=str(audit),CARE_TB1_ARM_FILE=str(folder/'monitor_arm.json'),CARE_TB1_READY_FILE=str(folder/'tb2_ready.json'),
        CARE_PHYSICS_TRACE_FILE=str(folder/'physics.bin'),CARE_GLOBAL_STOP_FILE=str(OUT/'online_stop.json'),
        CARE_STOCK_GATE_LIBRARY=build['actors']['stock_gate']['file'],CARE_TB2_ONLINE_LIBRARY=build['actors']['online']['file'],
        CARE_TB2_SUBSCRIBED_FILE=str(folder/'tb2_subscribed.json'),CARE_TB1_MONITOR_BINARY=build['actors']['monitor']['file'],CARE_TB2_FINAL_BUILD=str(OUT/'P3/final_build.json'))
    for role in ('M','S'):
        p=OUT/'TB2'/('e_'+role+'.json');env['CARE_TB2_'+role+'_PARAMETERS']=str(p);env['CARE_TB2_'+role+'_SHA256']=sha(p)
    for name in list(env):
        if name.startswith('CARE_B3_') or name.startswith('CARE_TB1_BENCH_') or name in ('CARE_TB1_PARAMETERS','CARE_TB1_SHA256'):env.pop(name)

def install_actor_runtime(runtime,row):
    if row['stack']!='Fplus':return []
    build=qualified_build();from harness.round11_runtime import put
    files=build['runtime_scripts'];changed=[]
    for relative,record in files.items():
        p=Path(record['file'])
        if sha(p)!=record['sha256']:raise RuntimeError('Frozen P3 script differs '+relative)
        put(runtime,Path(relative),p.read_bytes(),0o755);changed.append(Path(relative))
    save(runtime/'tb2_actor_override.json',dict(files=files,final_build_sha256=sha(OUT/'P3/final_build.json')))
    return changed
