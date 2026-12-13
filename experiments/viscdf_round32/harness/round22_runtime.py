"""Round25 deployment hooks, reused F0 launcher plumbing in a private tree."""
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET
from round22_common import ROOT,WORKTREE,OUT,STUDY,TMP,SWITCHES,sha,save

def install(root,runtime,row,controls):
    tag=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).name;folder=OUT/'windows'/tag;folder.mkdir(parents=True,exist_ok=True)
    for name in ('command_audit','map_use_audit','model_payload_audit','viscdf_audit','sensor_write_audit'):(folder/name).mkdir(exist_ok=True)
    env=controls['environment'];env.update({key:'false' for key in SWITCHES})
    env['CARE_DEPLOYMENT_SMOKE']=str(bool(row.get('deployment_smoke'))).lower()
    # Passive recorder only. Never modify the frozen actor tree.
    from round11_runtime import put
    put(runtime,Path('scripts/static_scene_monitor.py'),(WORKTREE/'experiments/viscdf_round32/static_scene_monitor_multi.py').read_bytes(),0o755)
    recorded=True
    mode=row['report_stack']
    for key in ('CARE_VISCDF_AUDIT_LOG','CARE_COMMAND_AUDIT_LOG','CARE_MAP_USE_AUDIT_LOG'):env[key]=str(recorded).lower()
    env.update(CARE_AV_NO_VIEW_SEARCH=str(mode=='AV-N').lower(),CARE_AV_ANALYTIC_SCORE=str(mode=='AV-A').lower(),
        CARE_AV_RANDOM_VIEW=str(mode in('AV-R','AV-RG','AV-O3S','EtP','Cand-AV-R','Cand-AV-O3S')).lower(),
        CARE_AV_GEOMETRIC_GUIDANCE=str(mode in('AV-G','AV-RG','EtP','Cand-AV-G')).lower(),
        CARE_AV_O3S_ENABLED='false',
        CARE_ETP_BASELINE=str(mode=='EtP').lower(),
        CARE_AV_SCOPE_VERSION='2',
        CARE_SENSOR_WRITE_AUDIT_LOG='true',CARE_SENSOR_WRITE_AUDIT_DIR=str(folder/'sensor_write_audit'),
        CARE_ROUND25_STACK=mode,CARE_BACKEND_AUDIT_FILE=str(folder/'viscdf_audit/backend.jsonl'))
    env.update(CARE_MODEL_PAYLOAD_AUDIT_LOG=str(recorded and row['model_payload_audit']).lower(),
        CARE_REHEARSAL_KIND=str(row.get('rehearsal','')),
        CARE_VISCDF_ONLY_VIEW_SEARCH='false',ACTUATOR_COMMAND_WATCHDOG='false',
        CARE_COMMAND_AUDIT_DIR=str(folder/'command_audit'),CARE_MAP_USE_AUDIT_DIR=str(folder/'map_use_audit'),
        CARE_MODEL_PAYLOAD_AUDIT_DIR=str(folder/'model_payload_audit'),CARE_VISCDF_AUDIT_DIR=str(folder/'viscdf_audit'),
        CARE_GLOBAL_STOP_FILE=str(OUT/'online_stop.json'),CARE_ROUND25_WINDOW_DIR=str(folder),
        CARE_FIXED_MASK_FILE=str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),
        CARE_GEOMETRY_LIBRARY=str(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so'),
        CARE_GEOMETRY_URDF=str(runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        CARE_WINDOW_TARGET_SIM_S='60',CARE_TRACKING_GRID_DIAGNOSTICS='true',
        CARE_IMMUTABLE_MAP_SNAPSHOT='true',CARE_AUDIT_SNAPSHOT_VERSIONS='true',CARE_AUDIT_SNAPSHOT_RECORD='true',
        CARE_AUDIT_SNAPSHOT_PREFIX=str(folder/'float_map'),CARE_POINTCLOUD_DIRECTION_TABLE='false',
        CARE_NO_RETURN_OPTICS_RECEIPT=str(STUDY/'612_round19/xf/exact_g1_optics/optics_receipt.json'),
        CARE_MONITOR_PREDICTION_FIX='false',CARE_DIAGNOSTIC_RUN='true',
        CARE_HOLD_REENTRY='false',CARE_TASK_ATTEMPT_TRACE='false',CARE_PLAN_PHASE_TRACE='false',
        CARE_CONSTRAINT_MULTIPLIERS='false',CARE_TASK_FAILURE_CAPTURE='false',
        CARE_P2_OCCUPIED_METRIC_QP='false',
        CARE_F3B_GUIDANCE_ENABLED='false',
        CARE_STOCK_GATE_LIBRARY=json.loads((OUT/'build/stock_output_gate.json').read_text())['file'])
    env.pop('CARE_F3B_TRACE_FILE',None)
    env.pop('CARE_AV_O3S_K',None)
    env.pop('CARE_ETP_NATIVE_CACHE',None)
    if row['stack']=='Fplus':raise RuntimeError('TB3 has no qualified method; F+M deployment forbidden')
    # Only old deployment/clock/identity plumbing is imported. Never install
    # or run the archived612 planning policy, model search, or its windows.
    harness=Path(__file__).resolve().parent;old=WORKTREE/'experiments/viscdf_round22/harness'
    archive=ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'
    env['PYTHONPATH']=':'.join([str(harness),str(harness.parent),str(old),str(archive),
        str(ROOT/'.worktrees/online-planner-612/scripts'),os.environ.get('PYTHONPATH','')])
    scenesfile=runtime.parent/'scenes.json';scenes=json.loads(scenesfile.read_text());source=Path(scenes['configurations'][row['scene']]['world'])
    if row.get('generated_scene_index')is not None:
        source=Path(row['generated_world'])
        if sha(source)!=row['generated_world_sha256']:raise RuntimeError('Fixed generated world changed')
        if not row.get('GEN_C_passed'):raise RuntimeError('Generated prior/voxel checks not passed')
        from scene_schema import generated
        normalized=generated(source,sha(source),row['generated_obstacles']);obstacles=normalized['obstacles']
        scenes['configurations'][row['scene']]=normalized
        env.update(CARE_GENERATED_SCENE_INDEX=str(row['generated_scene_index']),CARE_GENERATED_SCENE_RECEIPT=str(folder/'generated_scene_binding.json'))
        save(folder/'generated_scene_binding.json',dict(index=row['generated_scene_index'],world=str(source),world_sha256=sha(source),obstacles=obstacles,category=row['generated_category'],split=row.get('generated_split','development'),version=row['generated_version']))
    before=ET.parse(source);after=ET.ElementTree(ET.fromstring(ET.tostring(before.getroot())))
    world=after.find('world');plugin=ET.SubElement(world,'plugin',dict(name='round25_readonly_physics',filename=str(ROOT/'.runtime_tmp/viscdf_round22/libround22_physics.so')))
    ET.SubElement(plugin,'trace_file').text=str(folder/'physics.bin')
    dest=runtime/'outputs'/('round25_'+row['scene']+'.world');dest.parent.mkdir(exist_ok=True);after.write(dest)
    if mode=='EtP':
        native=json.loads((OUT/'c'/row['native_record']).read_text())
        env.update(CARE_ETP_WORLD=str(dest),CARE_ETP_NATIVE_CACHE=native['EtP_native_cache'])
    if mode in ('F3a','F3ab','F3ap','F3abp','Cand-AV-R','Cand-AV-O3S','Cand-AV-G') or row.get('user_stack') in ('F3a','F3ab','F3ap','F3abp','Cand-AV-R','Cand-AV-O3S','Cand-AV-G') or row.get('p2_occupied_metric_qp') is True:
        native=json.loads((OUT/'c'/row['native_record']).read_text())
        if native.get('p2_occupied_metric_qp') is not True:
            raise RuntimeError('Manifest does not enable p2_occupied_metric_qp: '+str(row['native_record']))
        if (mode in ('F3ap','F3abp','Cand-AV-R','Cand-AV-O3S','Cand-AV-G') or row.get('user_stack') in ('F3ap','F3abp','Cand-AV-R','Cand-AV-O3S','Cand-AV-G') or row.get('p2_trust_region_fix') is True) and native.get('p2_trust_region_fix') is not True:
            raise RuntimeError('Manifest does not enable p2_trust_region_fix: '+str(row['native_record']))
        if mode in ('Cand-AV-R','Cand-AV-O3S','Cand-AV-G') and native.get('mode')!=mode:
            raise RuntimeError('Manifest mode mismatch for '+mode+': '+str(native.get('mode')))
        env['CARE_P2_OCCUPIED_METRIC_QP']='true'
    if mode in ('AV-O3S','Cand-AV-O3S'):
        native=json.loads((OUT/'c'/row['native_record']).read_text())
        if mode=='Cand-AV-O3S':
            if native.get('av_o3s_k')!=4:
                raise RuntimeError('Manifest for Cand-AV-O3S must have av_o3s_k==4: '+str(row['native_record']))
            if not native.get('av_o3s_native_cache'):
                raise RuntimeError('Manifest for Cand-AV-O3S missing av_o3s_native_cache: '+str(row['native_record']))
        env.update(CARE_AV_O3S_ENABLED='true',CARE_AV_O3S_K=str(native['av_o3s_k']),
            CARE_ETP_NATIVE_CACHE=native['av_o3s_native_cache'],
            OMP_NUM_THREADS=str(native.get('av_o3s_omp_num_threads',1)))
    if mode in ('F3b','F3ab','F3abp') or row.get('user_stack') in ('F3b','F3ab','F3abp') or row.get('f3b_guidance') is True or row.get('f3b_guidance_layer') is True:
        if mode in ('Cand-AV-R','Cand-AV-O3S','Cand-AV-G'):
            raise RuntimeError(mode+' must keep CARE_F3B_GUIDANCE_ENABLED disabled')
        native=json.loads((OUT/'c'/row['native_record']).read_text())
        if not (native.get('f3b_guidance') is True or native.get('f3b_guidance_layer') is True):
            raise RuntimeError('Manifest does not enable f3b_guidance: '+str(row['native_record']))
        env.update(
            CARE_F3B_GUIDANCE_ENABLED='true',
            CARE_F3B_TRACE_FILE=str(folder/'viscdf_audit/f3b_bridge.jsonl'),
            OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',
            TORCH_NUM_THREADS='1',
        )
    world.remove(plugin)
    if ET.tostring(after.getroot())!=ET.tostring(before.getroot()):raise RuntimeError('Observer changed physical world')
    scenes['configurations'][row['scene']].update(world=str(dest),world_sha256=sha(dest));save(scenesfile,scenes)
    save(folder/'world_observer.json',dict(source_world=str(source),source_world_sha256=sha(source),instrumented_world=str(dest),
        physical_world_unchanged=True,observer_sha256=sha(ROOT/'.runtime_tmp/viscdf_round22/libround22_physics.so')))
    save(folder/'effective_controls.json',env)

def install_goal_observer(runtime,row):
    from round11_runtime import put
    recorder=Path('scripts/static_scene_monitor.py')
    put(runtime,recorder,(WORKTREE/'experiments/viscdf_round32/static_scene_monitor_multi.py').read_bytes(),0o755)
    shellpath=Path('scripts/run_phase_c4_4_verified_regime_smoke.sh');shell=(runtime/shellpath).read_text()
    anchor='ACTUATOR_COMMAND_WATCHDOG="${ACTUATOR_COMMAND_WATCHDOG:-false}"\n'
    if shell.count(anchor)!=1:raise RuntimeError('Unknown controller selector')
    shell=shell.replace(anchor,anchor+'if [[ "${ACTUATOR_COMMAND_WATCHDOG}" != "false" ]]; then echo "Round25 requires stock controller" >&2; exit 2; fi\n')
    # The stock audit preload is added AFTER the retained CPU-affinity
    # installer has matched its original launch anchor.
    if row.get('round')in(29,31,32) and os.environ.get('CARE_READINESS_DRAIN_PIPE')=='true':
        from readiness_pipe import instrument_shell
        before=shell;shell=instrument_shell(shell)
        tag=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).name
        save(OUT/'windows'/tag/'readiness_install.json',dict(scope='Private launcher only: drain finite node list, same Boolean membership, errors and guard timers',before_sha256=__import__('hashlib').sha256(before.encode()).hexdigest(),after_sha256=__import__('hashlib').sha256(shell.encode()).hexdigest(),instrumenter_sha256=sha(Path(__file__).resolve().parent.parent/'readiness_pipe.py'),production_actor_tree_untouched=True))
    put(runtime,shellpath,shell.encode(),0o755)
    path=Path('scripts/wait_for_phase_d_goal.py');body=(runtime/path).read_text();anchor='    args = ap.parse_args()\n'
    if body.count(anchor)!=1:raise RuntimeError('Unknown goal watcher')
    body=body.replace(anchor,anchor+'    import round22_prearm\n    args.timeout_s=float(os.environ["CARE_WINDOW_TARGET_SIM_S"])\n')
    anchor='            arm_pub = prepare_arm(args.required_recorder'
    if body.count(anchor)!=1:raise RuntimeError('Unknown task prearm point')
    body=body.replace(anchor,'            round22_prearm.prearm()\n'+anchor)
    anchor='    while not rospy.is_shutdown():\n'
    if body.count(anchor)!=1:raise RuntimeError('Unknown goal loop')
    body=body.replace(anchor,anchor+'        if round22_prearm.poll_stop():\n            scene_guard_abort=dict(reason="round25_global_stop")\n            break\n')
    anchor='                    arm_pub.publish(args.arm_token)'
    if body.count(anchor)!=1:raise RuntimeError('Unknown final task-arm publication')
    body=body.replace(anchor,'                    round22_prearm.before_arm()\n'+anchor+'\n                    round22_prearm.arm_emitted()')
    anchor="                    if os.environ.get('CARE_TASK_WINDOW_FILE'):\n"
    if body.count(anchor)!=1:raise RuntimeError('Unknown task-window publication point')
    if row.get('deployment_smoke') is True:
        # Compile this private observer as a no-arm observer. Environment
        # sanitization must never turn a deployment smoke into a task launch.
        body=body.replace(anchor,"                    from smoke_mode import finish\n                    finish(args)\n                    return\n"+anchor)
    put(runtime,path,body.encode(),0o755)
    # Imported from the pinned round25 harness through PYTHONPATH, not copied
    # over frozen safety timer modules.
    return [shellpath,path,recorder]
