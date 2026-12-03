"""Registered diagnostic controls; code bytes are independent of window duration."""
import os
import shutil
from pathlib import Path
from round16_runtime import flags
from round21_protocol import W, stage
from run_round8_regression import load, save


def install(root,runtime,row,controls):
    if row['pipeline'] != 'phase_e':controls['environment'].update(flags(dict(row,intervention='F')))
    directory=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).parent.parent
    tag=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).name
    out=stage(root)
    observer=root/'.runtime_tmp/c631_build/observer';observer.mkdir(parents=True,exist_ok=True)
    shutil.copy2(W/'experiments/online_handoff_612/round17_module_trace.py',observer/'sitecustomize.py')
    pythonpath=':'.join([str(observer),str(W/'experiments/online_handoff_612'),str(W/'scripts'),
                         os.environ.get('PYTHONPATH','')])
    controls['environment'].update(CARE_HOLD_REENTRY='true',CARE_TASK_ATTEMPT_TRACE='true',
        CARE_PLAN_PHASE_TRACE='true',CARE_CONSTRAINT_MULTIPLIERS='true',
        CARE_TASK_FAILURE_CAPTURE='true',CARE_LOADED_CODE_TRACE='true',
        CARE_LOADED_MODULE_DIRECTORY=str(out/'fingerprints'/tag/'python'),
        CARE_ROUND18_ROOT=str(root),CARE_ROUND18_TAG=tag,CARE_ROUND18_CODE_COHORT=row.get('pipeline','LV2'),CARE_ROUND19_CODE_COHORT=row['pipeline']+'_'+row.get('round19_inventory_revision','legacy'),CARE_LOADED_EXTERNAL_CODE_INVENTORY='true',
        CARE_ROUND18_ATTESTATION_REVISION=row.get('attestation_revision','legacy'),
        CARE_WINDOW_TARGET_SIM_S=str(row.get('window_sim_s',row.get('smoke_sim_s',60.))),
        CARE_ROUND18_SMOKE=str(bool(row.get('smoke_sim_s'))).lower(),PYTHONPATH=pythonpath)
    if row.get('geometry_revision'):
        controls['environment'].update(CARE_ROUND19_GEOMETRY_ATTEST='true', CARE_EXPECTED_ROBOT_SOURCE_SHA=row['robot_source_sha256'], CARE_EXPECTED_RENDER_NEAR=str(.02 if row.get('near_guard') else .15))
    if row.get('geometry_revision') and row['pipeline']=='phase_e':
        controls['environment']['CARE_NO_RETURN_OPTICS_RECEIPT']=str(root/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round19/xf/exact_g1_optics/optics_receipt.json')
    if row['pipeline']!='phase_e':controls['environment'].update(CARE_PACKAGE_NATIVE_DECLARATION='true',CARE_DIAG_MODEL_SOURCE_BINDING='true')
    # No calibration or margin override is implicit. R0/R require separate,
    # independently passed tables and explicit registered controls later.
    if row.get('envelope'):
        raise RuntimeError('Alternative table requires passed calibration plus T duration gate')
    controls['environment'].update(CARE_IMMUTABLE_MAP_SNAPSHOT='true',CARE_AUDIT_SNAPSHOT_VERSIONS='true',CARE_LIVENESS_FIX_V2=str(bool(row.get('lv2'))).lower(),CARE_LIVENESS_FIX=str(bool(row.get('liveness_fix'))).lower(),
        CARE_AUDIT_SNAPSHOT_RECORD='true',
        CARE_AUDIT_SNAPSHOT_PREFIX=str(out/'snapshots'/tag/'float_map'),
        CARE_POINTCLOUD_DIRECTION_TABLE='false')
    (out/'snapshots'/tag).mkdir(parents=True,exist_ok=True)
    controls['environment']['CARE_TRACKING_GRID_DIAGNOSTICS']='true'
    controls['environment']['CARE_MONITOR_PREDICTION_FIX']='false'
    if row['pipeline']=='phase_e':
        for key in ('CARE_HOLD_REENTRY','CARE_TASK_ATTEMPT_TRACE','CARE_PLAN_PHASE_TRACE','CARE_CONSTRAINT_MULTIPLIERS','CARE_TASK_FAILURE_CAPTURE'):
            controls['environment'][key]='false'
    if row.get('r2_table'):
        qualify=load(root/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round20/r2/qualification.json')
        if not qualify['passed']:raise ValueError('R2 diagnostic requires independent qualification')
    controls['environment']['CARE_DIAG_VALIDATED_R2']=str(bool(row.get('r2_table'))).lower()
    controls['environment'].update(CARE_TOF_NEAR_GUARD=str(bool(row.get('near_guard'))).lower(),
        CARE_TOF_RENDER_NEAR='.02' if row.get('near_guard') else '.15',
        CARE_ROUTE_HINTS_ALL_FREE='false',CARE_KINEMATIC_FEASIBLE_BOUNDS='false',
        CARE_DIAG_OLD_BRAKE_TABLE=str(bool(row.get('old_table'))).lower(),
        CARE_FIXED_REFERENCE_REPLAY=str(bool(row.get('fixed_reference'))).lower(),
        CARE_REPAIR_VIS_PARITY=str(bool(row.get('lv3'))).lower(),
        CARE_START_RECOVERY=str(bool(row.get('lv3'))).lower(),CARE_LV3_TRACE='true')
    if row['pipeline']!='phase_e':controls['environment']['CARE_ROUND19_CODE_COHORT']='LV4_XR' if row.get('fixed_reference') else 'LV4_active' if row.get('lv4') else 'LV4_control'
    if row.get('fixed_reference'):
        controls['environment']['CARE_ROLLING_TASK_OBSERVATION']='false'
        controls['environment']['CARE_FIXED_REFERENCE_FILE']=load(out/'xa/laws'/('R2' if row.get('r2_table') else 'old')/str(row['repeat'])/'eligibility.json')['reference_file']
        controls['environment']['CARE_FIXED_REFERENCE_LOG']=str(out/'xr/events'/(tag+'.jsonl'))
        (out/'xr/events').mkdir(parents=True,exist_ok=True)
    if row.get('pg_prior'):
        import yaml,json
        from round11_runtime import put
        cfg=yaml.safe_load(Path(row['pg_config']).read_text());rel='src/care_confidence_map/config/round21_per_link_diagnostic_prior.yaml'
        put(runtime,rel,yaml.safe_dump(cfg).encode(),0o644)
        controls['environment'].update(CONFIDENCE_MAP_CONFIG_FILE=str(runtime/rel),CARE_INITIAL_LINK_CLEARANCE_M=json.dumps(cfg['current_body_prior']['link_inflation_radius']))
    if row.get('uniform_prior'):
        import yaml,json
        from round11_runtime import put
        cfg=yaml.safe_load((root/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round18/p2/uniform_bootstrap_generator.yaml').read_text())
        rel='src/care_confidence_map/config/round20_uniform_diagnostic_prior.yaml'
        put(runtime,rel,yaml.safe_dump(cfg).encode(),0o644)
        controls['environment'].update(CONFIDENCE_MAP_CONFIG_FILE=str(runtime/rel),
            CARE_INITIAL_LINK_CLEARANCE_M=json.dumps(cfg['current_body_prior']['link_inflation_radius']))
    controls['environment'].update(CARE_REPLAY_AUDIT_RETIME=str(bool(row.get('audit_retime'))).lower(),
        CARE_QP_FEAS_FIX=str(bool(row.get('lv4'))).lower(),CARE_ANTI_TRAP=str(bool(row.get('lv4'))).lower(),
        CARE_GLOBAL_VIEW_SEARCH=str(bool(row.get('lv4'))).lower(),CARE_GLOBAL_VIEW_ROOT=str(root),
        CARE_GLOBAL_VIEW_HELPERS=str(W/'experiments/online_handoff_612'),CARE_MINIMUM_TASK_RECORDING='true')
    if row['pipeline']=='phase_e':controls['environment']['CARE_ROUND19_CODE_COHORT']='phase_e_pg'
    for key in sorted(controls['environment']):
        if key.startswith('CARE_'):print('[ROUND21_ACTUAL] '+key+'='+str(controls['environment'][key]),flush=True)
    save(out/'effective_controls'/('%s.json'%tag),controls['environment'])


def install_dispatch_receipt(runtime):
    # Passive transaction identities at the exact protected dispatch point.
    from round11_runtime import put
    rel=Path('src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py')
    text=(runtime/rel).read_text()
    anchor='        if stage in ("gcdf", "vbc"):\n'
    assert text.count(anchor)==1
    hook="        if os.environ.get('CARE_AUDIT_SNAPSHOT_RECORD') == 'true':\n            try:\n                pending = self._gcdf_outstanding if stage == 'gcdf' else self._outstanding\n                record = dict(raw_stamp_ns=entry['raw_stamp'], session=entry['session'],\n                    sequence=entry['sequence'], stage=stage,\n                    audit_stamp_ns=pending.header.stamp.to_nsec() if pending is not None else 0,\n                    ros_ns=rospy.Time.now().to_nsec())\n                with open(os.environ['CARE_AUDIT_SNAPSHOT_PREFIX']+'.dispatch.jsonl','a') as stream:\n                    stream.write(json.dumps(record,separators=(',',':'))+'\\n')\n            except (OSError,KeyError,AttributeError,TypeError) as exc:\n                rospy.logerr('[DR_SNAPSHOT] dispatch identity unavailable: %s',exc)\n"
    text=text.replace(anchor,hook+anchor)
    # Passive identity propagation was absent in the retained R18 deployment.
    # Install only these two recording statements, not unrelated checkout code.
    anchor='        msg.data += " rejection_snapshot=disabled"\n'
    assert text.count(anchor)==1
    if 'msg.data += " map_version={}' not in text and "msg.data += ' map_version={}" not in text:
        text=text.replace(anchor,anchor+"        if os.environ.get('CARE_AUDIT_SNAPSHOT_VERSIONS')=='true':\n            msg.data += ' map_version={}'.format((diag or {}).get('map_version',0))\n")
    put(runtime,rel,text.encode(),0o755)
    rel=Path('src/egocentric_arm_planner/scripts/unified_verification.py')
    text=(runtime/rel).read_text()
    anchor='        def failed(gate, why):\n'
    assert text.count(anchor)==1
    if "d['map_version']=stamp(f.get('map_version'))" not in text:
        text=text.replace(anchor,"        if os.environ.get('CARE_AUDIT_SNAPSHOT_VERSIONS')=='true':\n            d['map_version']=stamp(f.get('map_version'))\n\n"+anchor)
    put(runtime,rel,text.encode(),0o755)


def install_goal_observer(runtime,row):
    from round11_runtime import put
    if row['pipeline'] != 'phase_e':install_dispatch_receipt(runtime)
    if row.get('fixed_reference'):
        relpack=Path('scripts/run_and_pack_phase_c5_4_local_sparse_scp.sh')
        pack=(runtime/relpack).read_text()
        for marker in ('if not scp:', 'if not cdfsel:'):
            if pack.count(marker)!=1:raise ValueError('Unrecognized offline planner-presence postcheck')
            pack=pack.replace(marker,marker[:-1]+" and os.environ.get('CARE_FIXED_REFERENCE_REPLAY')!='true':")
        put(runtime,relpack,pack.encode(),0o755)
    from round11_runtime import put
    rel=Path('scripts/wait_for_phase_d_goal.py');body=(runtime/rel).read_text()
    anchor='    args = ap.parse_args()\n'
    if body.count(anchor)!=1:raise ValueError('Unknown registered duration hook')
    body=body.replace(anchor,anchor+'    args.timeout_s = float(os.environ["CARE_WINDOW_TARGET_SIM_S"])\n')
    anchor='            arm_pub = prepare_arm(args.required_recorder'
    if body.count(anchor)!=1:raise ValueError('Unknown code-attestation prearm hook')
    module=('round21_modern_fingerprint' if row['pipeline']!='phase_e' else 'round21_fingerprint') if row.get('geometry_revision') else 'round21_fingerprint'
    hook=('            from '+module+' import prearm\n'
          '            prearm(os.environ["CARE_ROUND18_ROOT"], os.environ["CARE_ROUND18_TAG"],\n'
          '                   str(repo), os.environ["CARE_LOADED_MODULE_DIRECTORY"],\n'
          '                   smoke=os.environ.get("CARE_ROUND18_SMOKE")=="true")\n')
    if row.get('fixed_reference'):
        hook=('            import subprocess,sys\n'
              '            xr_log=open(os.environ["CARE_FIXED_REFERENCE_LOG"]+".process.log","w")\n'
              '            subprocess.Popen([sys.executable,"-B",'+repr(str(W/'experiments/online_handoff_612/round20_fixed_reference.py'))+'],stdout=xr_log,stderr=subprocess.STDOUT)\n'
              '            from std_msgs.msg import String as XRString\n'
              '            rospy.wait_for_message("/care_planner/diagnostics/fixed_reference_ready",XRString,timeout=10.)\n')+hook
    body=body.replace(anchor,hook+anchor)
    put(runtime,rel,body.encode(),0o755)
    from round21_recording import minimal
    recorder=Path('scripts/run_phase_c4_4_verified_regime_smoke.sh')
    put(runtime,recorder,minimal((runtime/recorder).read_text(),True).encode(),0o755)
    return ([rel,relpack,recorder] if row.get('fixed_reference') else [rel,recorder])
