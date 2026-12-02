"""Registered diagnostic controls; code bytes are independent of window duration."""
import os
import shutil
from pathlib import Path
from round16_runtime import flags
from round18_protocol import W, stage
from run_round8_regression import load, save


def install(root,runtime,row,controls):
    controls['environment'].update(flags(dict(row,intervention='F')))
    directory=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).parent.parent
    tag=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).name
    out=stage(root)
    observer=root/'.runtime_tmp/c628_build/observer';observer.mkdir(parents=True,exist_ok=True)
    shutil.copy2(W/'experiments/online_handoff_612/round17_module_trace.py',observer/'sitecustomize.py')
    pythonpath=':'.join([str(observer),str(W/'experiments/online_handoff_612'),str(W/'scripts'),
                         os.environ.get('PYTHONPATH','')])
    controls['environment'].update(CARE_HOLD_REENTRY='true',CARE_TASK_ATTEMPT_TRACE='true',
        CARE_PLAN_PHASE_TRACE='true',CARE_CONSTRAINT_MULTIPLIERS='true',
        CARE_TASK_FAILURE_CAPTURE='true',CARE_LOADED_CODE_TRACE='true',
        CARE_LOADED_MODULE_DIRECTORY=str(out/'fingerprints'/tag/'python'),
        CARE_ROUND18_ROOT=str(root),CARE_ROUND18_TAG=tag,
        CARE_WINDOW_TARGET_SIM_S=str(row.get('window_sim_s',row.get('smoke_sim_s',60.))),
        CARE_ROUND18_SMOKE=str(bool(row.get('smoke_sim_s'))).lower(),PYTHONPATH=pythonpath)
    # No calibration or margin override is implicit. R0/R require separate,
    # independently passed tables and explicit registered controls later.
    if row.get('envelope'):
        raise RuntimeError('Alternative table requires passed calibration plus T duration gate')
    controls['environment'].update(CARE_LIVENESS_FIX=str(bool(row.get('liveness_fix'))).lower(),
        CARE_AUDIT_SNAPSHOT_RECORD='true',
        CARE_AUDIT_SNAPSHOT_PREFIX=str(out/'snapshots'/tag/'float_map'),
        CARE_POINTCLOUD_DIRECTION_TABLE='false')
    (out/'snapshots'/tag).mkdir(parents=True,exist_ok=True)
    controls['environment']['CARE_TRACKING_GRID_DIAGNOSTICS']='true'
    controls['environment']['CARE_MONITOR_PREDICTION_FIX']='false'
    save(out/'effective_controls'/('%s.json'%tag),controls['environment'])


def install_goal_observer(runtime,row):
    from round11_runtime import put
    rel=Path('scripts/wait_for_phase_d_goal.py');body=(runtime/rel).read_text()
    anchor='    args = ap.parse_args()\n'
    if body.count(anchor)!=1:raise ValueError('Unknown registered duration hook')
    body=body.replace(anchor,anchor+'    args.timeout_s = float(os.environ["CARE_WINDOW_TARGET_SIM_S"])\n')
    anchor='            arm_pub = prepare_arm(args.required_recorder'
    if body.count(anchor)!=1:raise ValueError('Unknown code-attestation prearm hook')
    hook=('            from round18_fingerprint import prearm\n'
          '            prearm(os.environ["CARE_ROUND18_ROOT"], os.environ["CARE_ROUND18_TAG"],\n'
          '                   str(repo), os.environ["CARE_LOADED_MODULE_DIRECTORY"],\n'
          '                   smoke=os.environ.get("CARE_ROUND18_SMOKE")=="true")\n')
    body=body.replace(anchor,hook+anchor)
    put(runtime,rel,body.encode(),0o755)
    return [rel]
