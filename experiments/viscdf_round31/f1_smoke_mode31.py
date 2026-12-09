"""F1-specific ready-before-arm closure; legacy P0 smoke helper is unchanged."""
from pathlib import Path
import os,time,json
from round26_common import OUT,ROOT,sha,save

def is_smoke_row(row):
    return (row.get('deployment_smoke')is True and row.get('report_group')=='F1_SMOKE'
        and row.get('user_stack')=='F1'and row.get('f1_features')is True
        and row.get('native_record')in('native_F1_scope2.json','native_F1_pyfix_scope2.json','native_F1prime_scope2.json'))

def finish(args):
    import round22_prearm
    folder=Path(os.environ['CARE_ROUND25_WINDOW_DIR'])
    prepared=json.loads((folder/'prepared.json').read_text())
    registration=Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE'])
    row=json.loads(registration.read_text())['rows'][prepared['index']]
    if not is_smoke_row(row):
        raise RuntimeError('Immutable deployment row is not a smoke; never fall through to arm')
    round22_prearm.assert_can_arm()
    # This hook is placed after the real prepare_arm receiver/recorder proof
    # and before its sole actual publish. No synthetic arm or motion is sent.
    ready=json.loads((folder/'prearm_complete.json').read_text())
    controller=json.loads((folder/'controller_fingerprint.json').read_text())
    assert controller['qualified'] and ready
    # Native mask contract is also independently checked by precheck39;
    # keep the actual file bound here, not a hard-coded substitute mask.
    maskfile=Path(os.environ['CARE_FIXED_MASK_FILE']);value=json.loads(maskfile.read_text())
    import numpy as np
    from compute_fixed_mount_mask import RobotGeometry
    from round16_retained import mount
    from runtime_common import JOINTS,FROZEN_AVX
    runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
    qmap=dict(zip(round22_prearm._state.name,round22_prearm._state.position))
    q=np.array([[qmap[name]for name in JOINTS]])
    assert len(value['voxels'])==22
    geometry=RobotGeometry(runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
    s6=mount(geometry,q,value);assert not s6['violations'];save(folder/'smoke_S6.json',dict(s6,passed=True))
    from xml.etree import ElementTree as ET
    urdf=runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf';assets=[]
    for mesh in ET.parse(urdf).findall('.//mesh'):
        uri=mesh.attrib['filename'];assert uri.startswith('package://arm_description/')
        rel='src/arm_description/'+uri[len('package://arm_description/'):]
        path=runtime/rel;expected=FROZEN_AVX/rel
        assert path.is_file() and sha(path)==sha(expected),str(path)
        assets.append(dict(file=str(path),sha256=sha(path)))
    model=runtime/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    assert sha(model)=='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'
    assert (runtime/'devel/setup.bash').is_file()
    enrolled=json.loads((OUT/'build/stock_output_gate.json').read_text())
    assert controller['output_gate']['file']==enrolled['file']
    save(folder/'smoke_ready.json',dict(wall_ns=time.time_ns(),sim_ns=__import__('rospy').Time.now().to_nsec(),
        benchmark_arm_published=False,actual_prepare_arm_passed=True,controller_sha256=sha(folder/'controller_fingerprint.json'),
        native_prearm_sha256=sha(folder/'prearm_complete.json'),mask_file=str(maskfile),mask_sha256=sha(maskfile),
        mesh_assets=assets,V1_sha256=sha(model),Catkin_entry=str(runtime/'devel/setup.bash'),S6_passed=True,
        production_activation='Task benchmark arm never published; planning processes are live for receiver checks, task motion remains disabled'))
    status=Path(args.status_json);save(status,dict(goal_reached=False,benchmark_window=dict(valid=False),
        deployment_smoke_completed=True,reason='User-requested ready-before-arm shutdown; no task window'))
