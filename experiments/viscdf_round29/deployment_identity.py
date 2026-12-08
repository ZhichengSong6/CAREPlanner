"""Scientific build plus the actual auxiliary deployment source identity."""
from round26_common import *

FILES=['bootstrap_template.py','scene_schema.py','static_scene_monitor_multi.py','smoke28.py','open_dependencies.py',
    'controller_binding.py','readiness_pipe.py','smoke_mode.py','register_windows.py',
    'harness/round11_runtime.py','harness/round22_runtime.py','harness/round22_prearm.py',
    'harness/round25_windows.py','window_supervisor.py']

def fingerprint(row):
    payload=dict(native_manifest_sha256=sha(OUT/'c'/row['native_record']),
        scene_sha256=row.get('generated_world_sha256'),mode=row['report_stack'],
        helpers={name:sha(WORKTREE/'experiments/viscdf_round29'/name)for name in FILES},
        stock_audit_sha256=sha(OUT/'build/stock_output_gate.json'),
        controller_baseline_sha256=sha(OUT/'controller/baseline.json'))
    payload['sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return payload
