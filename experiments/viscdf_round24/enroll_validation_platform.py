"""SHA-enroll the unchanged stock actuation used by all1260 development trials.

The TB2 predictor and frozen21ms/ramp are the same. Only role errors split.
This is a calibration-only enrollment, never a formal F+ qualification.
"""
import json,shutil,sys,time
from round24_common import *

def run(cohort):
    if cohort not in ('V3','V4'):raise ValueError(cohort)
    model={role:OUT/'TB2'/('e_'+role+'.json') for role in ('M','S')}
    build=json.loads((R23/'TB1/actuation_candidate_build.json').read_text())
    for key in ('stock_gate','limiter'):
        if sha(build[key])!=build[key+'_sha256']:raise RuntimeError('Development actuation changed')
    for path,digest in build['files'].items():
        if sha(path)!=digest:raise RuntimeError('Frozen actuation source changed '+path)
    for source,dest in [(ROOT/'.runtime_tmp/viscdf_round23/libstock_compare_physics.so',TMP/'libstock_compare_physics.so'),
        (ROOT/'.runtime_tmp/viscdf_round23/production_build/native/trajectory_execution_manager_node',TMP/'production_build/native/trajectory_execution_manager_node')]:
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(source,dest)
        if sha(dest)!=sha(source):raise RuntimeError('Calibration alias differs from real development artifact')
    target=OUT/'TB2/actuation_candidate_build.json'
    if target.exists():
        if json.loads(target.read_text())!=build:raise RuntimeError('Do not replace a frozen physical build')
    else:save(target,build)
    design=OUT/'TB2'/cohort/'design.json';data=json.loads(design.read_text())
    if data['seed'] not in (2026120524,2026120525) or len(data['rows'])<420:raise RuntimeError('Fresh design missing')
    freeze=dict(cohort=cohort,role_sha256={r:sha(p) for r,p in model.items()},actuation_sha256=sha(target),
        source_commit='e99d50c',design_sha256=sha(design),design_source_sha256=sha(Path(__file__).with_name('design_validation.py')),
        controller_fingerprint=CONTROLLER,canonical_predictor_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),
        latency_ns=21_000_000,command_chain='SCP message type -> tracker ->100Hz limiter -> original stock -> writeSim',MPC=False,
        development_trials=1260,fresh_trials_reused=False,freeze_before_first_new_trial=True)
    correction=OUT/'TB2/M_correction_once.json'
    if cohort=='V4':
        value=json.loads(correction.read_text())
        if value.get('used')!=1 or value['corrected_M_sha256']!=freeze['role_sha256']['M']or value['S_unchanged_sha256']!=freeze['role_sha256']['S']:raise RuntimeError('Fresh V4 must bind the single M-only correction')
        freeze.update(M_correction_sha256=sha(correction),development_trials_by_role=dict(M=1260+480+204,S=1260),position_limit_envelope=False,position_limit_scope='Same default-off optional envelope as frozen F0 and actual P3 actors; no original native timer or monitor disabled.')
    p=OUT/'TB2'/('freeze_'+cohort+'.json')
    if p.exists():
        if json.loads(p.read_text())!=freeze:raise RuntimeError('Validation freeze is immutable')
    else:save(p,freeze)
    save(OUT/'qualification/TB2_FIT.json',dict(qualified=True,scope='Role parameter files fitted/frozen; V4 uses the single M-only correction and unchanged S. No physical or task qualification.'if cohort=='V4'else'Both role parameter files fitted/frozen from1260 old development trials only. This DOES NOT qualify TB2-M or a task stack.',role_sha256=freeze['role_sha256']))
    print('Frozen fresh validation',cohort,'trials',len(data['rows']),'seed',data['seed'],flush=True)

if __name__=='__main__':run(sys.argv[1])
