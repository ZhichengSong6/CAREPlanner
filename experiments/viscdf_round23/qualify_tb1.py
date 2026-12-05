"""Independent evidence gate. Never edits frozen parameter bytes."""
import json
from round23_common import OUT,WORKTREE,save,sha
from tb1_measure import load_trials

def run():
    parameter=OUT/'TB1/parameters.json';model=json.loads(parameter.read_text());freeze=json.loads((OUT/'TB1/freeze.json').read_text())
    cohort=freeze.get('independent_validation_required','validation1')
    assessment=json.loads((OUT/'TB1'/cohort/'assessment.json').read_text());rows=load_trials(cohort)
    strata_file=OUT/'TB1'/cohort/'prestop_strata.json'
    incoming=json.loads(strata_file.read_text())
    if incoming['assessment_sha256']!=sha(OUT/'TB1'/cohort/'assessment.json'):
        raise RuntimeError('Incoming phase counts belong to another physical assessment')
    retrospective=json.loads((OUT/'TB1/retrospective.json').read_text())
    exposure=json.loads((OUT/'TB1'/cohort/'pre_exposure.json').read_text())
    design=json.loads((OUT/'TB1'/cohort/'design.json').read_text())
    previous=load_trials('fit')+(load_trials('validation1') if cohort=='validation2' else [])
    old_raw={r['raw_sha256'] for r in previous};old_sessions={r['session'] for r in previous}
    checks=dict(
        calibrated_at_least200=len(load_trials('fit'))>=200,
        independent_at_least300=len(rows)>=300,
        independent_unique_indices=len({r['index'] for r in rows})==len(rows),
        independent_fresh_raw=all(r['raw_sha256'] not in old_raw and r['session'] not in old_sessions for r in rows),
        independent_seed=design['seed']==assessment['independent_seed']==exposure['independent_seed'],
        frozen_before_physical_exposure=exposure['freeze']['parameter_sha256']==sha(parameter)==freeze['parameter_sha256']==assessment['parameter_sha256'],
        actuation_frozen=freeze['actuation_sha256']==sha(OUT/'TB1/actuation_candidate_build.json'),
        shared_motion_implementation=model['implementation_sha256']==sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),
        physical_material_tube_100_percent=assessment['physical_tube_pass'],
        all_required_physical_strata=incoming['strata_pass'],
        actual_material_speed_domain=assessment['domain_reached'],
        state_age_supported=assessment['state_age_supported'] and set(range(51)).issubset(assessment['state_age_coverage_ms']),
        latency_covers_and_keeps_one_period=assessment['maximum_decelerated_latency_sim_ns']+10_000_000<=model['latency_ns'],
        controller_fingerprint=assessment['controller_consistent'],
        same_actuation_build=assessment['actuation_build_consistent'],
        same_tracker=assessment['tracker_consistent'],
        original_outputs_after_latch_zero=assessment['original_after_latch']==0,
        retrospective_three_covered=retrospective['passed'] and retrospective['parameter_sha256']==sha(parameter)
            and {r['old_trial'] for r in retrospective['rows']}=={125,69,104},
        one_correction_at_most=int(freeze.get('correction',0))<=1,
        no_calibration_contact=(not (OUT/'TB1/contact_stop.json').exists()))
    result=dict(qualified=all(checks.values()),brake_model='TB1',checks=checks,validation_cohort=cohort,
        validation_trials=len(rows),fit_trials=len(load_trials('fit')),first_failed_validation_trials=420 if cohort=='validation2' else 0,
        parameter_sha256=sha(parameter),actuation_sha256=freeze['actuation_sha256'],
        assessment_sha256=sha(OUT/'TB1'/cohort/'assessment.json'),retrospective_sha256=sha(OUT/'TB1/retrospective.json'),
        incoming_strata_sha256=sha(strata_file),incoming_strata_counts=incoming['counts'],
        state_age_maximum_ns=model['maximum_state_age_ns'],latency_ns=model['latency_ns'],
        scope='Qualification of the frozen model from fresh stock-controller physics. It does not qualify S1–S4 or authorize an F+ task window.')
    save(OUT/'qualification/TB1.json',result)
    print('TB1 qualified',result['qualified'],'failed requirements',[k for k,v in checks.items() if not v],flush=True)
    return result

if __name__=='__main__':run()
