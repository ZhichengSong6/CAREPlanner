"""One prospective flow correction: analytically cover every speed-bin upper end."""
import argparse,copy,itertools
from pathlib import Path
import numpy as np
from round19_protocol import stage,enabled
from round19_calibration import NODES
from run_round8_regression import load,save,immutable,digest

def vertex_stop(lever,speed,latency,accel=.5,velocity=2.):
    """Convex box/simplex maximum; at most one joint is not at a bound.

    v is the same global sum(lever*abs(dq)) used by unified_margin, not a
    favourable endpoint velocity. A full latency permits all axes to ramp.
    """
    lever=np.asarray(lever);lever=lever[lever>0];n=len(lever);best=-1.
    speed=min(speed,float(sum(lever)*velocity))
    for mask in itertools.product((0.,velocity),repeat=n):
        v=np.array(mask);used=float(v@lever)
        for j in range(n):
            rest=used-v[j]*lever[j];fraction=(speed-rest)/lever[j]
            if -.0000000001<=fraction<=velocity+.0000000001:
                vj=v.copy();vj[j]=max(0.,min(velocity,fraction));brake=vj+accel*latency
                # Full-source command continuation, followed by deterministic
                # independent-axis deceleration. Tracking allowance is added
                # separately to the physical-s floor by the caller.
                travel=vj*latency+.5*accel*latency*latency+brake*brake/(2*accel)
                best=max(best,float(travel@lever))
    if best<0:raise ValueError('No box/simplex vertex')
    return best

def run(root):
    enabled('CARE_ROUND19_CALIBRATION');out=stage(root)/'r1';first=load(out/'independent/assessment.json')
    if first['passed']:raise ValueError('No correction required')
    dest=out/'v2_upper_end_guard'
    if (dest/'freeze.json').exists():return load(dest/'brake_start_envelope.json')
    if (out/'independent_retry/pre_exposure.json').exists():raise ValueError('Cannot change a table after new validation exposure')
    old=load(out/'brake_start_envelope.json');model=copy.deepcopy(old)
    # Only original fitting identities determine delay, never failed holdout
    # geometry, error magnitudes, positions or speeds.
    features=[load(p) for p in sorted((out/'features').glob('*/*.json')) if p.parent.name!='R19_independent']
    fit=[r for r in features if r['valid'] and r['pool']!='SV_fast']
    delay=max((r['identity']['first_brake_command_ns']-r['identity']['actual_stop_ns'])/1e9 for r in fit)
    latency=.05+max(0.,delay)+.01;changes=[]
    for l,tab in model['links'].items():
        for b,edge in enumerate(NODES):
            if tab['s_m'][b] is None:continue
            bound=vertex_stop(tab['lever_m'],min(float(edge),tab['max_calibrated_speed_mps']),latency)+2*tab['e_m'][b]
            before=tab['s_m'][b];tab['s_m'][b]=max(before,bound,tab['s_m'][b-1] if b else 0.)
            tab['r_m'][b]=.005+tab['e_m'][b]+tab['s_m'][b]
            changes.append(dict(link=l,bin=b,upper_mps=min(float(edge),tab['max_calibrated_speed_mps']),old_s_m=before,analytic_s_floor_m=bound,new_s_m=tab['s_m'][b]))
    model.update(version='round19_dense_upper_bin_v2_command_guard',guard=dict(latency_s=latency,maximum_fit_trigger_delay_s=delay,
        source_age_s=.05,additional_control_period_s=.01,acceleration_rad_s2=.5,joint_velocity_bound_rad_s=2.,
        source='Analytic same-material lever triangle over the entire right-closed velocity box/simplex; two e allowances cover measured/command origin tracking. This is a conservative sufficient guard, not a new fitted ratio.',
        validation_used_for_fit=False,changes=changes))
    save(dest/'brake_start_envelope.json',model);immutable(dest/'freeze.json',dict(sha256=digest(dest/'brake_start_envelope.json'),
        fit_trial_count=len(fit),source_freeze_sha256=digest(out/'freeze.json'),first_validation_passed=first['passed_trials'],
        correction_attempt=1,maximum_corrections=1,fresh_second_validation_exposure_count=0,failed_holdout_geometry_used=False))
    immutable(out/'active_fit.json',dict(directory=dest.name,reason='One allowed flow correction: cover the complete upper-bin velocity allocation and source latency analytically, without using failed validation values'))
    print('R1 second candidate frozen',digest(dest/'brake_start_envelope.json'),'latency',latency,flush=True);return model

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
