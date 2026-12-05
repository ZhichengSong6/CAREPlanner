"""Stock125/69/104: known planning-reference role; never infer old producer order."""
import json
import numpy as np
from round23_common import OUT,save,sha
from tb1_motion import Motion
from tb1_materials import LINKS,levers,bin_speed,bins,differences,interpolate
from tb1_measure import PHYSICS,planned_origin

def run(latency_ns_override=None,destination=None):
    from a1_oracle import Oracle
    from stock_compare_score import materials
    folder=OUT/'B3_binding/binding_compare_v3'
    stimuli=json.loads((folder/'stimuli.json').read_text())['rows']
    parameter=json.loads((OUT/'TB1/parameters.json').read_text());motion=Motion();oracle=Oracle();parts,_=materials();lever=levers(oracle,parts)
    evaluated_latency_ns=parameter['latency_ns'] if latency_ns_override is None else latency_ns_override
    raw=np.memmap(folder/'physics.bin',dtype=PHYSICS,mode='r',shape=((folder/'physics.bin').stat().st_size//PHYSICS.itemsize,))
    rows=[]
    for i,stimulus in enumerate(stimuli):
        stock=json.loads((folder/('%02d.json'%i)).read_text());trigger=stock['trigger_ros_ns']
        take=(raw['ns']>=trigger)&(raw['ns']<=stock['end_ros_ns']);samples=raw[take]
        if not len(samples) or np.any(np.diff(samples['ns'])!=1_000_000):raise RuntimeError('Retrospective1ms coverage absent')
        peak=np.max(abs(samples['state'][:,[7,8,9,10,11,12,13,21,22,23,24,25,26,27]]),axis=1)
        rest=next((j+50 for j in range(len(peak)-49) if np.all(peak[j:j+50]<.0005)),None)
        if rest is None:raise RuntimeError('No50ms sustained rest before next setup')
        samples=samples[:rest]
        times=np.column_stack((samples['ns']-1_000_000,samples['ns'])).reshape(-1)
        q=np.stack((samples['state'][:,:7],samples['state'][:,14:21]),axis=1).reshape(-1,7)
        take=times>=trigger;times=times[take];q=q[take]
        origin=dict(reference_knots=stimulus['old_record']['reference_knots'],decision_ns=trigger,begin_ros_ns=stock['begin_ros_ns'])
        planned_q,planned_v=planned_origin(origin)
        prediction=motion.predict(planned_q,planned_v,trigger,trigger,[trigger],[planned_v],latency_ns=evaluated_latency_ns)
        predicted=interpolate(prediction['times_ns'],prediction['q'],times)
        errors=differences(oracle,parts,predicted,q);indices=bins(bin_speed(lever,planned_v[None]))[0]
        limits=np.asarray([np.nan if parameter['e_m'][link][indices[j]] is None else parameter['e_m'][link][indices[j]] for j,link in enumerate(LINKS)])
        failures=~np.isfinite(limits[None,:])|(errors>limits[None,:])
        identity=stock['controller_fingerprint'];binding=identity['qualified'] and identity['actual_fingerprint']==identity['expected_fingerprint']
        rows.append(dict(old_trial=stock['old_trial'],covered=not np.any(failures) and binding and not np.any(samples['contacts']),
            failed_checks=int(failures.sum()),material_pose_checks=int(errors.size),samples_1ms_pre_post=len(times),
            error_max_m=errors.max(axis=0).tolist(),e_m=[None if not np.isfinite(x) else float(x) for x in limits],
            speed_upper_mps=bin_speed(lever,planned_v[None])[0].tolist(),speed_bins=indices.tolist(),
            contacts=int(samples['contacts'].sum()),controller_fingerprint=identity['actual_fingerprint'],
            stock_record_sha256=sha(folder/('%02d.json'%i)),known_reference_record_sha256=stimulus['old_record_sha256'],
            checked_until_ns=int(times[-1]),source_role='Known planning-reference origin, with the same combined normal/stop tube used by S1. Old received-command ordering is not represented as issued-command evidence.'))
    result=dict(passed=len(rows)==3 and {r['old_trial'] for r in rows}=={125,69,104} and all(r['covered'] for r in rows),
        rows=rows,parameter_sha256=sha(OUT/'TB1/parameters.json'),physics_sha256=sha(folder/'physics.bin'),
        source_role='planning_reference',monitor_role_old_producer_order_available=False,evaluated_latency_ns=evaluated_latency_ns)
    save(destination or OUT/'TB1/retrospective.json',result)
    print('TB1 stock retrospective',result['passed'],[(r['old_trial'],r['failed_checks']) for r in rows],flush=True)
    return result

if __name__=='__main__':
    from exclusive_compute import allocation
    with allocation('offline TB1 stock retrospective'):run()
