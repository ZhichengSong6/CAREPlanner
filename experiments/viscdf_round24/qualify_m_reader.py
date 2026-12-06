"""Prove the final M bin reader dominates the independent V3 envelope.

No fitted coefficient or canonical motion function is changed. For every actual
V3 measured-state age, the final native reader includes measured velocity and
all pending/release speeds. A supported upper bin must be at least the old
certified error bound; the retained per-material1ms error then remains covered.
An unsupported new bin FAILS, even when the older reader passed.
"""
import ctypes as ct,json,sys
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

def native():
    p=OUT/'P3/native_build/tb2_online.json';m=json.loads(p.read_text());binary=Path(m['file'])
    if sha(binary)!=m['sha256']:raise RuntimeError('Online reader binary changed')
    lib=ct.CDLL(str(binary));lib.tb1_forecast_error.restype=ct.c_char_p;lib.tb1_forecast_init.argtypes=[ct.c_char_p]*6
    primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    args=[str(OUT/'TB2/e_M.json'),sha(OUT/'TB2/e_M.json'),str(primitive),str(primitive),str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),'M']
    if lib.tb1_forecast_init(*[x.encode()for x in args]):raise RuntimeError(lib.tb1_forecast_error().decode())
    a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')
    lib.tb2_monitor_velocity_bound.argtypes=[a,i,a,ct.c_int,ct.c_int64,a,a]
    return lib,m

def run(pending21=False,cohort='V3'):
    from tb2_fit import ReadOnlySession
    from tb1_materials import LINKS
    lib,metadata=native();table=json.loads((OUT/'TB2/e_M.json').read_text());sessions={};rows=[]
    assessment=OUT/'TB2'/cohort/'assessment.json'
    if json.loads(assessment.read_text())['role_sha256']['M']!=sha(OUT/'TB2/e_M.json'):raise RuntimeError('Reader proof must use independent observations of the active M table')
    if table.get('correction_number') and cohort!='V4':raise RuntimeError('Corrected M requires unexposed fresh V4, never fitted V3')
    if not json.loads(assessment.read_text())['qualified']:raise RuntimeError('The untouched active validation cohort must have qualified first')
    for p in sorted((OUT/'TB2'/cohort/'trials').glob('*.json')):
        trial=json.loads(p.read_text());featurefile=OUT/'TB2'/cohort/'features'/p.name;f=json.loads(featurefile.read_text())
        if f['source_trial_sha256']!=sha(p)or not f['checks']['M']['passed']:raise RuntimeError('Independent physical source receipt differs')
        if trial['session']not in sessions:sessions[trial['session']]=ReadOnlySession(trial['session'])
        session=sessions[trial['session']]
        with np.load(trial['raw'])as z:states=z['joint'].copy()
        states=states[(states[:,0]>=trial['decision_ns']-50_000_000)&(states[:,0]<=trial['decision_ns'])]
        states=np.vstack([states,np.asarray(trial['state_at_decision'])])
        # Maxima were independently verified across every material and1ms pose,
        # and across these same recorded ages before any fresh data was fitted.
        observed=np.array([max(map(float,r.values()))for r in f['observed_maxima_m']['M']])
        minima=np.full(7,np.inf);unsupported=[];cases=[]
        for state in states:
            stamp=int(state[0]);anchor=min(stamp,trial['decision_ns']-21_000_000)if pending21 else stamp
            times,commands=session.known_history(trial,anchor)
            times=np.ascontiguousarray(times,np.int64);commands=np.ascontiguousarray(commands,float);out=np.empty(22)
            if lib.tb2_monitor_velocity_bound(np.ascontiguousarray(state[8:15],float),times,commands,len(times),trial['decision_ns'],np.zeros(7),out):raise RuntimeError(lib.tb1_forecast_error().decode())
            mask=int(out[21]);limits=out[14:21];minima=np.minimum(minima,limits)
            if mask:unsupported.append(dict(state_ns=stamp,links=[LINKS[j]for j in range(7)if mask&(1<<j)],speed_upper_mps=out[7:14].tolist()))
            cases.append(dict(state_ns=stamp,state_age_ns=trial['decision_ns']-stamp,velocity_upper=out[:7].tolist(),material_speed_upper_mps=out[7:14].tolist(),error_m=[None if not np.isfinite(v)else float(v)for v in limits]))
        passed=not unsupported and bool(np.all(observed<=minima))
        r=dict(index=trial['index'],passed=passed,source_trial_sha256=sha(p),original_feature_sha256=sha(featurefile),observed_max_material_error_m=observed.tolist(),minimum_final_reader_error_m=[None if not np.isfinite(v)else float(v)for v in minima],unsupported=unsupported,states=cases)
        save(OUT/'TB2'/('M_reader_pending21'if pending21 else'M_reader')/'trials'/p.name,r);rows.append(r)
        if len(rows)%40==0:print('Final M reader independent V3',len(rows),'passed',sum(x['passed']for x in rows),flush=True)
    qualified=len(rows)>=420 and all(r['passed']for r in rows)
    result=dict(qualified=qualified,cohort=cohort,trials=len(rows),passed=sum(r['passed']for r in rows),unsupported_trials=sum(bool(r['unsupported'])for r in rows),online_library_sha256=metadata['sha256'],e_M_sha256=sha(OUT/'TB2/e_M.json'),canonical_motion_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),reader_source_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_safety.hpp'),
        coefficients_refitted_by_this_reader=False,active_model_correction_count=table.get('correction_number',0),independent_validation_used_for_fit=False,original_assessment_sha256=sha(assessment),full_pending21_history=pending21,method='Native final reader for every recorded measured-state age. Every final supported limit must cover the untouched independent per-material1ms maximum error; unsupported is failure.',policy='Componentwise max of measured dq, pending issued commands over21ms, and guarded proposed release. The original measured-state trajectory predictor and L21ms are unchanged.')
    save(OUT/'TB2'/('M_reader_pending21'if pending21 else'M_reader')/'result.json',result);save(OUT/'qualification'/('TB2_M_pending21.json'if pending21 else'TB2_M_reader.json'),result)
    print('Final measured reader',qualified,result['passed'],'/',len(rows),flush=True)
    if not qualified:raise RuntimeError('Final M reader not qualified; no F+ task window')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--pending21',action='store_true');parser.add_argument('--cohort',choices=['V3','V4'],default='V3');args=parser.parse_args()
    with allocation('Independent fresh cohort whole-material coverage of final native M reader'):run(args.pending21,args.cohort)
