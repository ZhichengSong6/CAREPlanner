"""Diagnose the failed gate without changing the frozen model or requalifying it."""
import json
import numpy as np
from round23_common import OUT,save,sha
from tb1_measure import Session,feature,load_trials
from tb1_materials import LINKS,levers,SPEED_UPPER
from tb1_motion import Motion

def run(cohort,parameter_file=None):
    from a1_oracle import Oracle
    from stock_compare_score import materials
    parameter_file=parameter_file or OUT/'TB1/parameters.json'
    assessment=json.loads((OUT/'TB1'/cohort/'assessment.json').read_text());model=json.loads(parameter_file.read_text())
    if assessment['parameter_sha256']!=sha(parameter_file):raise RuntimeError('Failure evidence belongs to another frozen model')
    indices={r['index'] for r in assessment['violations']};rows=[r for r in load_trials(cohort) if r['index'] in indices]
    oracle=Oracle();parts,_=materials();lever=levers(oracle,parts);motion=Motion();result=[]
    sessions={path:Session(path) for path in sorted({r['session'] for r in rows})}
    envelope=np.asarray([[np.nan if v is None else v for v in model['e_m'][link]] for link in LINKS])
    for row in rows:
        f=feature(row,sessions[row['session']],motion,oracle,parts,lever,model['latency_ns'],validate_recorded_state_ages=True)
        details=[]
        for phase in ('normal','brake'):
            errors=f[phase+'_error'];bands=f[phase+'_bins']
            if phase=='brake':bands=np.repeat(bands[None],len(errors),axis=0)
            for j,link in enumerate(LINKS):
                for band in np.unique(bands[:,j]):
                    eligible=bands[:,j]==band;limit=envelope[j,band];failed=eligible&(~np.isfinite(limit)|(errors[:,j]>limit))
                    if not failed.any():continue
                    positions=np.flatnonzero(failed);worst=positions[np.argmax(errors[positions,j])]
                    details.append(dict(phase=phase,link=link,speed_bin_upper_mps=float(SPEED_UPPER[band]),
                        limit_mm=None if not np.isfinite(limit) else float(1000*limit),maximum_error_mm=float(1000*errors[eligible,j].max()),
                        failed_material_pose_checks=len(positions),worst_source=('measured_state_stop' if phase=='brake' else
                            'normal_reference_tracking' if worst<f['normal_samples'] else 'planning_reference_origin_stop'),
                        normal_tracking_failures=0 if phase=='brake' else int(np.count_nonzero(positions<f['normal_samples'])),
                        planning_stop_failures=0 if phase=='brake' else int(np.count_nonzero(positions>=f['normal_samples']))))
        result.append(dict(index=row['index'],kind=row['design_kind'],details=details))
    report=dict(cohort=cohort,rows=result,parameter_sha256=sha(parameter_file),
        qualified=False,parameters_modified=False,scope='Failure attribution only; the allowed correction budget is not changed.')
    save(OUT/'TB1'/cohort/'failure_detail.json',report);print(json.dumps(result),flush=True)
    return report

if __name__=='__main__':
    import sys
    from exclusive_compute import allocation
    with allocation('offline TB1 failed-gate attribution'):
        run(sys.argv[1],OUT/'TB1/model1/parameters.json' if '--model1' in sys.argv else None)
