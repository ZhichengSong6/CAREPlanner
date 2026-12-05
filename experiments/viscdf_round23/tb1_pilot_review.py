"""Small-cohort format/chain/material review, not model qualification."""
import numpy as np
from round23_common import OUT,save
from tb1_motion import Motion
from tb1_measure import load_trials,Session,latency,feature,stats
from tb1_materials import LINKS,levers

def run(cohort):
    from a1_oracle import Oracle
    from stock_compare_score import materials
    rows=load_trials(cohort);oracle=Oracle();parts,_=materials();lever=levers(oracle,parts);motion=Motion()
    delays=[latency(r) for r in rows];L=max(r['decision_to_decelerated_sim_ns'] for r in delays)+10_000_000
    sessions={path:Session(path) for path in sorted({r['session'] for r in rows})};report=[]
    for r in rows:
        f=feature(r,sessions[r['session']],motion,oracle,parts,lever,L)
        report.append(dict(index=r['index'],state_age_ms=f['state_age_ns']/1e6,normal_samples=f['normal_samples'],
            planned_stop_samples=f['planned_stop_samples'],brake_samples=f['brake_samples'],
            normal_error_max_mm=(1000*f['normal_error'].max(axis=0)).tolist(),brake_error_max_mm=(1000*f['brake_error'].max(axis=0)).tolist(),
            physical_origin_speed_lower_mps=f['actual_origin_speed'].tolist(),controller_fingerprint=r['controller_fingerprint'],
            future_command_rows_used=f['future_command_rows_used'],original_after_latch=r['original_after_latch']))
    result=dict(passed=len(rows)==8 and all(r['normal_samples'] and r['brake_samples'] and not r['original_after_latch'] for r in report),
        qualified=False,links=LINKS,rows=report,candidate_L_ns=L,delays=delays,
        state_age_ms=stats([r['state_age_ms'] for r in report]),scope='Format and small physical chain check only; no fit/independent validation count or S3 qualification is claimed')
    save(OUT/'TB1'/cohort/'pilot_review.json',result)
    print('TB1 pilot review',result['passed'],'trials',len(rows),'L_ms',L/1e6,'age',result['state_age_ms'])
    if not result['passed']:raise RuntimeError('Pilot evidence incomplete')

if __name__=='__main__':
    import sys
    from exclusive_compute import allocation
    with allocation('offline TB1 pilot material review'):run(sys.argv[1])
