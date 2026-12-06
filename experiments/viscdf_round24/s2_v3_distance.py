"""Final native M distance lower bounds on all independent V3 stop traces.

Two independently chosen lattice probes per actual stop test both near-material
and positive-clearance cases where available. This numerical test supplements
the universal triangle-inequality consequence of the already established whole-
material1ms containment; it is not another batch of physical trials.
"""
import json,sys
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

def run(cohort='V3'):
    from tb2_fit import ReadOnlySession
    from s2_geometry import Geometry
    from s2_fixture_io import Predictor
    model=Predictor();geometry=Geometry();rows=[];session=None;session_name=None
    folder=OUT/'P3/S2'/(cohort+'_distance');folder.mkdir(parents=True,exist_ok=True)
    full=json.loads((OUT/'qualification/TB2_M_pending21.json').read_text())
    final=json.loads((OUT/'P3/final_build.json').read_text())
    if not full['qualified']or full['online_library_sha256']!=final['actors']['online']['sha256']:raise RuntimeError('Final whole-material pending-window proof required')
    assessment=json.loads((OUT/'TB2'/cohort/'assessment.json').read_text())
    if not assessment['qualified']or assessment['role_sha256']['M']!=sha(OUT/'TB2/e_M.json')or full.get('cohort', 'V3')!=cohort:raise RuntimeError('Distance checks require the active independent validation cohort')
    for p in sorted((OUT/'TB2'/cohort/'trials').glob('*.json')):
        trial=json.loads(p.read_text());saved=folder/'trials'/p.name
        if saved.exists():
            r=json.loads(saved.read_text())
            if r['source_trial_sha256']!=sha(p)or r['final_build_sha256']!=sha(OUT/'P3/final_build.json'):raise RuntimeError('V3 native distance cache differs')
            rows.append(r);continue
        if trial['session']!=session_name:
            session=ReadOnlySession(trial['session']);session_name=trial['session']
        state=np.asarray(trial['state_at_decision'],float);decision=trial['decision_ns']
        times,commands=session.known_history(trial,min(int(state[0]),decision-21_000_000))
        t,q,dq,contacts=session.observed(decision,trial['end_ns'])
        if contacts:raise RuntimeError('Physical contact cannot qualify')
        ids=geometry.candidates(q[::max(1,len(q)//12)],.03)
        coarse=geometry.gaps(q[::max(1,len(q)//24)],geometry.points[ids]).min(axis=(0,2))
        choice=[int(ids[int(np.argmin(coarse))])]
        outside=np.flatnonzero((coarse>=.006)&(coarse<=.05))
        if len(outside):choice.append(int(ids[int(outside[np.argmin(abs(coarse[outside]-.02))])]))
        probes=[]
        for cell in dict.fromkeys(choice):
            actual_signed=float(geometry.gaps(q,geometry.points[cell:cell+1]).min());actual=max(0.,actual_signed)
            grid=np.ones(33212,np.uint8);grid[cell]=0
            prediction=model.native.evaluate(state[1:8],state[8:15],int(state[0]),decision,times,commands,grid)
            lower=prediction['tube_lower_m'];passed=np.isfinite(lower)and lower<=actual+1e-12
            probes.append(dict(cell=cell,point_m=geometry.points[cell].tolist(),predicted_tube_lower_m=lower,actual1ms_whole_material_distance_m=actual,actual_signed_min_m=actual_signed,passed=bool(passed)))
        r=dict(index=trial['index'],passed=all(x['passed']for x in probes),probes=probes,source_trial_sha256=sha(p),final_build_sha256=sha(OUT/'P3/final_build.json'),native_library_sha256=model.native.binary_sha256,physical_pre_post_poses=len(q),state_age_ns=decision-int(state[0]))
        save(saved,r);rows.append(r)
        if len(rows)%40==0:print('S2 final native V3 distance',len(rows),'/',480,'passed',sum(r['passed']for r in rows),flush=True)
    passed=len(rows)==480 and all(r['passed']for r in rows)
    result=dict(qualified=passed,cohort=cohort,trials=len(rows),passed=sum(r['passed']for r in rows),probe_count=sum(len(r['probes'])for r in rows),
        final_build_sha256=sha(OUT/'P3/final_build.json'),whole_material_envelope_receipt_sha256=sha(OUT/'qualification/TB2_M_pending21.json'),
        universal_argument='Conditional on the independently checked whole-material containment at each1ms physical pose, distance(predicted swept material, UNKNOWN)-e_M is no greater than actual material distance for any UNKNOWN center, by the triangle inequality. The continuous primitive proof supplies the predicted lower bound. This argument applies to the tested cohort; it does not prove an empirical error table covers all untested motion.',
        scope=cohort+':480 untouched physical trials, re-evaluated with final native reader. The additional lattice-probe evaluations are offline and are not new physical trials or substitutes for actual dangerous/boundary injection cohorts.')
    save(folder/'result.json',result);print('S2 native V3 distance',result,flush=True)
    if not passed:raise RuntimeError('Final native distance exceeds actual independent material distance')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--cohort',choices=['V3','V4'],default='V3');args=parser.parse_args()
    with allocation('Offline S2 final native lower-bound check on independent physics'):run(args.cohort)
