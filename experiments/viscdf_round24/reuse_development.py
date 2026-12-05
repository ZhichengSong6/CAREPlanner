"""Reuse SHA-bound, already computed0..50ms old per-bin error features.

Only old validation1, now development, has these complete retained features.
Counts are independently reconstructed from recorded times/reference speeds.
This never adds a trial or uses future independent validation.
"""
import sys,json
import numpy as np
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from tb1_measure import PHYSICS,planned_origin
from tb1_materials import bins,bin_speed

def run():
    model=json.loads((R23/'TB1/parameters.json').read_text());lever=np.array([model['lever_m'][l] for l in LINKS]);sessions={};done=0
    header=WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'
    if sha(header)!=model['implementation_sha256'] or model['latency_ns']!=21_000_000:raise RuntimeError('Prediction identity changed')
    for file in sorted((R23/'TB1/correction1_development/validation1').glob('*.json')):
        old=json.loads(file.read_text());source=R23/'TB1/validation1/trials'/('%04d.json'%old['index']);row=json.loads(source.read_text())
        if old['source_trial_sha256']!=sha(source) or old['latency_ns']!=21_000_000:raise RuntimeError('Retained feature source mismatch')
        target=OUT/'TB2/development/validation1'/file.name
        if target.exists():continue
        summary=json.loads((R23/'TB1/validation1/features'/file.name).read_text())
        physics=Path(row['session'])/'physics.bin'
        if physics not in sessions:sessions[physics]=np.memmap(physics,dtype=PHYSICS,mode='r',shape=(physics.stat().st_size//PHYSICS.itemsize,))
        trace=sessions[physics];i=np.searchsorted(trace['ns'],row['start_ns']-1_000_000);j=np.searchsorted(trace['ns'],row['end_ns'],side='right')
        ns=trace['ns'][i:j];times=np.column_stack((ns-1_000_000,ns)).reshape(-1);times=times[(times>=row['start_ns'])&(times<=row['end_ns'])]
        with np.load(row['raw']) as z:reference=z['reference'].copy()
        normal=times[(times<row['decision_ns'])&(times>=reference[0,0])&(times<=reference[-1,0])]
        v=np.column_stack([np.interp(normal,reference[:,0],reference[:,8+k]) for k in range(7)]);nb=bins(bin_speed(lever,v))
        _,planned_v=planned_origin(row);pb=bins(bin_speed(lever,planned_v[None]))[0];mb=bins(summary['predicted_origin_material_speed_mps'])
        nc=[];mc=[]
        for link in range(7):
            counts=np.bincount(nb[:,link],minlength=19);counts[pb[link]]+=summary['planned_stop_samples']
            n={str(b):int(n) for b,n in enumerate(counts) if n};m={str(int(mb[link])):summary['brake_samples']}
            if set(n)!=set(old['per_bin_error_max_m']['normal'][link]) or set(m)!=set(old['per_bin_error_max_m']['brake'][link]):raise RuntimeError('Retained feature/count domain mismatch')
            nc.append(n);mc.append(m)
        record=dict(cohort='validation1',index=row['index'],source_trial_sha256=sha(source),predictor_sha256=sha(header),
            maxima_m=dict(M=old['per_bin_error_max_m']['brake'],S=old['per_bin_error_max_m']['normal']),
            counts=dict(M=mc,S=nc),state_ages_ns=old['evaluated_state_ages_ns'],normal_samples=len(normal),
            planning_stop_samples=summary['planned_stop_samples'],measured_stop_samples=summary['brake_samples'],
            controller_fingerprint=row['controller_fingerprint'],latency_ns=21_000_000,
            reused_exact_old_feature=dict(path=str(file),sha256=sha(file),counts_reconstructed=True))
        save(target,record);done+=1
    save(OUT/'TB2/reused_development.json',dict(trials=done,cohort='TB1_validation1',independent=False,role='Old development features only',predictor_sha256=sha(header)))
    print('Verified old age-swept development feature reuse',done)

if __name__=='__main__':run()
