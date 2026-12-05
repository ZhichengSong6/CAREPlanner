"""Correct incoming acceleration strata without changing immutable fit data.

Original assessment/correction hashes remain untouched. Only the cohort
counts are supplemented using physical states strictly before the predicate.
"""
import json
import numpy as np
from round23_common import OUT,save,sha
from tb1_measure import PHYSICS,load_trials
from tb1_materials import speeds


def run():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    oracle=Oracle();parts,_=materials();all_results={}
    for cohort in ('fit','validation1','validation2'):
        rows=load_trials(cohort);sessions={}
        q=[];dq=[];pairs=[]
        for row in rows:
            file=row['session']+'/physics.bin'
            if file not in sessions:
                from pathlib import Path
                sessions[file]=np.memmap(file,dtype=PHYSICS,mode='r',shape=(Path(file).stat().st_size//PHYSICS.itemsize,))
            data=sessions[file];times=[]
            for shift in (-11_000_000,-1_000_000):
                wanted=row['decision_ns']+shift;i=np.searchsorted(data['ns'],wanted,side='right')-1
                if i<0 or int(data['ns'][i])!=wanted:raise RuntimeError('Missing exact prestop1ms physical state')
                q.append(data['state'][i,14:21].copy());dq.append(data['state'][i,21:28].copy());times.append(wanted)
            pairs.append(times)
        value=[]
        for start in range(0,len(q),128):value.extend(speeds(oracle,parts,np.asarray(q[start:start+128]),np.asarray(dq[start:start+128]),upper=False).max(axis=1).tolist())
        value=np.asarray(value).reshape(-1,2);acceleration=(value[:,1]-value[:,0])/.010
        failures=set()
        assessment=OUT/'TB1'/cohort/'assessment.json'
        if assessment.exists():failures={v['index'] for v in json.loads(assessment.read_text())['violations']}
        counts={name:dict(count=0,covered=0) for name in ('highest20','near_zero','accelerating','decelerating','multi_joint')};details=[]
        for row,velocity,accel,times in zip(rows,value,acceleration,pairs):
            feature=json.loads((OUT/'TB1'/cohort/'features'/('%04d.json'%row['index'])).read_text())
            criteria=dict(highest20=max(feature['actual_origin_material_speed_mps'])>=.8*2.05*1.1,
                near_zero=max(feature['actual_origin_material_speed_upper_mps'])<=.02,
                accelerating=bool(accel>.05),decelerating=bool(accel<-.05),multi_joint=feature['actual_multi_joints']>=2)
            for name,yes in criteria.items():
                if yes:counts[name]['count']+=1;counts[name]['covered']+=row['index'] not in failures
            details.append(dict(index=row['index'],prestop_state_ns=times,prestop_max_material_speed_mps=velocity.tolist(),
                incoming_material_acceleration_mps2=float(accel),strata=criteria))
        required=dict(highest20=60,near_zero=50,accelerating=50,decelerating=50,multi_joint=100)
        result=dict(cohort=cohort,counts=counts,requirements=required,strata_pass=all(counts[k]['count']>=v for k,v in required.items()),
            assessment_sha256=None if not assessment.exists() else sha(assessment),rows=details,
            scope='Strictly pre-predicate physical states at t-11ms and t-1ms, directional maximum material speed derivative, threshold+/-0.05m/s². Prior symmetric t+5ms classifications are superseded for reporting only. No model refit or new trials.')
        save(OUT/'TB1'/cohort/'prestop_strata.json',result);all_results[cohort]={k:result[k] for k in ('counts','strata_pass')}
        print(cohort,all_results[cohort],flush=True)
    save(OUT/'TB1/prestop_strata.json',dict(cohorts=all_results,parameter_sha256=sha(OUT/'TB1/parameters.json'),parameters_changed=False))


if __name__=='__main__':
    from exclusive_compute import allocation
    with allocation('offline TB1 incoming-phase strata correction',parallel_offline=True):run()
