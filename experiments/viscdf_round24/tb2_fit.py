"""Fit split TB2 roles from all1260 OLD trials; no new validation is fitted.

The canonical predictor,21ms latency and physical actuation are unchanged.
Old session bytes and integrity receipts are read only.
"""
import json,sys
import numpy as np
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from tb1_measure import Session,PHYSICS,feature,load_trials
from command_proof import WIRE
from tb1_materials import LINKS,SPEED_UPPER,levers,description
from tb1_motion import Motion

class ReadOnlySession(Session):
    def __init__(self,path):
        self.path=Path(path)
        from physical_archives import source
        file=source(self.path/'physics.bin');self.trailing_bytes=file.stat().st_size%PHYSICS.itemsize
        self.physics=np.memmap(file,dtype=PHYSICS,mode='r',shape=(file.stat().st_size//PHYSICS.itemsize,))
        if not len(self.physics) or np.any(np.diff(self.physics['ns'])!=1_000_000):raise RuntimeError('Physical interior gap')
        parts=[]
        originals=set((self.path/'command_audit').glob('*.bin'))|{Path(str(p)[:-3]) for p in (self.path/'command_audit').glob('*.bin.gz')}
        for original in sorted(originals):
            file=source(original)
            if file.stat().st_size%WIRE.itemsize:raise RuntimeError('Partial producer record')
            a=np.fromfile(str(file),WIRE)
            if len(a) and (a['seq'][0]!=1 or np.any(np.diff(a['seq'].astype(np.int64))!=1)):raise RuntimeError('Producer sequence gap')
            parts.append(a)
        data=np.concatenate(parts);self.commands=data[data['stage']==3];self.commands=self.commands[np.argsort(self.commands['end'],kind='stable')]

def maxima(f,phase):
    errors=f[phase+'_error'];indices=f[phase+'_bins']
    if phase=='brake':indices=np.repeat(indices[None],len(errors),axis=0)
    output=[];counts=[]
    for j in range(7):
        row={};n={}
        for b in np.unique(indices[:,j]):
            select=indices[:,j]==b;row[str(int(b))]=float(errors[select,j].max());n[str(int(b))]=int(select.sum())
        output.append(row);counts.append(n)
    return output,counts

def run():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    old_parameters=R23/'TB1/parameters.json';baseline=json.loads(old_parameters.read_text())
    header=WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'
    if sha(header)!=baseline['implementation_sha256'] or baseline['latency_ns']!=21_000_000:raise RuntimeError('TB1 predictor/L changed')
    rows=sum([load_trials(c) for c in ('fit','validation1','validation2')],[])
    if len(rows)!=1260:raise RuntimeError('All1260 old trials required')
    oracle=Oracle();parts,geometry_sha=materials();lever=levers(oracle,parts);motion=Motion();sessions={}
    aggregates={role:np.full((7,len(SPEED_UPPER)),np.nan) for role in ('M','S')};counts={role:np.zeros((7,len(SPEED_UPPER)),np.int64) for role in ('M','S')}
    receipts=[];ages=set()
    for number,row in enumerate(rows):
        target=OUT/'TB2/development'/row['cohort']/('%04d.json'%row['index'])
        source=R23/'TB1'/row['cohort']/'trials'/('%04d.json'%row['index']);source_sha=sha(source)
        if target.exists():
            record=json.loads(target.read_text())
            if record['source_trial_sha256']!=source_sha or record['predictor_sha256']!=sha(header):raise RuntimeError('Development cache identity changed')
        else:
            if row['controller_fingerprint']!=CONTROLLER:raise RuntimeError('Wrong controller in development')
            if row['session'] not in sessions:sessions[row['session']]=ReadOnlySession(row['session'])
            f=feature(row,sessions[row['session']],motion,oracle,parts,lever,21_000_000,validate_recorded_state_ages=True)
            m,nm=maxima(f,'brake');s,ns=maxima(f,'normal')
            record=dict(cohort=row['cohort'],index=row['index'],source_trial_sha256=source_sha,predictor_sha256=sha(header),
                maxima_m=dict(M=m,S=s),counts=dict(M=nm,S=ns),state_ages_ns=f['evaluated_state_ages_ns'],
                normal_samples=f['normal_samples'],planning_stop_samples=f['planned_stop_samples'],measured_stop_samples=f['brake_samples'],
                controller_fingerprint=row['controller_fingerprint'],latency_ns=21_000_000)
            save(target,record)
        for role in ('M','S'):
            for j in range(7):
                for key,value in record['maxima_m'][role][j].items():
                    b=int(key);old=aggregates[role][j,b];aggregates[role][j,b]=value if np.isnan(old) else max(old,value)
                    counts[role][j,b]+=record['counts'][role][j][key]
        ages.update(record['state_ages_ns']);receipts.append(dict(cohort=row['cohort'],index=row['index'],sha256=sha(target)))
        if (number+1)%20==0:print('TB2 development',number+1,'/1260; age_max_ms',max(ages)/1e6,flush=True)
    result={}
    for role in ('M','S'):
        model={k:baseline[k] for k in ('latency_ns','maximum_state_age_ns','limiter_period_ns','acceleration_rad_s2','hard_floor_m','lever_m')}
        e={};raw={};observed={}
        for j,link in enumerate(LINKS):
            maximum=aggregates[role][j]
            e[link]=[None if np.isnan(v) else float(1.2*np.nanmax(maximum[:b+1])+1e-9) for b,v in enumerate(maximum)]
            raw[link]=[None if np.isnan(v) else float(v) for v in maximum];observed[link]=counts[role][j].tolist()
        model.update(schema='care_tb2_split_v1',role=role,qualified=False,e_m=e,raw_error_max_m=raw,observations=observed,
            speed_upper_mps=SPEED_UPPER.tolist(),implementation_sha256=sha(header),geometry_sha256=geometry_sha,
            development_trials=1260,development_cohorts=['TB1_fit','TB1_validation1','TB1_validation2'],
            independent_validation_included=False,state_age_coverage_ns=sorted(ages),method=description(),
            source_definition='Measured-state-origin brake phase only, all recorded ages0..50ms' if role=='M' else 'Maximum of normal reference tracking and planning-reference-origin stop; one unsplit S table')
        file=OUT/'TB2'/('e_'+role+'.json')
        if file.exists() and json.loads(file.read_text())!=model:raise RuntimeError('Never silently refit a frozen role table')
        save(file,model);result[role]=dict(path=str(file),sha256=sha(file))
    save(OUT/'TB2/fit.json',dict(role_tables=result,predictor_sha256=sha(header),development=receipts,
        state_age_coverage_ms=sorted({round(a/1e6,6) for a in ages}),qualified=False,correction_budget_M=1,correction_budget_S=0))
    print('TB2 role tables frozen',result,flush=True)

if __name__=='__main__':
    with allocation('TB2 offline fit1260'):run()
