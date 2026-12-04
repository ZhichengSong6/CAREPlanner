"""Fit/freeze B3 from fresh F0 evidence; independent evidence never fits it."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import numpy as np
from common import WORKTREE, OUT, ACCELERATION, sha, save
from b3_design import NODES


class Box:
    def __init__(self):
        source=Path(__file__).with_name('b3_bound_api.cpp')
        header=WORKTREE/'src/care_confidence_map/include/care_confidence_map/brake_bound_b3.hpp'
        self.hash=sha(source)+sha(header)
        binary=Path('/tmp')/('care_b3_bound_'+self.hash[:16]+self.hash[-16:]+'.so')
        if not binary.exists():
            subprocess.run(['c++','-std=c++14','-O3','-shared','-fPIC',
                '-I'+str(WORKTREE/'src/care_confidence_map/include'),str(source),'-o',str(binary)],check=True)
        self.lib=ct.CDLL(str(binary));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        self.lib.b3_box.argtypes=[a,ct.c_double,a,a,ct.c_double,a];self.lib.b3_box.restype=ct.c_int
        self.lib.b3_error.restype=ct.c_char_p
    def __call__(self,lever,speed,age,velocity_box=None):
        out=np.empty(10);result=self.lib.b3_box(np.array(lever,float),float(speed),np.array(ACCELERATION,float),
                                             np.array([2.]*7 if velocity_box is None else velocity_box,float),float(age),out)
        if result:raise ValueError(self.lib.b3_error().decode())
        return out


def read_features(cohort):
    return [json.loads(p.read_text()) for p in sorted((OUT/'B3/features'/('B3_'+cohort)).glob('*.json'))]


def check(table,feature):
    errors=[]
    if not feature.get('valid'):return [dict(kind='invalid_evidence',error=feature.get('error'))]
    if not feature['physical_stop']['physical_rest_confirmed']:errors.append(dict(kind='physical_rest_unconfirmed'))
    if feature['physical_stop']['any_post_stop_contact']:errors.append(dict(kind='contact'))
    maximum=feature.get('maximum_actual_abs_joint_velocity_rad_s')
    if maximum is None:errors.append(dict(kind='missing_actual_joint_velocity_domain'))
    elif any(v>limit+1e-6 for v,limit in zip(maximum,table['velocity_limits_rad_s'])):
        errors.append(dict(kind='joint_velocity_domain',maximum=maximum))
    for kind,key in [('e','tracking_cells'),('s','physical_phase_cells'),('role','role_cells')]:
        for cell in feature[key]:
            tab=table['links'][cell['link']];b=cell['bin']
            if b>=len(NODES):errors.append(dict(kind='out_of_domain',cell=cell));continue
            allowed=tab['e_m'][b] if kind=='e' else tab['s_m'][b]
            if kind=='role' and not cell['source'].startswith('measured_header/'):
                allowed+=tab['e_m'][b]
            actual=cell['proved_material_upper_m'] if kind=='role' else cell['upper_m']
            if actual>allowed+1e-10:errors.append(dict(kind=kind,link=cell['link'],bin=b,actual_m=actual,allowed_m=allowed,source=cell.get('source')))
    return errors


def fit():
    folder=OUT/'B3';file=folder/'brake_table_B3.json'
    if (folder/'freeze.json').exists():raise RuntimeError('B3 already frozen; never silently refit')
    design=json.loads((folder/'fit/design.json').read_text());features=read_features('fit')
    if len(features)!=len(design['rows']) or len(features)<300:raise RuntimeError('Complete >=300-trial fit cohort required')
    if any(not f.get('valid') for f in features):raise RuntimeError('Malformed fit evidence remains; do not discard it')
    if any(not f['physical_stop']['physical_rest_confirmed'] or f['physical_stop']['any_post_stop_contact'] for f in features):
        raise RuntimeError('Every fit stop must be physically confirmed and contact-free')
    # Include the complete I1 source age plus observed actuator reaction, with
    # at least the inherited71ms full response guard. No tracking e is added.
    reaction=max(float(f['timing']['tau_s']) for f in features)
    age=max(.071,.05+reaction+.001);box=Box();links={};raws={};details=[]
    for link in design['links']:
        empirical=np.zeros(len(NODES));counts=np.zeros(len(NODES),int)
        for f in features:
            for c in f['tracking_cells']:
                if c['link']==link:empirical[c['bin']]=max(empirical[c['bin']],c['upper_m']);counts[c['bin']]+=1
        # Unobserved e bins use the fresh global tracking maximum. This is an
        # explicit bounded-data fallback, never an extrapolation of a low bin.
        e=np.maximum.accumulate(np.where(counts>0,1.2*empirical,1.2*empirical.max()))
        lever=design['lever_m'][link]
        raw=np.array([box(lever,v,age)[2] for v in NODES]);raws[link]=raw
        links[link]=dict(lever_m=lever,e_m=e.tolist(),fresh_e_samples_per_bin=counts.tolist(),
            max_calibrated_speed_mps=float(np.dot(lever,[2.]*7)),
            domain='Full frozen joint box, initial sum lever*abs(dq) <= selected bin upper; impossible link speeds saturate at full box')
    ratios=[]
    for f in features:
        for key in ('physical_phase_cells','role_cells'):
            for c in f[key]:
                link,b=c['link'],c['bin'];value=c.get('proved_material_upper_m',c.get('upper_m'))
                allowance=0. if key=='physical_phase_cells' or c['source'].startswith('measured_header/') else links[link]['e_m'][b]
                ratio=max(0.,value-allowance)/raws[link][b]
                ratios.append(dict(ratio=ratio,index=f['index'],link=link,bin=b,source=c.get('source','physical')))
    worst=max(ratios,key=lambda r:r['ratio']);k=max(1.,1.15*worst['ratio'])
    for link,tab in links.items():
        s=np.maximum.accumulate(k*raws[link]);tab['s_m']=s.tolist()
        tab['r_m']=(.005+np.array(tab['e_m'])+s).tolist()
    table=dict(schema='care_brake_table_B3_v1',name='B3',hard_floor_m=.005,speed_upper_mps=NODES,
        acceleration_rad_s2=ACCELERATION,velocity_limits_rad_s=[2.]*7,
        guard=dict(latency_s=age,I1_state_age_s=.05,maximum_fit_actuator_reaction_s=reaction),
        k=k,worst_fit_ratio=worst,links=links,shared_bound_source_sha256=box.hash,
        e_accounting='r=h+e+s. Fresh same-material tracking e is counted once; s has no2e term.',
        analytic_bound='Full joint-box convex unsaturated relaxation of velocity-capped delay+braking, exact vertex enumeration; per-axis3/3/4/4/6/6/6. Same C++ header for future monitor.',
        validation_used_for_fit=False,validated=False,model_retrained=False)
    errors=[dict(index=f['index'],errors=check(table,f)) for f in features]
    if any(r['errors'] for r in errors):save(folder/'fit_fit_failures.json',errors);raise RuntimeError('Constructed table fails fit evidence')
    save(file,table)
    save(folder/'freeze.json',dict(sha256=sha(file),fit_trials=len(features),independent_exposures=0,
        design_sha256=sha(folder/'fit/design.json'),shared_bound_source_sha256=box.hash,
        feature_sha256={str(p):sha(p) for p in sorted((folder/'features/B3_fit').glob('*.json'))},
        controller_sha256=design['frozen_controller_sha256'],tracker_sha256=design['frozen_tracker_sha256'],
        approved_for_task_windows=False))
    print('B3 frozen',sha(file),'k',k,'age',age,flush=True)


def validate(cohort):
    file=OUT/'B3/brake_table_B3.json';table=json.loads(file.read_text());freeze=json.loads((OUT/'B3/freeze.json').read_text())
    if sha(file)!=freeze['sha256']:raise RuntimeError('Frozen B3 changed')
    features=read_features(cohort);design=json.loads((OUT/'B3'/cohort/'design.json').read_text())
    if len(features)!=len(design['rows']):raise RuntimeError('Incomplete independent cohort')
    records=[]
    for f in features:
        errors=check(table,f);target=design['rows'][f['index']]
        speed=f.get('actual_trigger_speed_mps',{}).get(target['target_link'])
        records.append(dict(index=f['index'],passed=not errors,errors=errors,target_link=target['target_link'],
            target_trigger_speed_mps=speed,highest20_speed=bool(speed is not None and speed>=.8*2.26)))
    minimum=50 if cohort.startswith('near_zero') else 300
    high=sum(r['highest20_speed'] for r in records)
    passed=len(records)>=minimum and all(r['passed'] for r in records) and (cohort.startswith('near_zero') or high>=60)
    save(OUT/'B3'/cohort/'assessment.json',dict(passed=passed,trials=len(records),covered=sum(r['passed'] for r in records),
         upper20_trials=high,table_sha256=freeze['sha256'],rows=records,validation_used_for_fit=False))
    print('B3',cohort,'covered',sum(r['passed'] for r in records),'/',len(records),'high',high,'passed',passed,flush=True)


def correct_domain():
    folder=OUT/'B3';file=folder/'brake_table_B3.json';freeze=json.loads((folder/'freeze.json').read_text())
    table=json.loads(file.read_text())
    if freeze.get('correction_used',0):raise RuntimeError('The single B3 correction was already used')
    if sha(file)!=freeze['sha256']:raise RuntimeError('Unregistered table change')
    features=[json.loads(p.read_text()) for d in (folder/'features').glob('retrospective_*') for p in d.glob('*.json')]
    if len(features)!=2070 or any(not f.get('valid') for f in features):raise RuntimeError('Resolve every historical source first')
    old_errors=[e for f in features for e in check(table,f)]
    if not old_errors or any(e['kind']!='joint_velocity_domain' for e in old_errors):raise RuntimeError('Domain-only correction precondition not met')
    measured=np.max(np.array([f['maximum_actual_abs_joint_velocity_rad_s'] for f in features]),axis=0)
    # Account for actual ODE velocity, rather than equating a command cap with
    # a physical-state cap.0.1% extra, rounded OUT to1mrad/s, on top of the
    # measured extrema; commanded velocity caps remain exactly2rad/s.
    domain=(np.ceil((np.maximum(2.,measured)*1.001+1e-6)*1000)/1000).tolist()
    revision=folder/'revisions/v1';revision.mkdir(parents=True,exist_ok=True)
    if (revision/'brake_table_B3.json').exists():raise RuntimeError('Initial candidate snapshot already exists')
    (revision/'brake_table_B3.json').write_bytes(file.read_bytes())
    (revision/'freeze.json').write_bytes((folder/'freeze.json').read_bytes())
    box=Box()
    for link,t in table['links'].items():
        raw=np.array([box(t['lever_m'],v,table['guard']['latency_s'],domain)[2] for v in NODES])
        t['s_m']=np.maximum.accumulate(np.maximum(t['s_m'],table['k']*raw)).tolist()
        t['r_m']=(.005+np.array(t['e_m'])+np.array(t['s_m'])).tolist()
        t['max_calibrated_speed_mps']=float(np.dot(t['lever_m'],domain))
    table.update(velocity_limits_rad_s=domain,command_velocity_limits_rad_s=[2.]*7,
        previous_candidate_sha256=freeze['sha256'],correction_used=1,
        correction='Physical joint-speed box includes measured ODE overshoot of the command cap; no change to3/3/4/4/6/6/6, e, k or control binaries')
    for f in features+read_features('fit')+read_features('validation1')+read_features('near_zero'):
        if check(table,f):raise RuntimeError('Domain correction leaves an uncovered recorded source')
    save(file,table)
    save(folder/'domain_correction.json',dict(previous_sha256=freeze['sha256'],sha256=sha(file),
        measured_joint_extrema_rad_s=measured.tolist(),physical_joint_box_rad_s=domain,
        command_joint_caps_rad_s=[2.]*7,e_changed=False,k_changed=False,acceleration_changed=False,
        numeric_r_never_decreased=True,correction_used=1,fresh_validation2_required=True))
    save(folder/'freeze.json',dict(freeze,sha256=sha(file),previous_sha256=freeze['sha256'],correction_used=1,
        independent_exposures=0,required_validation='validation2',approved_for_task_windows=False))
    print('B3 one correction frozen',sha(file),'physical velocity box',domain,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','validate','correct-domain']);p.add_argument('--cohort',default='validation1');a=p.parse_args()
    if a.action=='fit':fit()
    elif a.action=='correct-domain':correct_domain()
    else:validate(a.cohort)
