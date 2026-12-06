"""The three user-registered TB3 methods; no validation-driven corrections."""
import sys
import numpy as np
from scipy.optimize import linprog
from round25_common import *


def indices(value,upper):
    return np.searchsorted(np.asarray(upper),np.where(np.asarray(value)<=1e-9,0.,value),side='left')


def fit(kind,v,e,jv,je,lever,rule):
    upper=np.asarray(rule['material_speed_upper_mps']);joint_upper=np.asarray(rule['joint_speed_upper_rad_s'])
    model=dict(method=kind,role='M',qualified=False,latency_ns=21_000_000,maximum_state_age_ns=50_000_000,
               limiter_period_ns=10_000_000,acceleration_rad_s2=[3,3,4,4,6,6,6],hard_floor_m=.005,
               lever_m=lever.tolist(),material_speed_upper_mps=upper.tolist(),joint_speed_upper_rad_s=joint_upper.tolist())
    if kind=='M-A':
        table=[]
        for k in range(7):
            b=indices(v[:,k],upper);raw=np.full(len(upper),np.nan)
            for i in np.unique(b):
                if i>=len(upper):raise RuntimeError('Development source speed exceeds registered bin domain')
                raw[i]=e[b==i,k].max()
            table.append([None if np.isnan(x)else float(1.2*np.nanmax(raw[:i+1])+1e-9)for i,x in enumerate(raw)])
        model['e_m']=table
    elif kind=='M-B':
        coefficients=[];domains=[];polish=[]
        for k in range(7):
            b=indices(v[:,k],upper);domain=float(upper[int(b.max())]);x=np.c_[np.ones(len(v)),v[:,k],v[:,k]**2]
            objective=np.array([domain,domain**2/2,domain**3/3]);needed=1.2*e[:,k]*1000
            answer=linprog(objective,A_ub=-x,b_ub=-needed,bounds=[(0,None)]*3,method='highs',
                           options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
            if not answer.success:raise RuntimeError('Registered nonnegative envelope LP failed: '+answer.message)
            coef=np.maximum(answer.x,0.);correction=max(0.,float(np.max(needed-x@coef)));coef[0]=np.nextafter(coef[0]+correction,np.inf)
            if np.any(x@coef<needed):
                # A second arithmetic residual only, with the same fixed
                # operation; never an empirical safety-factor adjustment.
                extra=max(0.,float(np.max(needed-x@coef)));coef[0]=np.nextafter(coef[0]+extra,np.inf)
            if np.any(x@coef<needed):raise RuntimeError('LP outward rounding did not enclose training constraints')
            coefficients.append((coef/1000).tolist());domains.append(domain);polish.append(correction/1000)
        model.update(coefficients_m=coefficients,domain_upper_mps=domains,numerical_intercept_polish_m=polish)
    elif kind=='M-C':
        table=[]
        for j in range(7):
            b=indices(jv[:,j],joint_upper);raw=np.full(len(joint_upper),np.nan)
            for i in np.unique(b):
                if i>=len(joint_upper):raise RuntimeError('Joint source speed exceeds registered domain')
                raw[i]=je[b==i,j].max()
            table.append([None if np.isnan(x)else float(1.2*np.nanmax(raw[:i+1])+1e-9)for i,x in enumerate(raw)])
        model['joint_error_rad']=table
    else:raise ValueError('Only the three pre-registered methods are allowed')
    return model


def evaluate(model,v,jv):
    v=np.atleast_2d(v);jv=np.atleast_2d(jv);out=np.full(v.shape,np.nan)
    if model['method']=='M-A':
        b=indices(v,model['material_speed_upper_mps']);table=np.asarray([[np.nan if x is None else x for x in row]for row in model['e_m']])
        for k in range(7):
            good=b[:,k]<table.shape[1];out[good,k]=table[k,b[good,k]]
    elif model['method']=='M-B':
        for k,(a,b,c)in enumerate(model['coefficients_m']):
            good=v[:,k]<=model['domain_upper_mps'][k];out[good,k]=a+b*v[good,k]+c*v[good,k]**2
    else:
        b=indices(jv,model['joint_speed_upper_rad_s']);table=np.asarray([[np.nan if x is None else x for x in row]for row in model['joint_error_rad']]);eps=np.full(jv.shape,np.nan)
        for j in range(7):
            good=b[:,j]<table.shape[1];eps[good,j]=table[j,b[good,j]]
        lever=np.asarray(model['lever_m'])
        for k in range(7):
            upstream=lever[k]>0;out[:,k]=(eps[:,upstream]*lever[k,upstream]).sum(axis=1)
    return out


def run():
    root=OUT/'TB3';rule=json.loads((root/'preregistration.json').read_text());domain=json.loads((root/'domain_registration.json').read_text())
    if domain['preregistration_sha256']!=sha(root/'preregistration.json'):raise RuntimeError('Selection registration changed')
    with np.load(root/'development.npz')as z:v,e,jv,je,lever=[z[k].copy()for k in('v','e','joint_v','joint_e','lever_m')];ids=z['ids'].tolist()
    if len(v)!=2424:raise RuntimeError('Require complete2424 development set')
    begun=root/'CV_started.json'
    if begun.exists():raise RuntimeError('CV already started; never replace frozen method results')
    save(begun,dict(wall_ns=time.time_ns(),domain_registration_sha256=sha(root/'domain_registration.json'),dataset_sha256=sha(root/'development.npz'),code_sha256=sha(__file__)))
    results={k:[]for k in rule['methods']}
    for iteration,seed in enumerate(rule['split_seeds']):
        order=np.random.RandomState(seed).permutation(len(v));training=order[:1939];held=order[1939:]
        split=dict(seed=seed,training_ids=[ids[i]for i in training],held_ids=[ids[i]for i in held]);save(root/'CV/splits'/('%02d.json'%iteration),split)
        for method in rule['methods']:
            model=fit(method,v[training],e[training],jv[training],je[training],lever,rule);limit=evaluate(model,v[held],jv[held]);unsupported=~np.isfinite(limit);bad=unsupported|(e[held]>limit)
            excess=np.where(np.isfinite(limit),e[held]-limit,np.nan);uncovered=np.any(bad,axis=1)
            finite=excess[np.isfinite(excess)]
            result=dict(iteration=iteration,seed=seed,method=method,training=1939,held=485,uncovered_trials=int(uncovered.sum()),unsupported_trials=int(unsupported.any(axis=1).sum()),
                        maximum_finite_excess_mm=0. if not len(finite)else max(0.,float(finite.max()*1000)),
                        maximum_signed_finite_excess_mm=None if not len(finite)else float(finite.max()*1000),
                        failed_trial_ids=[ids[held[i]]for i in np.flatnonzero(uncovered)],model=model)
            save(root/'CV'/method/('%02d.json'%iteration),result);results[method].append(result)
            print('TB3 CV',iteration+1,method,'uncovered',result['uncovered_trials'],'unsupported',result['unsupported_trials'],'maxmm',result['maximum_finite_excess_mm'],flush=True)
    summary=[]
    for method,rows in results.items():
        model=fit(method,v,e,jv,je,lever,rule);model.update(development_trials=2424,predictor_sha256=json.loads((root/'development_index.json').read_text())['predictor_sha256'],
             preregistration_sha256=sha(root/'preregistration.json'),domain_registration_sha256=sha(root/'domain_registration.json'),dataset_sha256=sha(root/'development.npz'))
        path=root/'methods'/method/'parameters.json';save(path,model)
        limit=evaluate(model,v,jv)
        if np.any(~np.isfinite(limit))or np.any(e>limit):raise RuntimeError('Full fit does not cover its own development data')
        summary.append(dict(method=method,zero_uncovered_folds=sum(r['uncovered_trials']==0 for r in rows),total_holdout_uncovered=sum(r['uncovered_trials']for r in rows),unsupported_holdout=sum(r['unsupported_trials']for r in rows),maximum_finite_excess_mm=max(r['maximum_finite_excess_mm']for r in rows),CV_eligible=all(r['uncovered_trials']==0 for r in rows),parameter_sha256=sha(path)))
    save(root/'CV/summary.json',dict(rows=summary,eligible=[r['method']for r in summary if r['CV_eligible']],method_selected=False,CF_required_for_all_three=True,registration_sha256=sha(root/'preregistration.json')))
    print('TB3 CV done',json.dumps(summary),flush=True)


if __name__=='__main__':
    with allocation('Round25 registered three-method20fold CV'):run()
