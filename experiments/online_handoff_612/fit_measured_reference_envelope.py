"""Fit and challenge a two-speed material envelope without using any held-out observations."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brake_start_trials import EDGES,MODEL,STUDY,read
from calibrate_tracking_envelope import displacements,save_json,sha
from round9_physical_sources import LINKS,Trial,W,geometry,groups


def observe(job):
    cohort,path,g1,dest=job;x=Trial(cohort,path);dst=dest/(cohort.name+'_'+path.stem+'.json')
    method=sha(Path(__file__))+sha(Path(__file__).with_name('round9_physical_sources.py'))
    if dst.exists():
        cached=read(dst)
        if cached['method']==method and cached['conditional_source_trial_sha256']==sha(path):return str(dst)
    t=x.ns;g,solids=geometry(W/MODEL);posed=g.poses(LINKS,np.vstack((x.phy['q'],x.phy['post_q'],x.sq,x.prior[:,1:8],x.issued[:,1:8])))
    stop=x.native['trigger_ns'];stop_start=int(np.searchsorted(t,stop-50_000_000));log={};outside=[]
    for link in LINKS:
        tab=g1['links'][link];lev=tab['lever_m'];cap=tab['max_calibrated_speed_mps'];solid=solids[link]
        a,post,signed,issued,brake=np.split(posed[link],5)
        vm=np.abs(x.phy['v'])@lev;vs=np.abs(x.sv)@lev;vi=np.abs(x.prior[:,8:15])@lev;vb=np.abs(x.issued[:,8:15])@lev
        # The native stop is identifiable over a 50ms state-age window, and then
        # to physical rest. Precompute the true ODE arc upper and terminal witness.
        aa=a[stop_start:];pp=post[stop_start:];curve=np.stack((aa,pp),1).reshape(-1,4,4)
        delta=displacements(aa,pp,solid)[1]
        if len(delta)>1:delta[:-1]+=displacements(pp[:-1],aa[1:],solid)[1]
        upper=np.cumsum(delta[::-1])[::-1];lower=displacements(aa,np.broadcast_to(post[-1],aa.shape),solid)[0]
        refined=np.zeros(len(aa),bool)
        active_issued=x.active[x.owned_prior[x.active]];prior=x.before[x.owned_prior[x.before]]
        for label,ref,rv,error_ids,stop_ids in [('signed',signed,vs,x.active,x.before),
                ('issued',issued,vi,active_issued,prior),('brake',brake,vb,x.after,x.after)]:
            def collect(ids,metric):
                if not len(ids):return
                supported=(vm[ids]<=cap)&(rv[ids]<=cap)
                if np.any(~supported):outside.append(dict(link=link,role=label,metric=metric,samples=int(np.sum(~supported))))
                sel=ids[supported];b=np.searchsorted(EDGES,vm[sel])*len(EDGES)+np.searchsorted(EDGES,rv[sel]);v=None
                if metric=='e':v=displacements(ref[sel],a[sel],solid)[1]
                for cell in np.unique(b):
                    positions=np.flatnonzero(b==cell);absolute=sel[positions];m,f=divmod(int(cell),len(EDGES))
                    key=f'{link}/{m}/{f}';rec=log.setdefault(key,{})
                    if metric=='s':
                        j=absolute-stop_start;best=float(np.max(lower[j]))
                        for ix in j[np.argsort(-upper[j])]:
                            if upper[ix]<=best:break
                            if not refined[ix]:
                                future=curve[2*ix:];lo,hi=displacements(np.broadcast_to(aa[ix],future.shape),future,solid)
                                lower[ix]=np.max(lo);upper[ix]=max(lower[ix],min(upper[ix],np.max(hi)));refined[ix]=True
                            best=max(best,upper[ix])
                        values=upper[j]
                    else:values=v[positions]
                    best=int(np.argmax(values));i=int(absolute[best]);val=float(values[best]);entry=rec.setdefault(metric,{'n':0,'value_m':-1.})
                    entry['n']+=len(absolute)
                    if val>entry['value_m']:
                        entry.update(value_m=val,role=label,source_ns=int(t[i]),measured_mps=float(vm[i]),reference_mps=float(rv[i]))
                    if metric=='s':
                        # A command already issued in STOPPING has zero *future*
                        # response delay; its observed physical tail still counts.
                        tau=x.times['tau_s'] if label!='brake' else 0.
                        rec['tau_s']=max(tau,rec.get('tau_s',0.))
            collect(error_ids,'e');collect(stop_ids,'s')
    r=x.identity_record();r.update(method=method,observed=log,outside=outside);save_json(dst,r);return str(dst)


def aggregate(observations):
    result=defaultdict(dict)
    for path in observations:
        r=read(path);sid=r['cohort']+'/'+str(r['index'])
        for key,cells in r['observed'].items():
            cell=result[key];cell['tau_s']=max(cell.get('tau_s',0.),cells.get('tau_s',0.))
            for k in ('e','s'):
                if k not in cells:continue
                obs=cells[k];old=cell.setdefault(k,dict(samples=0,trials=0,maximum=-1.));old['samples']+=obs['n'];old['trials']+=1
                if obs['value_m']>old['maximum']:old.update(maximum=obs['value_m'],trial=sid,source=dict(obs))
    return dict(result)


def make_table(g1,summary):
    output={};n=len(EDGES)
    for link in LINKS:
        raw={}
        for m in range(n):
            for f in range(n):
                c=summary.get(f'{link}/{m}/{f}',{})
                if 'e' in c and 's' in c:raw[m,f]=c
        cells=[[None]*n for _ in range(n)]
        for (m,f),c in raw.items():
            predecessors=[p for (i,j),p in raw.items() if i<=m and j<=f]
            e=1.2*max(p['e']['maximum'] for p in predecessors);s=1.2*max(p['s']['maximum'] for p in predecessors)
            cells[m][f]=dict(e_m=e,s_m=s,r_m=.005+e+s,tau_s=1.2*max(p['tau_s'] for p in predecessors),
                 tracking_samples=c['e']['samples'],stopping_samples=c['s']['samples'],
                 tracking_trials=c['e']['trials'],stopping_trials=c['s']['trials'])
        output[link]=dict(lever_m=g1['links'][link]['lever_m'],max_calibrated_speed_mps=g1['links'][link]['max_calibrated_speed_mps'],cells=cells)
    return dict(schema='care_measured_reference_margin_offline_v1',online_eligible=False,hard_floor_m=.005,
                joint_names=g1['joint_names'],urdf_sha256=g1['urdf_sha256'],speed_upper_mps=EDGES.tolist(),
                axes=['same-tick physical speed','owned signed or issued reference speed'],
                role_rule='Sum of recorded per-link levers times absolute joint velocity on each axis. Signed and actually issued left limits are retained. The distinct right brake command is paired with current ODE velocity. Tables require physical evidence in the pair and monotone upper closure only at observed pairs.',links=output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--workers',type=int,default=7);p.add_argument('--stage',choices=['fit','validate','prospective'],required=True)
    a=p.parse_args();root=a.workspace.resolve();d=root/STUDY/'612_round9/i5';d.mkdir(parents=True,exist_ok=True);g1path=root/STUDY/'612_round7/g1/v3_age50_brake_start.json'
    g1=read(g1path);training=a.stage=='fit';cs=groups(root,training) if training else groups(root,False)[:2] if a.stage=='validate' else [d/'prospective_planned_hold']
    dest=d/'measured_pairs'/a.stage;dest.mkdir(parents=True,exist_ok=True)
    roster=[(c,f,g1,dest) for c in cs for f in sorted((c/'trials').glob('*.json'))]
    if (training and len(roster)!=1081) or (a.stage=='validate' and len(roster)!=183) or (a.stage=='prospective' and len(roster)<100):raise ValueError('Incomplete enrolled physical partition')
    with ProcessPoolExecutor(max_workers=a.workers) as ex:paths=list(ex.map(observe,roster,chunksize=1))
    if training:
        summary=aggregate(paths);model=make_table(g1,summary);model.update(fit_trials=len(paths),source_g1_sha256=sha(g1path))
        save_json(d/'training_witnesses.json',summary);save_json(d/'measured_reference_envelope.json',model)
        print('Frozen',sha(d/'measured_reference_envelope.json'),len(paths),flush=True)
        return
    validate(d,paths,a.stage)


def validate(d,paths,stage):
    model=read(d/'measured_reference_envelope.json');trials=[]
    for path in paths:
        r=read(path);excess=[];unknown=[]
        for key,metrics in r['observed'].items():
            link,m,f=key.split('/');row=model['links'][link]['cells'][int(m)][int(f)]
            if row is None:unknown.append(key);continue
            for k in ('e','s'):
                if k in metrics and metrics[k]['value_m']>row[k+'_m']+1e-10:
                    excess.append(dict(cell=key,metric=k,allowance_m=row[k+'_m'],excess_m=metrics[k]['value_m']-row[k+'_m'],**metrics[k]))
        trials.append(dict(cohort=r['cohort'],index=r['index'],raw_control_sha256=r['raw_control_sha256'],missing_cells=unknown,
                           component_exceedances=excess,outside_common_cap=r['outside'],checked_observed_cells=len(r['observed'])))
    save_json(d/(stage+'_components.json'),dict(model_sha256=sha(d/'measured_reference_envelope.json'),trials=len(trials),
           component_exceeding_trials=sum(bool(r['component_exceedances']) for r in trials),unsupported_trials=sum(bool(r['missing_cells']) for r in trials),
           outside_support_trials=sum(bool(r['outside_common_cap']) for r in trials),rows=trials))


if __name__=='__main__':main()
