"""Replay complete signed and observed material-point excursions on recorded ODE states."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brake_start_trials import EDGES,MODEL,STUDY,read
from calibrate_tracking_envelope import displacements,save_json,sha
from round9_physical_sources import LINKS,Trial,W,geometry,groups


def bin_index(v):
    return np.searchsorted(EDGES,v,side='left')


def geometry_rows(trial):
    """Keep the real left and right control records, including simultaneous native stop."""
    i=np.flatnonzero(trial.ns>=trial.native['trigger_ns']-50_000_000)
    g,solids=geometry(W/MODEL)
    poses=g.poses(LINKS,np.vstack((trial.phy['q'][i],trial.phy['post_q'][i],trial.sq[i],
                                   trial.prior[i,1:8],trial.issued[i,1:8])))
    start=int(i[0]);before=trial.before-start;after=trial.after-start
    prior=before[trial.owned_prior[trial.before]]
    headers=trial.observed_sources-start
    for link in LINKS:
        actual,post,signed,issued,brake=np.split(poses[link],5)
        yield link,solids[link],actual,post,[(before,signed,'signed','signed'),
                (prior,issued,'issued','issued'),(before,signed,'signed','measured'),
                (prior,issued,'issued','measured'),(headers,actual,'measured_header','measured'),
                (after,brake,'issued_brake','measured')],i


def material_witness(anchor,physical,solid):
    lower,upper=displacements(np.broadcast_to(anchor,physical.shape),physical,solid)
    winner=int(np.argmax(lower))
    return float(lower[winner]),float(np.max(upper)),winner


def audit(job, trial=None, physical_tail=None):
    cohort,path,model=job;x=trial if trial is not None else Trial(cohort,path);r=x.identity_record()
    r.update(domain=[],cells=[],overruns=[],uncertain=[],outside_domain_enclosures=[])
    if physical_tail is not None and len(physical_tail):
        if physical_tail['ns'][0]!=x.ns[-1]+1_000_000 or np.any(np.diff(physical_tail['ns'])!=1_000_000):
            raise ValueError('Non-contiguous physical settling evidence')
        if np.any(physical_tail['contacts']):
            raise ValueError('Calibration contact during physical settling')
        g,_=geometry(W/MODEL)
        tail_geometry=g.poses(LINKS,np.vstack((physical_tail['q'],physical_tail['post_q'])))
    else:
        tail_geometry=None
    for link,solid,act,post,roles,inds in geometry_rows(x):
        tab=model['links'][link];cap=tab['max_calibrated_speed_mps'];lev=tab['lever_m']
        measured=np.abs(x.phy['v'])@lev;signed=np.abs(x.sv)@lev;issued=np.abs(x.prior[:,8:15])@lev
        header=np.abs(x.measured[:,8:15])@lev
        speeds=dict(measured=measured[inds],signed=signed[inds],issued=issued[inds])
        trig=int(np.searchsorted(x.ns,x.native['trigger_ns']))
        for label,times,v in [('physical_integration',np.flatnonzero(x.ns>=r['begin_ns']),measured),
                              ('signed_command_before_retirement',x.active,signed),
                              ('issued_before_retirement',x.active[x.owned_prior[x.active]],issued),
                              ('received_joint_header',np.flatnonzero(x.known_joint_header),header)]:
            outside=times[v[times]>cap]
            if len(outside):
                j=int(outside[np.argmax(v[outside])]);r['domain'].append(dict(link=link,source=label,speed_mps=float(v[j]),
                       cap_mps=cap,stamp_ns=int(x.ns[j]),outside_frames=len(outside),beyond_fault_multiplier=bool(v[j]>1.05*cap)))
        times=x.ns[inds]
        if tail_geometry is not None:
            # Tail states extend the actual excursion of earlier owned references.
            # They never grant ownership to new commands issued after STOPPED_HOLD.
            tail_speed=np.maximum(np.abs(physical_tail['v'])@lev,np.abs(physical_tail['post_v'])@lev)
            outside=np.flatnonzero(tail_speed>cap)
            if len(outside):
                j=int(outside[np.argmax(tail_speed[outside])])
                r['domain'].append(dict(link=link,source='physical_settling',speed_mps=float(tail_speed[j]),
                                     cap_mps=cap,stamp_ns=int(physical_tail['ns'][j]),outside_frames=len(outside),
                                     beyond_fault_multiplier=bool(tail_speed[j]>1.05*cap)))
            pre_tail,post_tail=np.split(tail_geometry[link],2)
            act=np.concatenate((act,pre_tail));post=np.concatenate((post,post_tail))
            times=np.concatenate((times,physical_tail['ns']))
        trajectory=np.stack((act,post),axis=1).reshape(-1,4,4)
        step=displacements(act,post,solid)[1]
        if len(step)>1:step[:-1]+=displacements(post[:-1],act[1:],solid)[1]
        path_upper=np.cumsum(step[::-1])[::-1]
        for ids,poses,anchor,speed_role in roles:
            if not len(ids):continue
            v=speeds[speed_role][ids];bins=bin_index(v)
            if np.any(bins>=len(EDGES)):raise ValueError('Speed beyond recorded bins')
            e=displacements(poses[ids],act[ids],solid)[1]
            terminal=displacements(poses[ids],np.broadcast_to(post[-1],poses[ids].shape),solid)[0]
            key=f'{anchor}/{speed_role}';measured_only=(anchor=='measured_header')
            for b in np.unique(bins):
                b=int(b);in_bin=bins==b
                for inside in (True,False):
                    jj=np.flatnonzero(in_bin & ((v<=cap)==inside))
                    if not len(jj):continue
                    limit=tab['s_m'][b] if measured_only else tab['r_m'][b]-model['hard_floor_m'] if tab['r_m'][b] is not None else None
                    if limit is None:
                        if inside:raise ValueError('Unsupported advertised G2 bin')
                        r['outside_domain_enclosures'].append(dict(link=link,source=key,bin=b,sources=len(jj),speed_supported=False));continue
                    cap_upper=e[jj]+path_upper[ids[jj]];low=terminal[jj].copy();high=cap_upper.copy()
                    for local in np.flatnonzero(cap_upper>limit+1e-10):
                        j=int(jj[local]);a=int(ids[j]);lo,hi,k=material_witness(poses[a],trajectory[2*a:],solid)
                        low[local]=lo;high[local]=min(hi,cap_upper[local]);dest=a+k//2
                        if high[local]<=limit+1e-10:continue
                        finish=trajectory[2*a+k];stop_hi=float(displacements(act[a:a+1],finish[None],solid)[1][0])
                        if lo>e[j]+stop_hi+1e-10:raise ValueError('Inconsistent same-material triangle')
                        witness=dict(link=link,anchor=anchor,speed_role=speed_role,bin=b,domain=inside,
                            source_ns=int(times[a]),source_reference_stamp_ns=int(x.prior[inds[a],0] if anchor=='issued' else x.issued[inds[a],0] if anchor=='issued_brake' else times[a]),
                            trigger_ns=x.native['trigger_ns'],actual_source_mps=float(measured[inds[a]]),signed_source_mps=float(signed[inds[a]]),
                            issued_source_mps=float(np.abs(x.issued[inds[a],8:15])@lev if anchor=='issued_brake' else issued[inds[a]]),
                            actual_at_trigger_mps=float(measured[trig]),signed_at_trigger_mps=float(signed[trig]),issued_at_trigger_left_mps=float(issued[trig]),
                            surface_lower_m=lo,surface_upper_m=float(high[local]),radius_m=tab['r_m'][b],allowance_m=limit,
                            source_e_upper_m=float(e[j]),source_s_to_witness_upper_m=stop_hi,
                            lower_excess_m=lo-limit,upper_excess_m=float(high[local]-limit),target_ns=int(times[dest]),target_side=('pre','post')[k%2])
                        field='overruns' if lo>limit+1e-10 else 'uncertain'
                        if inside:r[field].append(witness)
                    entry=dict(link=link,source=key,bin=b,sources=len(jj),allowed_m=limit,
                          observed_material_lower_m=float(np.max(low)),proved_material_upper_m=float(np.max(high)),
                          lower_excess_m=float(np.max(low)-limit),upper_excess_m=float(np.max(high)-limit))
                    r['cells' if inside else 'outside_domain_enclosures'].append(entry)
    r['all_executed_roles_in_domain']=not r['domain']
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6);a=p.parse_args();root=a.workspace.resolve();out=a.output
    model=read(a.model);jobs=[(c,f,model) for c in groups(root,False) for f in sorted((c/'trials').glob('*.json'))]
    if len(jobs)!=227:raise ValueError('Missing registered I1 physical trial')
    out.mkdir(parents=True,exist_ok=True);individual=out/'material_trials';individual.mkdir(exist_ok=True)
    method=sha(Path(__file__))+sha(Path(__file__).with_name('round9_physical_sources.py'));modelsha=sha(a.model)
    rows=[];todo=[]
    for c,f,m in jobs:
        dst=individual/(c.name+'_'+f.stem+'.json')
        if dst.exists():
            old=read(dst)
            if old.get('model_sha256')==modelsha and old.get('method_sha')==method and old['conditional_source_trial_sha256']==sha(f):
                rows.append(old);continue
        todo.append((c,f,m))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(audit,todo,chunksize=1):
            r.update(model_sha256=modelsha,method_sha=method);rows.append(r)
            save_json(individual/f"{r['cohort']}_{r['index']:04d}.json",r)
    if len({r['raw_control_sha256'] for r in rows})!=len(rows) or len({(r['session'],r['actual_owner_ns']) for r in rows})!=227:
        raise ValueError('Duplicate physical trial identity')
    brief=[dict(cohort=r['cohort'],index=r['index'],session=r['session'],owner=r['actual_owner_ns'],domain=not bool(r['domain']),
             query_count=sum(x['sources'] for x in r['cells']),confirmed=len(r['overruns']),possible_only=len(r['uncertain']),
             max_upper_excess_m=max(x['upper_excess_m'] for x in r['cells']),
             source=str((individual/f"{r['cohort']}_{r['index']:04d}.json").relative_to(out))) for r in sorted(rows,key=lambda x:(x['cohort'],x['index']))]
    numeric=all(r['confirmed']==r['possible_only']==0 for r in brief)
    gate=dict(qualified=numeric,approved_model_path=str(a.model.resolve()) if numeric else None,
         sha256=modelsha,trials=227,trial_count=227,in_domain_all_roles=sum(r['domain'] for r in brief),
         all_227_with_in_domain_material_pass=numeric,outside_calibration_trial_count=sum(not r['domain'] for r in brief),
         all_227_all_roles_within_calibration=all(r['domain'] for r in brief),confirmed_trials=sum(r['confirmed']>0 for r in brief),
         possible_only_trials=sum(r['possible_only']>0 and r['confirmed']==0 for r in brief),
         fit_uses_these_227='i1_physical_refit' in model,domain_contract='Unchanged per-link calibrated cap. Numerical pass only covers supported indexed roles. The historical test stand did not enable the task speed cap. An out-of-domain sample is a required veto, not a successful execution.',
         domains={l:model['links'][l]['max_calibrated_speed_mps'] for l in LINKS},per_trial=brief)
    # Publishing a deployment gate additionally requires the full start replay.
    # A later rerun of the original benchmark cannot replace that final gate.
    assessment='gate.json' if 'i1_physical_refit' in model else 'original_gate.json'
    save_json(out/assessment,gate)
    with (out/'trial_review.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(brief[0]));w.writeheader();w.writerows(brief)
    print({k:v for k,v in gate.items() if k not in ('per_trial','domains','domain_contract')},flush=True)


if __name__=='__main__':main()
