"""Validate frozen paired-speed reserves against future poses of the same physical material."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit_g2_material import geometry_rows,material_witness
from brake_start_trials import EDGES,STUDY,read
from calibrate_tracking_envelope import displacements,save_json,sha
from round9_physical_sources import Trial,groups


def trial(job):
    c,f,model=job;x=Trial(c,f);r=x.identity_record();r.update(exceedances=[],unresolved=[],no_evidence=[],out_of_domain=[],queries=0)
    for link,solids,a,post,roles,inds in geometry_rows(x):
        row=model['links'][link];lev=row['lever_m'];cap=row['max_calibrated_speed_mps'];v=np.abs(x.phy['v'][inds])@lev
        curve=np.stack((a,post),1).reshape(-1,4,4);delta=displacements(a,post,solids)[1]
        if len(a)>1:delta[:-1]+=displacements(post[:-1],a[1:],solids)[1]
        remaining=np.cumsum(delta[::-1])[::-1];seen=defaultdict(int);out=defaultdict(int)
        for ids,ref,role,index in roles:
            if not ((role,index) in (('signed','signed'),('issued','issued'),('issued_brake','measured')) and len(ids)):continue
            rv=np.abs((x.sv if role=='signed' else x.prior[:,8:15] if role=='issued' else x.issued[:,8:15])[inds[ids]])@lev
            sv=v[ids];m=np.searchsorted(EDGES,sv);n=np.searchsorted(EDGES,rv);e=displacements(ref[ids],a[ids],solids)[1]
            for j,i in enumerate(ids):
                b=int(m[j]);k=int(n[j]);key=(role,b,k);in_domain=sv[j]<=cap and rv[j]<=cap
                if not in_domain:out[key]+=1;continue
                target=row['cells'][b][k]
                if target is None:seen[key]+=1;continue
                r['queries']+=1;allowed=target['r_m']-.005
                if e[j]+remaining[i]<=allowed+1e-10:continue
                lo,up,u=material_witness(ref[i],curve[2*i:],solids);up=min(up,e[j]+remaining[i])
                if up<=allowed+1e-10:continue
                witness=dict(link=link,role=role,measured_bin=b,reference_bin=k,measured_speed_mps=float(sv[j]),
                       reference_speed_mps=float(rv[j]),source_ns=int(x.ns[inds[i]]),target_ns=int(x.ns[inds[i+u//2]]),
                       target_side=('pre','post')[u%2],excursion_lower_m=lo,excursion_upper_m=float(up),frozen_r_m=target['r_m'],material_allowance_m=allowed,
                       lower_excess_m=lo-allowed,upper_excess_m=float(up-allowed),source_e_upper_m=float(e[j]))
                r['exceedances' if lo>allowed+1e-10 else 'unresolved'].append(witness)
        for src,name in [(seen,'no_evidence'),(out,'out_of_domain')]:
            r[name].extend(dict(link=link,role=k[0],measured_bin=k[1],reference_bin=k[2],sources=v) for k,v in src.items())
    r['completed_planned_hold']=None
    if x.record['kind']=='planned_stop':
        terminal=r['begin_ns']+round(x.record['reference_knots'][-2]['t_s']*1e9);before=(x.ns>=terminal)&(x.ns<x.native['trigger_ns'])
        t=x.ns[before];moving=np.max(np.abs(x.phy['v'][before]),axis=1)>.001
        last=int(t[np.flatnonzero(moving)[-1]]+1_000_000) if np.any(moving) else terminal
        r['completed_planned_hold']=bool(len(t) and x.native['trigger_ns']-last>=50_000_000)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--prospective',action='store_true')
    p.add_argument('--workers',type=int,default=7);a=p.parse_args();root=a.workspace.resolve();d=root/STUDY/'612_round9/i5';file=d/'measured_reference_envelope.json'
    model=read(file);stage='prospective' if a.prospective else 'validate';cohorts=[d/'prospective_planned_hold'] if a.prospective else groups(root,False)[:2]
    jobs=[(c,f,model) for c in cohorts for f in sorted((c/'trials').glob('*.json'))]
    expected=read(d/'prospective_planned_hold/design.json')['planned_stops'] if a.prospective else 183
    if len(jobs)!=expected:raise ValueError('Incomplete independent physical cohort')
    with ProcessPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(trial,jobs,chunksize=1))
    split=read(d/'split.json');train={r['sha'] for r in split['training']};held={r['raw_control_sha256'] for r in rows}
    if len(held)!=len(jobs) or train & held:raise ValueError('Independent physical owner duplicated or fitted')
    components=read(d/(stage+'_components.json'))
    if components['model_sha256']!=sha(file):raise ValueError('Different component and material models')
    n=lambda key:sum(bool(r[key]) for r in rows)
    enough=n('completed_planned_hold')>=100 if a.prospective else True
    report=dict(model_sha256=sha(file),trials=len(rows),queries=sum(r['queries'] for r in rows),complete_planned_holds=n('completed_planned_hold'),
           material_exceeding_trials=n('exceedances'),possible_only_trials=sum(bool(r['unresolved']) and not r['exceedances'] for r in rows),
           unsupported_material_trials=n('no_evidence'),cap_vetoed_trials=n('out_of_domain'),
           all_component_bounds_hold=components['component_exceeding_trials']==0,component_unsupported_trials=components['unsupported_trials'],
           all_independent_trials_pass=not(n('exceedances') or n('unresolved') or n('no_evidence') or n('out_of_domain') or components['component_exceeding_trials'] or components['unsupported_trials'] or components['outside_support_trials']) and enough,
           max_physical_excess_m=max((w['lower_excess_m'] for r in rows for w in r['exceedances']),default=0.),
           rows=rows)
    save_json(d/(stage+'_material.json'),report);print({k:v for k,v in report.items() if k!='rows'})


if __name__=='__main__':main()
