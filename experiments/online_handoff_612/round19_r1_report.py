"""Read-only retrospective and deployment-speed consequences of the frozen R1."""
import argparse
from pathlib import Path
import numpy as np
from round19_protocol import stage
from round19_calibration import candidate_paths
from round18_s0 import current_table
from run_round8_regression import STUDY,load,save,digest

def cap_speed(table,link,d):
    row=table['links'][link];edges=np.asarray(table['speed_upper_mps']);cap=row['max_calibrated_speed_mps'];best=None
    for i,edge in enumerate(edges):
        if row['r_m'][i] is not None and row['r_m'][i]<=d:best=min(float(edge),cap)
    return best

def run(root):
    out=stage(root)/'r1';file,freeze=candidate_paths(out);model=load(file);_,old=current_table(root)
    assessed=load(out/'independent_retry/assessment.json')
    if digest(file)!=assessed['frozen_sha256']:raise ValueError('Candidate changed')
    retro=[];invalid=[]
    for p in sorted((out/'features').glob('*/*.json')):
        row=load(p)
        if row['pool'].startswith('R19_independent'):continue
        if not row['valid']:invalid.append(dict(pool=row['pool'],index=row['index'],error=row['error']));continue
        faults=[]
        for kind,key in [('e','tracking_cells'),('physical','physical_phase_cells'),('role','role_cells')]:
            for c in row[key]:
                tab=model['links'][c['link']];b=c['bin'];allowed=tab['e_m'][b] if kind=='e' else tab['s_m'][b]
                if kind=='role' and not c['source'].startswith('measured_header/'):allowed=None if allowed is None else allowed+tab['e_m'][b]
                value=c['proved_material_upper_m'] if kind=='role' else c['upper_m']
                if allowed is None or value>allowed+1e-10:faults.append(dict(kind=kind,link=c['link'],bin=b,value_m=value,allowed_m=allowed))
        # SV_fast used another acceleration and is diagnostic, not evidence
        # that a .5-rad/s² tracking e applies to the faster controller.
        if row['pool']=='SV_fast':faults=[f for f in faults if f['kind']!='e']
        retro.append(dict(pool=row['pool'],index=row['index'],passed=not faults,violations=faults))
    pool=load(out/'online_pool.json');online=[]
    for r in pool['records']:
        a=model['links'][r['link']]['s_m'][r['bin']]
        online.append(dict(r,allowed_m=a,passed=a is not None and r['upper_m']<=a+1e-10))
    impact=[dict(link=l,d_mm=d,current_vmax_mps=cap_speed(old,l,d/1000),R1_vmax_mps=cap_speed(model,l,d/1000)) for l in model['links'] for d in (20,30,50,100,200)]
    tables=[]
    R0=load(root/STUDY/'612_round17/calibration/R0/v2_all_source_phases/brake_start_envelope.json')
    for l,t in model['links'].items():
        for speed in (0,.01,.02,.04,.06,.08,.1,.13,.18,.25,.3):
            values={}
            for name,table in [('current',old),('R0',R0),('R1',model)]:
                b=int(np.searchsorted(table['speed_upper_mps'],speed));r=table['links'][l]
                values[name]={k:r[k][b] for k in ('e_m','s_m','r_m')}
            # The scalar physical model requires a positive *uniform* Cartesian
            # material deceleration. Independent joint braking does not imply
            # that: rotating/compensating joints can initially speed a point up.
            # Report the controllable lever-norm proxy separately, never claim
            # it is the requested global Cartesian minimum.
            lever=np.array(t['lever_m']);a_proxy=.5*float(lever[lever>0].min());tau=model['guard']['latency_s']
            tables.append(dict(link=l,speed_mps=speed,**values,s_phys_m=None,
                s_phys_unavailable_reason='No proved positive workspace-wide material-point deceleration; independent-joint braking can initially increase a Cartesian point speed.',
                joint_lever_proxy_a_mps2=a_proxy,joint_lever_proxy_tau_s=tau,
                joint_lever_proxy_s_m=speed*tau+speed**2/(2*a_proxy),proxy_is_not_a_global_material_deceleration_bound=True))
    result=dict(sha256=digest(file),validation_passed=assessed['passed'],retrospective=retro,
       retrospective_pass=sum(r['passed'] for r in retro),retrospective_total=len(retro),invalid=invalid,
       online=online,online_pass=sum(r['passed'] for r in online),online_total=len(online),online_missing=pool['unresolved'],
       impact=impact,tables=tables,physical_comparison_complete=False,
       mainline_modified=False,release=False)
    save(out/'report.json',result);print('R1 retrospective',result['retrospective_pass'],'/',len(retro),'online',result['online_pass'],'/',len(online),'invalid',len(invalid),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
