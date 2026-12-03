"""Trace actual R1 construction; alternative branches are never added as causal terms."""
import argparse,itertools,subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache
from round20_protocol import W,stage,R1_SHA
from run_round8_regression import STUDY,load,save,digest

def joint_parts(lever,speed,tau=.071):
    return cached_joint_parts(tuple(lever),float(speed),float(tau))

@lru_cache(maxsize=256)
def cached_joint_parts(lever,speed,tau):
    lever=np.asarray(lever);lever=lever[lever>0];best=None;speed=min(speed,float(lever.sum()*2))
    for mask in itertools.product((0.,2.),repeat=len(lever)):
        u=np.array(mask);used=float(u@lever)
        for j in range(len(lever)):
            v=(speed-used+u[j]*lever[j])/lever[j]
            if -1e-10<=v<=2+1e-10:
                x=u.copy();x[j]=np.clip(v,0,2)
                delay=float((x*tau+.25*tau*tau)@lever)
                brake=float(((x+.5*tau)**2)@lever)
                if best is None or delay+brake>best['sum_m']:
                    best=dict(delay_m=delay,brake_m=brake,sum_m=delay+brake,joint_speed_abs_rad_s=x.tolist())
    if best is None:raise ValueError('Empty feasible joint box')
    return best

def run(root):
    out=stage(root)/'rt';out.mkdir(exist_ok=True);prev=root/STUDY/'612_round19/r1'
    table=W/'src/care_confidence_map/config/brake_start_envelope_r1.json'
    assert digest(table)==R1_SHA
    r1=load(table);nodes=np.array(r1['speed_upper_mps']);tau=r1['guard']['latency_s']
    cells={};physical={};rho=[];valid=invalid=0
    for path in sorted((prev/'features').glob('*/*.json')):
        row=load(path)
        if not row.get('valid'):invalid+=1;continue
        valid+=1
        for c in row['role_cells']:
            key=(c['link'],c['bin']);a=c['observed_material_lower_m'];winner=cells.get(key)
            identity=dict(pool=row['pool'],trial=row['index'],source=c['source'],link=c['link'],bin=c['bin'],
                speed_bin_mps=[0 if c['bin']==0 else float(nodes[c['bin']-1]),float(nodes[c['bin']])],
                observed_material_lower_m=a,conservative_upper_m=c['proved_material_upper_m'],raw_trial_sha256=row['raw_trial_sha256'])
            if winner is None or a>winner['observed_material_lower_m']:cells[key]=identity
            tab=r1['links'][c['link']]
            if c['bin']>=len(nodes) or tab['s_m'][c['bin']] is None:continue
            bound=joint_parts(tab['lever_m'],min(nodes[c['bin']],tab['max_calibrated_speed_mps']),tau)
            rho.append(dict(identity,ratio=a/bound['sum_m'],raw_joint_bound_m=bound['sum_m']))
        for c in row['physical_phase_cells']:
            key=(c['link'],c['bin']);physical[key]=max(physical.get(key,0),c['upper_m'])
    online=[]
    for file in [stage(root)/'r1/online_pool.json',stage(root)/'r1/extra_online_summary.json']:
        if file.exists():
            d=load(file);online.extend(d.get('records',d.get('components',d.get('rows',[]))))
    report=[]
    for link,tab in r1['links'].items():
        for b,node in enumerate(nodes):
            if tab['s_m'][b] is None:continue
            parts=joint_parts(tab['lever_m'],min(node,tab['max_calibrated_speed_mps']),tau)
            maximum=cells.get((link,b));online_rows=[x for x in online if x.get('link')==link and x.get('bin')==b]
            report.append(dict(link=link,node_mps=float(node),effective_upper_mps=min(float(node),tab['max_calibrated_speed_mps']),
                a_measured_sample_max_lower_m=None if maximum is None else maximum['observed_material_lower_m'],
                a_witness=maximum,a_primitive_remaining_path_upper_m=physical.get((link,b)),
                online_max_recorded_upper_m=max((x.get('upper_m',0) for x in online_rows),default=None),
                b_delay_box_m=parts['delay_m'],c_raw_braking_box_m=parts['brake_m'],
                d_historical_216_extra_m=0.,e_other_envelope_and_tracking_m=tab['s_m'][b]-parts['sum_m'],
                R1_s_m=tab['s_m'][b],guard_joint_allocation=parts['joint_speed_abs_rad_s'],
                accounting='s=b+c+d+e; a is an observed comparison branch, not an independent additive causal term'))
    winner=max(rho,key=lambda x:x['ratio'])
    result=dict(R1_sha256=R1_SHA,valid_feature_trials=valid,invalid_feature_trials=invalid,rows=report,
        rho_max_observed_lower=winner,
        rho_scope='Maximum of recorded finite material sample excursion lower / full-bin joint-box upper; exact witness source phase must be refined before claiming a physical global ratio',
        historical_multiplier_applied_in_R1=False,R1_fit_factor=1.25,
        historical_origin_commit=subprocess.check_output(['git','log','--reverse','--format=%h','-S','factors = np.full','--','experiments/online_handoff_612/brake_start_envelope.py'],cwd=W,text=True).splitlines()[0],
        historical_comment='A split used to select a correction no longer provides independent evidence for the revision. Original v2 selects nextafter(1.2*max(internal_holdout/train),inf) if ratio>1.2.',
        R1_uses='maximum of fresh 1.25 empirical physical/role fit, monotone predecessor, near-zero floor, and analytic full-delay joint-box guard plus2e',
        coefficient_216_removal_would_change_R1=False,mainline_modified=False)
    save(out/'decomposition.json',result);print('R20 RT',valid,'trials; rho lower',winner,flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
