"""Refine the unique global rho winner without treating an enclosing path sum as a measurement."""
import argparse
from pathlib import Path
import numpy as np
from round20_protocol import stage,W
from round20_rt import joint_parts
from run_round8_regression import STUDY,load,save
from round9_physical_sources import Trial
from j1_brake_holdout import stop_evidence
import audit_g2_material as audit
from round19_calibration import NODES

def run(root):
 f=load(root/STUDY/'612_round19/r1/features/R0_main/0529.json');cohort=Path(f['cohort']);file=cohort/'trials/0529.json';x=Trial(cohort,file);tail,_=stop_evidence(x);table=load(W/'src/care_confidence_map/config/brake_start_envelope_r1.json')
 model=dict(hard_floor_m=.005,links={l:dict(lever_m=t['lever_m'],max_calibrated_speed_mps=t['max_calibrated_speed_mps'],e_m=[0.]*len(NODES),s_m=[100.]*len(NODES),r_m=[100.005]*len(NODES)) for l,t in table['links'].items()})
 raw=joint_parts(table['links']['link4']['lever_m'],.18,table['guard']['latency_s'])['sum_m']
 # The next largest OTHER-trial enclosing ratio is0.7814478764; the existing
 # winner's measured lower0.7837959 already proves which trial contains rho_max.
 model['links']['link4']['s_m'][8]=.78379*raw;model['links']['link4']['r_m'][8]=.005+.78379*raw
 audit.EDGES=NODES;r=audit.audit((cohort,file,model),trial=x,physical_tail=tail)
 witnesses=[w for w in r['overruns']+r['uncertain'] if w['link']=='link4' and w['bin']==8]
 winner=max(witnesses,key=lambda w:w['surface_lower_m']);lower=winner['surface_lower_m']/raw;upper=max(w['surface_upper_m']/raw for w in witnesses)
 result=dict(trial='R0_main/0529',link='link4',source=winner['anchor']+'/'+winner['speed_role'],source_ns=winner['source_ns'],source_reference_stamp_ns=winner['source_reference_stamp_ns'],speed_mps=winner['actual_source_mps'],
  rho_max_material_lower=lower,rho_max_material_upper=upper,raw_joint_box_m=raw,witness=winner,
  other_trial_upper_max=.781447876445631,k_from_entire_proved_interval=1. if 1.15*upper<=1. else None,
  scope='Every native1ms source phase and retained same-material surface trajectory for unique globally winning trial; shape support returns an enclosing interval, so rho is reported as an interval.')
 save(stage(root)/'rt/rho_witness.json',result);print('rho',lower,upper,'k',result['k_from_entire_proved_interval'],winner['actual_source_mps'],winner['source_ns'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
