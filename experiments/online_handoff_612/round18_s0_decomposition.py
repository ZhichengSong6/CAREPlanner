"""Witness accounting for an empirical bin envelope, not a fictitious v*tau formula."""
import argparse
from pathlib import Path
import numpy as np
from round18_protocol import stage,W
from round9_physical_sources import Trial
from brake_start_trials import MODEL
from brake_start_envelope import geometry
from calibrate_tracking_envelope import displacements
from run_round8_regression import STUDY,load,save

def run(root):
 out=stage(root)/'s0';base=root/STUDY/'612_round17/calibration/R0';model=load(base/'brake_start_envelope.json');g,solids=geometry(W/MODEL);rows=[]
 for record in load(out/'dominant_fitting_roles.json'):
  i=record['trial'];w=record['witness'];b=w['bin'];x=Trial(base/'main',base/'main/trials'/('%04d.json'%i))
  source=w['source_ns'];reference=w['source_reference_stamp_ns'];link=w['link'];ids=np.searchsorted(x.ns,[reference,source])
  if not np.array_equal(x.ns[ids],[reference,source]):raise ValueError('Missing exact source-age physical endpoints')
  poses=g.poses([link],x.phy['q'][ids])[link];age=float(displacements(poses[:1],poses[1:],solids[link])[1][0])
  s=model['links'][link]['s_m'][b]
  if abs(s-1.2*(w['surface_upper_m']-model['links'][link]['e_m'][b]))>1e-9:raise ValueError('Wrong frozen candidate table or non-dominant witness')
  remaining=w['source_s_to_witness_upper_m'];delay=0.
  rows.append(dict(link=link,bin=b,fit_trial=i,speed_mps=w['actual_source_mps'],source_after_trigger_ms=(source-w['trigger_ns'])/1e6,
   source_alignment_age_ms=(source-reference)/1e6,state_age_actual_displacement_upper_mm=age*1000,
   trigger_delay_remaining_mm=delay,physical_deceleration_remaining_upper_mm=remaining*1000,
   algebraic_envelope_remainder_mm=(s-age-delay-remaining)*1000,total_candidate_s_mm=s*1000,
   original_fit_command_origin_upper_mm=w['surface_upper_m']*1000,fit_e_mm=model['links'][link]['e_m'][b]*1000,
   exact_fit_formula='1.2*(command-origin material upper - fitted e), then bin monotonicization',
   caveat='The witness is already braking. Trigger delay before this source is not charged again. Four numbers are reproducible accounting: last term includes1.2 envelope, command-origin alignment/e subtraction and nonadditive whole-solid bounds; it is not an independently measured causal delay.'))
 save(out/'decomposition.json',rows);print(rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
