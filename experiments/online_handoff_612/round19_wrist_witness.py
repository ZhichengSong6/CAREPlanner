"""Separate the large R0 wrist bin's physical sweep from its fitted multiplier."""
import argparse
from pathlib import Path
import numpy as np
from round9_physical_sources import Trial,W
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from calibrate_tracking_envelope import displacements
from round19_protocol import stage
from run_round8_regression import STUDY,load,save

def run(root):
    base=root/STUDY/'612_round17/calibration/R0';m=load(base/'v2_all_source_phases/brake_start_envelope.json');tab=m['links']['wrist_link1'];b=8
    witness=tab['training_maxima']['s'][b];x=Trial(base/'main',base/'main/trials'/('%04d.json'%witness['trial']))
    g,solids=geometry(W/MODEL);link='wrist_link1';t=x.ns;trigger=x.native['trigger_ns'];brake=x.native['first_brake_ns']
    ia=int(np.searchsorted(t,trigger-50_000_000));it=int(np.searchsorted(t,trigger));ib=int(np.searchsorted(t,brake))
    T=g.poses([link],np.vstack((x.phy['q'],x.phy['post_q'])))[link];a,p=np.split(T,2)
    age=float(displacements(a[ia:ia+1],a[it:it+1],solids[link])[1][0]);delay=float(displacements(a[it:it+1],a[ib:ib+1],solids[link])[1][0])
    future=np.stack((a[ib:],p[ib:]),axis=1).reshape(-1,4,4);decel=float(displacements(np.broadcast_to(a[ib],future.shape),future,solids[link])[1].max())
    s=tab['s_m'][b];r=dict(link=link,bin=b,trial=witness['trial'],trigger_ns=trigger,first_brake_ns=brake,
        fitted_speed_mps=witness['speed'],source_age_ms=50.,trigger_delay_ms=(brake-trigger)/1e6,
        source_age_displacement_mm=age*1000,trigger_delay_displacement_mm=delay*1000,physical_deceleration_mm=decel*1000,
        algebraic_envelope_remainder_mm=(s-age-delay-decel)*1000,candidate_s_mm=s*1000,
        raw_trigger_stop_upper_mm=witness['value']*1000,multiplier=tab['multipliers']['s'],
        multiplier_explains_candidate=abs(s-witness['value']*tab['multipliers']['s'])<1e-10,
        caveat='Four-way reproducible accounting with primitive triangle bounds, not independent causal additive maxima. Multiplier was selected by the historical internal fit split, not by a fresh validation set.')
    save(stage(root)/'r1/wrist_high_bin_decomposition.json',r);print(r);return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
