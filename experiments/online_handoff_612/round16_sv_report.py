"""Expose empirical envelope corrections separately; diagnostic candidates are not validation."""
import argparse
from pathlib import Path
import numpy as np
from run_round8_regression import STUDY,load,save,digest

def run(root):
    out=root/STUDY/'612_round16';oldpath=Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file']);old=load(oldpath);test=load(out/'sv/speed_stops/summary.json');candidate=[];decomposition=[]
    for link,row in old['links'].items():
        i=int(np.searchsorted(old['speed_upper_mps'],.1));s=row['s_m'][i];trigger=row['s_trigger_m'][i];aged=row['s_source_age_50ms_m'][i]
        decomposition.append(dict(link=link,s_m=s,query_mps=.1,lookup_upper_mps=old['speed_upper_mps'][i],
            trigger_to_rest_envelope_m=trigger,source_age_increment_m=max(aged-trigger,0.),
            refit_and_monotone_uplift_m=s-max(trigger,aged),source_age_window_s=.05,
            tau_s=row['tau_s'][i],e_m=row['e_m'][i],r_m=row['r_m'][i],acceleration_limits_rad_s2=[.5]*7,
            additive_state_age_control_tau_parts=None,reason='Joint empirical displacement witnesses do not identify independent additive state/control/tau contributions. Trigger envelope includes response; source-age correction and I1 uplift are exposed without double counting.',remaining_prefix_time_used=False))
        for setting in ('slow','fast'):
            entries=[r for r in test['table'] if r['setting']==setting and r['link']==link];entries.sort(key=lambda r:r['target_speed_mps']);e=float(row['e_m'][0]);s=float(row['s_m'][0]);points=[dict(speed_mps=0.,e_m=e,s_m=s,r_m=.005+e+s,source='Original approved stationary row, not newly calibrated by these cruise-stop tests')]
            for entry in entries:
                if entry['usable']<10:raise ValueError('Uncovered SV speed target')
                e=max(e,1.2*entry['max_tracking_m']);s=max(s,1.2*entry['max_source_age_stop_m'])
                points.append(dict(speed_mps=entry['target_speed_mps'],e_m=e,s_m=s,r_m=.005+e+s,
                    samples=entry['usable'],source='1.2x prospective cruise-stop maxima including prior50ms observed sources; monotone closure, no independent validation',max_actual_trigger_stop_m=entry['max_stop_m']))
            candidate.append(dict(link=link,setting=setting,points=points))
    save(out/'sv/candidate_tables.json',dict(candidates=candidate,independent_validation=False,deployed=False,
        scope='Descriptive SV cruise-stop candidates only. Do not substitute for R G1/I1/J1 start/early-stop coverage or its failed holdout. Sparse target-speed bands do not certify all intermediate continuous speeds.',old_table_sha256=digest(oldpath)))
    save(out/'sv/decomposition.json',dict(rows=decomposition,old_table_sha256=digest(oldpath),scope='Sequential bookkeeping decomposition, not an identified additive physical brake model'))
    print('diagnostic candidates',len(candidate),'decomposition',len(decomposition),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
