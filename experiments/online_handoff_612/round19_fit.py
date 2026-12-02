"""Freeze R19 upper-bin envelope before any fresh holdout is exposed."""
import argparse,copy
from pathlib import Path
import numpy as np
from round19_protocol import stage,enabled
from round19_calibration import NODES
from round18_s0 import current_table
from run_round8_regression import load,save,immutable,digest

def run(root):
    enabled('CARE_ROUND19_CALIBRATION');out=stage(root)/'r1'
    if (out/'freeze.json').exists():return load(out/'brake_start_envelope.json')
    records=[load(p) for p in sorted((out/'features').glob('*/*.json'))]
    main=[r for r in records if r['pool']=='R19_main']
    if len(main)<350:raise ValueError('Complete350 directed stimuli required before fit')
    good=[r for r in records if r['valid']];invalid=[r for r in records if not r['valid']]
    online=load(out/'online_pool.json')['records']
    if sum(r['pool']=='R19_main' for r in good)<300:raise ValueError('Fewer than300 valid new physical trials')
    oldfile,old=current_table(root);model=copy.deepcopy(old);model.update(speed_upper_mps=NODES.tolist(),
        version='round19_dense_upper_bin_v1',validation_used_for_refit=False,independent_validation_used=False,
        training_trials=len(good),lookup='Right-closed upper node; monotone cumulative envelope, advertised maximum truncates final partial bin',
        dense_grid_diagnostic_only=True,source_phase_window_s=.05,fit_factor=1.25,
        near_zero_s_increment_m=.0005,old_table_sha256=digest(oldfile),new_holdouts_used_for_fit=False)
    changes=[]
    for link,tab in model['links'].items():
        e=np.zeros(len(NODES));physical=e.copy();role=e.copy();support={}
        for row in good:
            for k,v in row['role_maxima'][link].items():
                if row['pool']!='SV_fast':support[k]=max(support.get(k,0.),v)
            for c in row['tracking_cells']:
                if c['link']==link and row['pool']!='SV_fast':e[c['bin']]=max(e[c['bin']],c['upper_m'])
            for c in row['physical_phase_cells']:
                if c['link']==link:physical[c['bin']]=max(physical[c['bin']],c['upper_m'])
            for c in row['role_cells']:
                if c['link']!=link:continue
                if c['source'].startswith('measured_header/'):physical[c['bin']]=max(physical[c['bin']],c['proved_material_upper_m'])
                else:role[c['bin']]=max(role[c['bin']],c['proved_material_upper_m'])
        base=old['links'][link];old_e=np.array([v for v in base['e_m'] if v is not None]);minimum_e=float(old_e.max())
        for c in online:
            if c['link']==link and c['bin']<len(NODES):physical[c['bin']]=max(physical[c['bin']],c['upper_m'])
        e=np.maximum.accumulate(np.maximum(1.25*e,minimum_e))
        s=np.maximum.accumulate(np.maximum(1.25*physical,1.25*np.maximum(0.,role-e)))
        s=np.maximum(s,float(base['s_m'][0])+.0005)
        cap=min(support.values())
        for b in range(len(NODES)):
            if b>0 and NODES[b-1]>=cap:e[b]=np.nan;s[b]=np.nan
        def serial(a):return [float(v) if np.isfinite(v) else None for v in a]
        tab.update(e_m=serial(e),s_m=serial(s),r_m=serial(.005+e+s),tau_s=[.10 if np.isfinite(v) else None for v in s],
            max_calibrated_speed_mps=cap,fit_role_maxima_mps=support,
            tracking_source='Current e retained as lower bound; expanded only when slow-setting full-workspace fit evidence requires it. Fast SV e is not fitted to the slow controller.',
            stopping_source='Includes both SV settings conservatively; all I1 origins, all measured1ms source phases through braking, primitive remaining-path upper; no extrapolation beyond cap')
        changes.append(dict(link=link,current_e_m=float(base['e_m'][0]),R1_e0_m=float(e[0]),domain_mps=cap,physical_max_m=serial(physical),command_material_max_m=serial(role)))
    model['dense_fit_changes']=changes
    save(out/'brake_start_envelope.json',model)
    immutable(out/'freeze.json',dict(sha256=digest(out/'brake_start_envelope.json'),fit_trials=len(good),
        invalid_trials=[dict(pool=r['pool'],index=r['index'],error=r['error']) for r in invalid],
        source_feature_hashes={str(p.relative_to(out)):digest(p) for p in sorted((out/'features').glob('*/*.json'))},
        online_pool_sha256=digest(out/'online_pool.json'),online_components=len(online),
        fresh_validation_exposure_count=0,validation_must_follow_freeze=True,
        finite_sample_upper_coverage='Node bins include all fit evidence in the interval and are cumulative-monotone. Fresh upper-band holdout coverage is required, not inferred from interpolation.'))
    print('R1 frozen',len(good),'trials','invalid',len(invalid),digest(out/'brake_start_envelope.json'),flush=True)
    return model

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
