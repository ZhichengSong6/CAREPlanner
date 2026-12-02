"""Fresh R19 validation is read-only with respect to the frozen fit and its inputs."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from round19_features import measure
from round19_calibration import NODES,candidate_paths
from round19_protocol import stage,enabled
from run_round8_regression import load,save,digest

def run(root,cohort='independent',workers=2):
    enabled('CARE_ROUND19_CALIBRATION');out=stage(root)/'r1';tablefile,freezefile=candidate_paths(out);freeze=load(freezefile);model=load(tablefile)
    if digest(tablefile)!=freeze['sha256'] or load(out/cohort/'pre_exposure.json')['frozen_sha256']!=freeze['sha256']:raise ValueError('Frozen table changed')
    design=load(out/cohort/'design.json');files=sorted((out/cohort/'trials').glob('*.json'))
    if len(files)!=len(design['rows']) or len(files)<300:raise ValueError('Incomplete fresh cohort')
    with ProcessPoolExecutor(workers) as pool:features=list(pool.map(measure,[(root,'R19_'+cohort,out/cohort,f) for f in files]))
    records=[]
    for feature in features:
        row=dict(index=feature['index'],valid=feature['valid'],violations=[],domain=[])
        if not feature['valid']:row.update(passed=False,error=feature['error']);records.append(row);continue
        for kind,cells in [('e',feature['tracking_cells']),('physical_s',feature['physical_phase_cells']),('I1_role',feature['role_cells'])]:
            for c in cells:
                tab=model['links'][c['link']];b=c['bin'];limit=tab['e_m'][b] if kind=='e' else tab['s_m'][b]
                if kind=='I1_role' and not c['source'].startswith('measured_header/'):limit=None if limit is None else limit+tab['e_m'][b]
                actual=c['proved_material_upper_m'] if kind=='I1_role' else c['upper_m']
                if limit is None or actual>limit+1e-10:row['violations'].append(dict(kind=kind,link=c['link'],bin=b,upper_m=actual,allowed_m=limit,source=c.get('source')))
        for l,roles in feature['role_maxima'].items():
            for role,speed in roles.items():
                if speed>model['links'][l]['max_calibrated_speed_mps']:row['domain'].append(dict(link=l,role=role,speed_mps=speed,cap_mps=model['links'][l]['max_calibrated_speed_mps']))
        wanted=design['rows'][feature['index']];link=wanted['target_link'];v=feature['actual_trigger_speed_mps'][link]
        low,hi=wanted['target_bin_lower_mps'],wanted['target_bin_upper_mps']
        row.update(target_link=link,actual_target_speed_mps=v,target_bin=[low,hi],in_upper20=low+.8*(hi-low)<=v<=hi,
            physical_rest_confirmed=feature['physical_stop']['physical_rest_confirmed'],raw_sha256=feature['raw_npz_sha256'])
        row['passed']=not row['violations'] and not row['domain'] and row['physical_rest_confirmed'];records.append(row)
    coverage=load(out/cohort/'pre_exposure.json')['pose_coverage'];passed=sum(r['passed'] for r in records);band=sum(r.get('in_upper20',False) for r in records)
    report=dict(cohort=cohort,trials=len(records),passed_trials=passed,failed_trials=len(records)-passed,
        upper20_trials=band,upper20_fraction=band/len(records),pose_coverage_rad=coverage,
        frozen_sha256=freeze['sha256'],validation_used_for_fit=False,rows=records,
        passed=passed==len(records) and band>=len(records)/2,
        scope='Every measured1ms source phase plus original I1 roles and independent tracking; enclosures exceeding a bound fail validation and are not relabelled physical counterexamples.')
    save(out/cohort/'assessment.json',report);print('R19 validation',cohort,passed,'/',len(records),'upper20',band,'passed',report['passed'],flush=True);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--cohort',default='independent');p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(a.workspace,a.cohort,a.workers)
