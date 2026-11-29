"""Publish coverage, stationary endpoint and independent scores for the offline two-axis table."""
import argparse
import bisect
import csv
from pathlib import Path

from brake_start_trials import EDGES,STUDY,read
from calibrate_tracking_envelope import save_json,sha


def report(root):
    base=root/STUDY;d=base/'612_round9/i5';model=read(d/'measured_reference_envelope.json');modelsha=sha(d/'measured_reference_envelope.json')
    if modelsha!=read(d/'freeze.json')['inputs']['model_sha256']:raise ValueError('Different reported and frozen table')
    goal_file=base/'612_round8/h2/capabilities.json';clearance=read(goal_file)['original_goal_best_side_plate_distance_m']
    flat=[]
    for link,row in model['links'].items():
        for m,cm in enumerate(row['cells']):
            for f,c in enumerate(cm):
                flat.append(dict(link=link,measured_bin=m,reference_bin=f,measured_upper_mps=float(EDGES[m]),
                                 reference_upper_mps=float(EDGES[f]),common_domain_cap_mps=row['max_calibrated_speed_mps'],
                                 empirical_both_axes=c is not None,**{k:(None if c is None else c[k]) for k in
                                         ('e_m','s_m','r_m','tau_s','tracking_samples','stopping_samples','tracking_trials','stopping_trials')}))
    with (d/'measured_reference_cells.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    stages={};status=[]
    for stage in ('validate','prospective'):
        src=d/(stage+'_material.json')
        if not src.exists():stages[stage]=None;continue
        result=read(src);cmp=read(d/(stage+'_components.json'))
        if result['model_sha256']!=modelsha or cmp['model_sha256']!=modelsha:raise ValueError('Mismatched independent data')
        cr={(r['cohort'],r['index']):r for r in cmp['rows']}
        for r in result['rows']:
            c=cr[r['cohort'],r['index']];status.append(dict(stage=stage,cohort=r['cohort'],trial=r['index'],
                material_sources=r['queries'],material_witness_count=len(r['exceedances']),material_unresolved=len(r['unresolved']),
                component_bounds_exceeded=len(c['component_exceedances']),unsupported_observed_cells=len(c['missing_cells']),
                cap_vetoes=len(c['outside_common_cap']),true_planned_hold=r['completed_planned_hold'],
                raw_control_sha256=r['raw_control_sha256']))
        stages[stage]={k:v for k,v in result.items() if k!='rows'}
        exact=d/(stage+'_component_witnesses.json')
        if exact.exists():
            details=read(exact)
            if details['model_sha256']!=modelsha or details['parent_summary_sha256']!=sha(d/(stage+'_components.json')):
                raise ValueError('Component witnesses come from a different model or physical result')
            witnesses=details['witnesses'];confirmed={};unresolved={}
            for target,state in ((confirmed,'confirmed'),(unresolved,'unresolved')):
                for v in witnesses:
                    if v['verdict']==state:target.setdefault(v['metric'],set()).add((v['cohort'],v['index']))
            stages[stage]['confirmed_component_trials']={k:len(v) for k,v in confirmed.items()}
            stages[stage]['unresolved_component_trials']={k:len(v) for k,v in unresolved.items()}
            stages[stage]['all_independent_trials_pass']=not (confirmed or unresolved or result['material_exceeding_trials']
                  or result['possible_only_trials'] or result['unsupported_material_trials'] or result['cap_vetoed_trials']
                  or cmp['unsupported_trials'] or cmp['outside_support_trials'] or (stage=='prospective' and result['complete_planned_holds']<100))
    if status:
        with (d/'physical_validation.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(status[0]));w.writeheader();w.writerows(status)
    wrist=model['links']['wrist_link3']['cells'][0][0]
    in_cap=sum((bisect.bisect_left(EDGES,r['max_calibrated_speed_mps'])+1)**2 for r in model['links'].values())
    supported=sum(r['empirical_both_axes'] for r in flat)
    summary=dict(model_sha256=modelsha,offline_only=True,supported_pairs=supported,cartesian_cells=len(flat),
        cartesian_cells_within_clipped_common_support=in_cap,unobserved_pairs_inside_speed_caps=in_cap-supported,
        measured_reference_zero={l:r['cells'][0][0] for l,r in model['links'].items()},
        goal_wrist_link='wrist_link3',goal_maximum_side_plate_clearance_m=clearance,clearance_source=str(goal_file),
        endpoint_zero_pair_radius_m=wrist['r_m'],endpoint_static_surplus_m=clearance-wrist['r_m'],
        endpoint_scope='Scalar wrist/side-plate condition at the best position/orientation within original tolerance. The complete route and the measured-speed uncertainty during motion are separate I4 checks.',
        phases=stages,D2_pass=all(stages[s] and stages[s]['all_independent_trials_pass'] for s in stages),
        split_note='The 183 earlier trials were not used for this fit; their original phase failures were already known. Only the new registered planned-stop cohort has not been observed previously.')
    save_json(d/'paired_results.json',summary);print({k:v for k,v in summary.items() if k not in ('measured_reference_zero','phases','endpoint_scope','split_note')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);report(p.parse_args().workspace.resolve())
