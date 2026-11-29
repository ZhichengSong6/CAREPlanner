"""Freeze the empirical I1 gate with a separate out-of-support physical comparison."""
import argparse
from pathlib import Path

from brake_start_trials import read
from calibrate_tracking_envelope import save_json,sha


def publish(d):
    original_file=d/'original_gate.json'
    if not original_file.exists():
        original=read(d/'gate.json')
        if original['fit_uses_these_227']:raise ValueError('Missing initial physical audit')
        save_json(original_file,original)
    if read(original_file)['fit_uses_these_227']:raise ValueError('An initial physical audit is required')
    result=read(d/'corrected/gate.json');replay=read(d/'c616f3empty1_replay.json');table=d/'g2_measured_brake_envelope.json'
    if (result['sha256']!=sha(table) or replay['table_sha256']!=sha(table) or len(replay['records'])!=43
            or result['trial_count']!=227):raise ValueError('Different replay or model identity')
    external=[];roles={}
    for row in result['per_trial']:
        src=d/'corrected'/row['source'];r=read(src);row['source']=str(src.relative_to(d))
        for cell in r['cells']:
            k=cell['source'];old=roles.setdefault(k,dict(count=0,max_certified_excess_m=-1e3))
            old['count']+=cell['sources'];old['max_certified_excess_m']=max(old['max_certified_excess_m'],cell['upper_excess_m'])
        if r['domain']:
            outer=r['outside_domain_enclosures'];safe=bool(outer) and all(c.get('upper_excess_m',1.)<=1e-10 for c in outer)
            external.append(dict(cohort=r['cohort'],index=r['index'],physical= r['domain'],
                  hard_gate='unsupported_speed at lookup; signed active motion must stop, >1.05 cap would additionally be a hardware fault',
                  same_nominal_bin_physical_upper_within_clipped_last_allowance=safe,
                  closest_outer_upper_excess_m=max((c.get('upper_excess_m',1.) for c in outer),default=None)))
    result.update(outside_indices=external,all_227_physical_numeric_enclosures_pass=all(e['same_nominal_bin_physical_upper_within_clipped_last_allowance'] for e in external) and result['all_227_with_in_domain_material_pass'],
              all_covered_nonvetoed_executions=result['all_227_with_in_domain_material_pass'],
              qualified=bool(result['qualified'] and not replay['signed_then_unstartable']),role_counts=roles,
              trial_split={'independent_before_i1_fit':227,'previous_g1_validation':44,'new_h2_holdout':183,'independent_after_i1_fit':0},
              same_state_start_replay='c616f3empty1_replay.json',same_state_start_results=replay['counts'],
              original_table_results='original_gate.json',conservative_outer_check_scope='Two physical trials exceed the original measured domain. Their observed subsequent material paths, bounded from the real ODE trajectory, lie below the last finite nominal bin value. This additional retrospective comparison does not make the speed supported; these states remain refused by the deployed lookup.')
    save_json(d/'gate.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);publish(p.parse_args().directory)
