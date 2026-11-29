"""Raise only empirically exceeded G2 bins, preserving all original speed domains."""
import argparse
from collections import defaultdict
from pathlib import Path

from brake_start_trials import read
from calibrate_tracking_envelope import save_json,sha


def adjust(model,rows):
    witnesses=defaultdict(list)
    for r in rows:
        for item in r['overruns']:
            witnesses[item['link'],item['bin']].append((r['raw_control_sha256'],item))
    changes=[]
    for l,tab in model['links'].items():
        for b,s in enumerate(tab['s_m']):
            if s is None:continue
            seen=witnesses[l,b];candidate=s;source=None
            if seen:
                # The required physical stopping displacement is measured on the same
                # source and target as the combined bound. Keep the G1 1.2 multiplier.
                def response(v):
                    return max(v['source_s_to_witness_upper_m'],v['surface_upper_m']-tab['e_m'][b])
                ident,v=max(seen,key=lambda pair:response(pair[1]));candidate=max(s,1.2*response(v))
                source=dict(control_sha256=ident,measured_stopping_response_m=response(v),
                            source_ns=v['source_ns'],material_target_ns=v['target_ns'],source=v['anchor'])
            if b:candidate=max(candidate,tab['s_m'][b-1])
            if candidate>s:
                old_r=tab['r_m'][b];tab['s_m'][b]=candidate;tab['r_m'][b]=model['hard_floor_m']+tab['e_m'][b]+candidate
                changes.append(dict(link=l,bin=b,old_s_m=s,new_s_m=candidate,old_r_m=old_r,new_r_m=tab['r_m'][b],
                                cause='physical_exceedance' if seen else 'monotonic_closure',sources=len(seen),witness=source))
    return changes


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--original',type=Path,required=True);p.add_argument('--study',type=Path,required=True)
    a=p.parse_args();old=read(a.original);d=a.study;rows=[read(f) for f in sorted((d/'material_trials').glob('*.json'))]
    if len(rows)!=227 or any(r['model_sha256']!=sha(a.original) for r in rows):raise ValueError('Incomplete original envelope audit')
    changes=adjust(old,rows)
    if not changes:raise ValueError('No proven need for a new table')
    implicated=sorted({(r['cohort'],r['index']) for r in rows if r['overruns']})
    old.update(version='v4_measured_brake_continuation',i1_physical_refit=dict(original_sha256=sha(a.original),
        enrolled_trials=len(rows),affected_trials=implicated,independent_after_refit=False,
        rule='For each confirmed affected cell only, keep e and τ; s ≥ 1.2 × max(measured stopping upper, measured combined upper − original e). Restore original nondecreasing order. Common speed cap unchanged.',changed_cells=changes))
    new=d/'g2_measured_brake_envelope.json';save_json(new,old)
    save_json(d/'bin_changes.json',dict(source_sha256=sha(a.original),sha256=sha(new),changes=changes,
                   stationary_r_m={l:x['r_m'][0] for l,x in old['links'].items()},trials_participating_in_selection=227,
                   trials_with_measured_violation=implicated))
    print(new,sha(new),len(changes),flush=True)


if __name__=='__main__':main()
