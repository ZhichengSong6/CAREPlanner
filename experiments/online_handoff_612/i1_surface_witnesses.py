"""Publish the real local material coordinate for each worst original trial violation."""
import argparse
import csv
from pathlib import Path

import numpy as np

from brake_start_trials import MODEL,STUDY,read
from calibrate_tracking_envelope import save_json
from round9_physical_sources import W,Trial,geometry,groups


def export(root):
    d=root/STUDY/'612_round9/i1';folders={c.name:c for c in groups(root,False)};g,solids=geometry(W/MODEL);winners=[];all_rows=[]
    table=read(d/'g2_measured_brake_envelope.json');coupled=[]
    for f in sorted((d/'material_trials').glob('*.json')):
        r=read(f);fixed=read(d/'corrected/material_trials'/f.name);source=folders[r['cohort']]/'trials'/f"{r['index']:04d}.json"
        trial_id=dict(cohort=r['cohort'],index=r['index'],execution_stamp_ns=r['actual_owner_ns'])
        coupled.append(dict(**trial_id,all_roles_in_original_speed_domain=not r['domain'],
                    old_crossing_count=len(r['overruns']),old_possible_count=len(r['uncertain']),
                    new_crossing_count=len(fixed['overruns']),new_possible_count=len(fixed['uncertain']),
                    old_summary='material_trials/'+f.name,corrected_summary='corrected/material_trials/'+f.name))
        if not r['overruns']:continue
        for z in r['overruns']:all_rows.append(dict(**trial_id,**z,corrected_allowance_m=table['links'][z['link']]['r_m'][z['bin']]-.005))
        z=max(r['overruns'],key=lambda a:a['lower_excess_m']);t=Trial(folders[r['cohort']],source);link=z['link']
        i=int(np.searchsorted(t.ns,z['source_ns']));j=int(np.searchsorted(t.ns,z['target_ns']));role=z['anchor']
        q0={'signed':t.sq,'issued':t.prior[:,1:8],'issued_brake':t.issued[:,1:8],'measured_header':t.phy['q']}[role][i]
        q1=t.phy['post_q' if z['target_side']=='post' else 'q'][j]
        p0,p1=g.poses([link],np.vstack((q0,q1)))[link];winner=None
        for number,(points,sagitta) in enumerate(solids[link]):
            origin=points@p0[:3,:3].T+p0[:3,3];end=points@p1[:3,:3].T+p1[:3,3];delta=np.linalg.norm(end-origin,axis=1)
            h=int(np.argmax(delta));exact=float(delta[h]);rec=dict(primitive_index=number,primitive_type=g.geometry_by_link[link][number]['type'],
                     local_vertex_index=h,point_in_link_m=points[h].tolist(),source_cartesian_m=origin[h].tolist(),target_cartesian_m=end[h].tolist(),
                     actual_same_point_distance_m=exact,source_q=q0.tolist(),physical_target_q=q1.tolist())
            if winner is None or exact>winner['actual_same_point_distance_m']:winner=rec
        if abs(winner['actual_same_point_distance_m']-z['surface_lower_m'])>1e-10:raise ValueError('Local material-coordinate witness does not reproduce the replay')
        winners.append(dict(**trial_id,**z,**winner,corrected_allowance_m=table['links'][link]['r_m'][z['bin']]-.005))
    for name,rows in [('original_exceedances.csv',all_rows),('trial_old_vs_new.csv',coupled)]:
        with (d/name).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_json(d/'material_coordinates.json',dict(trials=len(winners),all_confirmed_queries=len(all_rows),worst_per_trial=winners))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);export(p.parse_args().workspace.resolve())
