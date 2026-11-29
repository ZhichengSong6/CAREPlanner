"""Resolve crossing upper bounds with true material witnesses on increasingly fine cylinder rims."""
import argparse
from pathlib import Path

import numpy as np

from brake_start_trials import MODEL,STUDY,read
from calibrate_tracking_envelope import displacements,primitive_samples,save_json,sha
from round9_physical_sources import W,Trial,geometry,groups


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--prospective',action='store_true')
    a=p.parse_args();root=a.workspace.resolve();d=root/STUDY/'612_round9/i5';stage='prospective' if a.prospective else 'validate';src=d/(stage+'_components.json')
    records=read(src);folders={p.name:p for p in (groups(root,False)[:2] if not a.prospective else [d/'prospective_planned_hold'])};g,_=geometry(W/MODEL);details=[]
    for r in records['rows']:
        if not r['component_exceedances']:continue
        c=folders[r['cohort']];x=Trial(c,c/'trials'/f"{r['index']:04d}.json")
        for v in r['component_exceedances']:
            l=v['cell'].split('/')[0];i=int(x.ns.searchsorted(v['source_ns']));cut=x.ns[i:]
            if x.ns[i]!=v['source_ns']:raise ValueError('Real material source not recorded')
            if v['metric']=='e':
                q0={'signed':x.sq,'issued':x.prior[:,1:8],'brake':x.issued[:,1:8]}[v['role']][i]
                qs=x.phy['q'][i:i+1];cut=cut[:1]
            else:
                q0=x.phy['q'][i];qs=np.stack((x.phy['q'][i:],x.phy['post_q'][i:]),1).reshape(-1,7)
            allposes=g.poses([l],np.vstack((q0,qs)))[l];orig=np.broadcast_to(allposes[0],allposes[1:].shape)
            for density in (32,128,512,2048):
                solids=[primitive_samples(s,density) for s in g.geometry_by_link[l]]
                lo,hi=displacements(orig,allposes[1:],solids);h=int(np.argmax(lo));lower=float(lo[h]);upper=float(np.max(hi))
                if lower>v['allowance_m']+1e-10 or upper<=v['allowance_m']+1e-10:break
            verdict='confirmed' if lower>v['allowance_m']+1e-10 else 'proved_inside' if upper<=v['allowance_m']+1e-10 else 'unresolved'
            details.append(dict(cohort=c.name,index=r['index'],native_owner=x.owner,source_ns=v['source_ns'],cell=v['cell'],metric=v['metric'],
                role=v['role'],lower_m=lower,upper_m=upper,allowance_m=v['allowance_m'],material_lower_excess_m=lower-v['allowance_m'],verdict=verdict,
                target_ns=int(cut[h//2] if v['metric']=='s' else cut[0]),target_side=('pre','post')[h%2] if v['metric']=='s' else 'pre',
                rim_samples=density,source_measured_velocity_mps=v['measured_mps'],source_reference_velocity_mps=v['reference_mps']))
    save_json(d/(stage+'_component_witnesses.json'),dict(model_sha256=records['model_sha256'],parent_summary_sha256=sha(src),witnesses=details));print(details,flush=True)


if __name__=='__main__':main()
