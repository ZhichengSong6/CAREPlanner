"""Record the user-confirmed mask exclusion and the resulting positive-control failure."""
import argparse
from pathlib import Path
import numpy as np
from compute_fixed_mount_mask import distance
from round14_bootstrap import Model,packed
from oracle_path import LINKS
from audit_mount_envelope import replay
from run_round8_regression import STUDY,save


def gate(root):
    out=root/STUDY/'612_round14/p2';model=Model(root,out);variants=model.variants()
    h,r,valid=model.requirements(model.q0)
    rows=[];details=[];poses=model.opt.robot.poses(LINKS[1:],model.q0)
    for name,prior in variants.items():
        known=prior.copy();occ=np.zeros(replay.N,bool)
        for _ in range(15):
            f,o,_=model.observe(model.q0,known.astype(np.uint8));occ|=o;new=(known|f)&~occ&~model.mask
            if np.array_equal(new,known):break
            known=new
        for mode,bits in [('h',h[0]),('r0',r[0])]:
            missing=np.flatnonzero(np.unpackbits((bits&~packed(known)).view(np.uint8),bitorder='little')[:replay.N])
            blocked=missing[model.mask[missing]]
            rows.append(dict(variant=name,distance=mode,prior_cells_after_mask=int(prior.sum()),
                initial_known_cells=int(known.sum()),initial_missing_cells=missing.tolist(),
                masked_missing_cells=blocked.tolist(),can_start=not len(missing),
                arrived=False,iterations=0,roadmap_samples_available=50000,roadmap_expanded=0,
                projected_connected_poses=0,valid_reachability_inference=False,
                reason='positive_control_failed_at_initial_state; full closure withheld'))
            for idx in blocked:
                nearest=[]
                for link in LINKS[1:]:
                    d=min(float(distance(p,(replay.COORDS[idx]-T[:3,3])@T[:3,:3])) for p in model.opt.robot.geometry_by_link[link] for T in [poses[link][0]@p['origin']])
                    nearest.append((d,link))
                d,link=min(nearest);details.append(dict(variant=name,requirement=mode,cell=int(idx),center_m=replay.COORDS[idx].tolist(),link=link,signed_distance_m=d))
    save(out/'initial_gate.json',dict(user_decision='All mask cells remain excluded from K; record failed positive control',
        positive_control_passed=False,rows=rows,masked_blockers=details,
        inference='No conclusion about physical bootstrap reachability under the online map. The required offline initial known-set rule rejects the initial state.',
        cancelled_counterfactual='Previously launched evidence-retaining sensitivity is excluded from all formal conclusions.'))
    print({name:{mode:len(next(r for r in rows if r['variant']==name and r['distance']==mode)['masked_missing_cells']) for mode in ['h','r0']} for name in variants},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();gate(a.workspace)
