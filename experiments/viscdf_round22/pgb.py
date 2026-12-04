"""Offline P2 only: corrected reversible graph, B3 r(0), serial witnesses.

The retained geometry/roadmap and native image-rule oracle are reused because
PGb explicitly asks for this P2 comparison. No ray oracle enters a task stack.
"""
import json
import os
from pathlib import Path
import sys
import numpy as np
import yaml
from common import ROOT, OUT, STUDY, sha, save
ARCHIVE=ROOT/'.worktrees/online-planner-612'
sys.path[:0]=[str(ARCHIVE/'scripts'),str(ARCHIVE/'experiments/online_handoff_612')]
import round16_closure as closure
import round17_closure as cached
import round18_path_export as serial
from round18_batch_closure import run as batch
from audit_initial_prior import geometric_memberships
from compute_fixed_mount_mask import distance

LINKS=['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']


def native_prior(model,q,radii):
    # The old diagnostic helper uses+1e-8, whereas F0's
    # visitPrimitiveProximity uses+1e-12. Two boundary cells change at q0.
    from audit_mount_envelope import replay
    poses=model.poses(model.geometry_by_link,q);mask=np.zeros(replay.N,bool)
    for solid in model.primitives:
        transform=poses[solid['link']][0]@solid['origin']
        gap=distance(solid,(replay.COORDS-transform[:3,3])@transform[:3,:3])
        mask|=gap<=radii.get(solid['link'],0.)+1e-12
    return mask


def run():
    tablefile=OUT/'B3/brake_table_B3.json';table=json.loads(tablefile.read_text())
    receipt=json.loads((OUT/'B3/qualification.json').read_text())
    if not receipt['passed'] or receipt['table_sha256']!=sha(tablefile):raise RuntimeError('B3 not qualified')
    folder=OUT/'PGb';folder.mkdir(exist_ok=True)
    # Redirect every generated artifact before constructing the offline model.
    closure.output=lambda root:folder
    cached.stage=lambda root:folder
    serial.stage=lambda root:folder
    model,variants,z=cached.source_inputs(ROOT);pool={k:z[k].copy() for k in z.files};z.close()
    model.r=np.array([0.]+[table['links'][l]['r_m'][0] for l in LINKS])
    requirements=folder/'point_requirements.npz'
    if requirements.exists():
        with np.load(requirements) as data:
            if str(data['B3_sha256'])!=sha(tablefile):raise RuntimeError('Wrong B3 point cache')
            pool['reserve']=data['reserve'].copy();pool['valid']=(pool['valid']&1)|(data['valid']&2)
    else:
        reserve=[];valid=[]
        for start in range(0,len(pool['q']),512):
            h,r,v=model.requirements(pool['q'][start:start+512]);reserve.append(r);valid.append(v)
        pool['reserve']=np.vstack(reserve);v=np.concatenate(valid);pool['valid']=(pool['valid']&1)|(v&2)
        np.savez_compressed(requirements,reserve=pool['reserve'],valid=v,B3_sha256=sha(tablefile))
    small=yaml.safe_load((ROOT/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text())['current_body_prior']['link_inflation_radius']
    big=yaml.safe_load((ROOT/'.runtime_tmp/c621_sources/phase_e/src/care_confidence_map/config/confidence_map_static_box_ray.yaml').read_text())['current_body_prior']['link_inflation_radius']
    edges={'h':{},'r0':{}}
    old=STUDY/'612_round17/p2/edge_cache_h.npz'
    if old.exists():
        with np.load(old) as data:edges['h']={tuple(map(int,k)):(b.copy(),bool(v)) for k,b,v in zip(data['keys'],data['bits'],data['valid'])}
    # r0 edges must be recomputed for B3, never inherited from B0/B1/B2.
    trials=[]
    def one(name,radii):
        prior=native_prior(model.geom,model.q0,radii)|variants['P291']
        save(folder/'priors'/(name+'.json'),dict(radii_m=radii,cells=int(prior.sum()),ids=np.flatnonzero(prior).tolist(),B3_sha256=sha(tablefile)))
        model.out=folder/'p2/uniform_batch';model.out.mkdir(parents=True,exist_ok=True)
        for mode in ('h','r0'):
            batch(model,pool,name,prior,mode,shared_edge_cache=edges[mode])
            serial.run(ROOT,{name:prior},modes=(mode,),source_override=(model,dict(variants),pool),edge_cache_override=edges)
        modes={m:json.loads((folder/'p2/uniform_paths'/(name+'_'+m)/'result.json').read_text()) for m in ('h','r0')}
        result=dict(name=name,radii_m=radii,cells=int(prior.sum()),modes=modes,both=all(x['arrived'] for x in modes.values()))
        trials.append(result);save(folder/'trials.json',trials)
        print('PGb',name,result['cells'],{m:x['arrived'] for m,x in modes.items()},flush=True)
        return result
    radii_table={}
    def row(name,r):radii_table[name]=dict(radii_m=dict(r),cells=int((native_prior(model.geom,model.q0,r)|variants['P291']).sum()))
    native_big=native_prior(model.geom,model.q0,big)|variants['P291']
    if not np.array_equal(native_big,variants['P1227']):raise RuntimeError('Native1e-12 prior does not match retained exact1227 cells')
    save(folder/'native_prior_selfcheck.json',dict(passed=True,cells=int(native_big.sum()),tolerance_m=1e-12,
        geometric_helper_tolerance_m=1e-8,extra_cells_in_old_helper=np.flatnonzero((geometric_memberships(model.geom,model.q0,big)[1]|variants['P291'])&~native_big).tolist()))
    row('291',small);row('1227',big);choices=[]
    for a in (.25,.5,.75,1.):
        r={l:small.get(l,0.)+a*(big.get(l,0.)-small.get(l,0.)) for l in model.geom.geometry_by_link}
        row('alpha'+str(a),r);choices.append(one('B3_alpha'+str(a),r))
    # Historical old-table results are comparisons, never decision authority.
    oldpg=STUDY/'612_round21/pg/old'
    for name,file in [('old765',oldpg/'PG_star.json'),('old798',oldpg/'greedy.json')]:
        if not file.exists():continue
        data=json.loads(file.read_text())
        if isinstance(data,list):
            matches=[r for r in data if r['cells']==798]
            if not matches:continue
            data=matches[0]
        radii_table[name]=dict(radii_m=data['radii_m'],cells=data['cells'],comparison_only=True)
    good=[x for x in choices if x['both']]
    if not good:
        save(folder/'radii_comparison.json',radii_table)
        save(folder/'result.json',dict(PG_star=None,reason='No alpha, including1.0, has both h and B3r0 serial witness',
            scope='Finite corrected reversible PRM; not an impossibility proof',B3_sha256=sha(tablefile)))
        return
    initial=min(good,key=lambda r:r['cells']);runs=[]
    for reverse in (False,True):
        r=dict(initial['radii_m']);steps=[]
        for link in (LINKS[::-1] if reverse else LINKS):
            n=0
            while r[link]>small[link]+1e-10:
                proposal=dict(r);proposal[link]=max(small[link],r[link]-.025)
                trial=one(('reverse_' if reverse else 'forward_')+link+'_'+str(n),proposal)
                steps.append(dict(link=link,radius=proposal[link],passed=trial['both'],cells=trial['cells']))
                if not trial['both']:break
                r=proposal;n+=1
        prior=native_prior(model.geom,model.q0,r)|variants['P291']
        runs.append(dict(reverse=reverse,radii_m=r,cells=int(prior.sum()),ids=np.flatnonzero(prior).tolist(),steps=steps))
        save(folder/'greedy.json',runs)
    best=min(runs,key=lambda r:r['cells']);row('PG_star_B3',best['radii_m']);save(folder/'radii_comparison.json',radii_table)
    save(folder/'result.json',dict(PG_star=best,B3_sha256=sha(tablefile),scope='Coordinate-wise25mm shrink, two orders on declared finite P2 graph'))


if __name__=='__main__':
    os.environ['CARE_ROUND18_P2']='true'
    run()
