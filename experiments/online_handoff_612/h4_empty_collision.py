"""Follow every calibrated empty-scene ground-return seed away from nonadjacent collision."""
import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json
from h4_certification import Contract
from h4_scene import Scene,TARGET
from h4_view_search import inspect


def run(scene,seed):
    out=scene.out/scene.scene;c=Contract(scene);rng=np.random.default_rng(seed)
    roots=[]
    for f in ('target_views.npz','refined_views.npz'):
        z=np.load(out/f);idx=np.flatnonzero(np.any(z['reason']==0,axis=(1,2)))
        roots.extend((f+':'+str(i),z['q'][i]) for i in idx)
    qlog=[];whylog=[];sources=[];pentr=[];pairs=[];hist=np.zeros((8,3,8),np.int64)
    for name,root in roots:
        parent=[root]
        for gen in range(6):
            nb=384
            q=np.asarray(parent)[rng.integers(len(parent),size=nb)]
            delta=rng.normal(size=q.shape)*rng.choice([.003,.015,.035,.08,.13,.22],size=(nb,1))
            q=np.clip(q+delta,scene.cert.lower,scene.cert.upper);q[:len(parent)]=parent
            rank=[]
            for j in range(0,len(q),64):
                B,H=scene.optics.frames(q[j:j+64])
                for i,(body,head) in enumerate(zip(B,H),j):
                    why,count,_,_,_,_=inspect(scene.optics,body,head,TARGET);hist+=count
                    pair=np.full(2,-1,np.int32)
                    ds=c.sdf.self_overlap(np.ascontiguousarray(body),scene.cert.kinds,scene.cert.sizes,scene.cert.owners,len(body),pair)
                    if np.any(why==0):
                        issue=scene.cert.check(q[i],body,np.ones(scene.grid.shape,np.uint8),np.zeros((8,2)))
                        property='clear' if issue is None else issue['reason']
                        score=(ds,0 if property=='clear' else 1,-int(np.sum(count[:,:,0])))
                        rank.append((score,q[i]))
                    qlog.append(q[i]);whylog.append(why);sources.append(name);pentr.append(ds);pairs.append(pair)
            rank.sort(key=lambda t:t[0]);parent=[]
            for score,v in rank:
                if not parent or all(np.linalg.norm(v-p)>.015 for p in parent):parent.append(v)
                if len(parent)>=9:break
            if not parent:parent=[root]
            print(name,gen,rank[0][0] if rank else None,flush=True)
    q=np.array(qlog);reason=np.array(whylog);depth=np.array(pentr)
    np.savez_compressed(out/'collision_refined_views.npz',q=q,reason=reason,source=np.array(sources),penetration_m=depth,
                        pair=np.array(pairs),per_ray_counts=hist)
    rows=[]
    for target in (0,1,2):
        idx=np.flatnonzero(np.any(reason[:,:,target]==0,axis=1))
        good=idx[depth[idx]<=1e-9]
        rows.append(dict(positive_external=len(idx),clear_penetration=len(good),
             minimum_self_overlap_m=float(np.min(depth[idx])) if len(idx) else None))
    save_json(out/'collision_refined_search.json',dict(seed=seed,starting_all_positive_branches=len(roots),poses=len(q),
        variants=rows,metric='Largest FCL overlap depth among all nonadjacent convex body pairs. Static certification independently verifies any physically valid positive.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--seed',type=int,default=61820635)
    a=p.parse_args();run(Scene(a.workspace,'baseline'),a.seed)
