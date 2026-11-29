"""Refine optical IK near supported 20623 views and the high oblique ground-only return."""
import argparse
from pathlib import Path
import numpy as np
from h4_scene import Scene,TARGET
from h4_view_search import inspect,inverse,MODES,REASONS
from h4_certification import Contract
from calibrate_tracking_envelope import save_json
from oracle_exploration import csv_file


def run(scene,seed):
    rng=np.random.default_rng(seed);folder=scene.out/scene.scene
    archive=np.load(folder/'target_views.npz')
    contract=Contract(scene)
    bank=[];indexes=[];labels=[];reason=[];hist=np.zeros((8,3,8),np.int64)
    seeds=[]
    if scene.scene=='height_clutter':
        pos=np.flatnonzero((archive['reason']==0).any(axis=(1,2))&(archive['kinematic_geometry']=='clear'))
        for k in pos:
            q=archive['q'][k]; req=contract.rest(q);u,o=req.blocked(scene.grid)
            if not req.issues and not len(o):seeds.append((len(u)+.1*np.linalg.norm(q-scene.q0),q))
        seeds.sort(key=lambda v:v[0])
    for gen in range(5 if seeds else 2):
        if seeds:
            proposals=[];parent=[]
            # Retain diversity of the smallest blocked sets, including solutions
            # with a different elbow and wrist. Both shrink-to-start and free
            # exploration keep outputs feasible only after full optical retesting.
            retained=[];distances=[]
            for score,pose in sorted(seeds,key=lambda v:v[0]):
                if not retained or min(np.linalg.norm(pose-v) for v in retained)>.10:
                    retained.append(pose);distances.append(score)
                if len(retained)>=12:break
            for n,p in enumerate(retained):
                size=192
                scale=rng.choice([.015,.045,.12,.24,.4],size=(size,1))
                change=rng.normal(size=(size,7))*scale
                lead=rng.integers(0,7,size=size)
                mask=np.arange(7)[None,:]<lead[:,None]
                change[mask]=0.
                shrink=rng.uniform(0.,.22,(size,1))*(rng.random((size,1))<.4)
                proposals.extend(p+change+(scene.q0-p)*shrink)
                parent.extend([n]*size)
            qs=np.clip(proposals,scene.cert.lower,scene.cert.upper);name='positive_endpoint_mutation'
        else:
            qs=np.concatenate([inverse(scene,sid,1536,rng,True,ground_corner=True)[0] for sid in (6,7)])
            parent=[6]*1536+[7]*1536;name='corner_pixel_ground_ik'
        passed=[]
        for offset in range(0,len(qs),96):
            bs,hs=scene.optics.frames(qs[offset:offset+96])
            for j,(b,h) in enumerate(zip(bs,hs)):
                k=j+offset;y,count,_,_,_,_=inspect(scene.optics,b,h,TARGET)
                hist+=count;reason.append(y);labels.append(name+str(gen));indexes.append(parent[k]);bank.append(qs[k])
                if not np.any(y==0):continue
                req=contract.rest(qs[k]);u,o=req.blocked(scene.grid)
                if not req.issues and not len(o):
                    passed.append((len(u)+.1*np.linalg.norm(qs[k]-scene.q0),qs[k]))
        if seeds:seeds.extend(passed)
        print(scene.scene,'refine',gen,len(qs),len(passed),min([p[0] for p in passed],default=None),flush=True)
    why=np.asarray(reason);q=np.asarray(bank)
    np.savez_compressed(folder/'refined_views.npz',q=q,reason=why,source=np.array(labels),parent=np.asarray(indexes),per_ray_counts=hist)
    csv_file(folder/'refined_optical_first_failures.csv',[dict(head=h,mode=mode,reason=reason,head_pose_count=int((why[:,h,m]==r).sum()),
        target_intersecting_pixel_ray_count=int(hist[h,m,r])) for h in range(8) for m,mode in enumerate(MODES)
        for r,reason in enumerate(REASONS)])
    save_json(folder/'refined_search.json',dict(seed=seed,runs=len(q),calibration_used_for_prioritizing=scene.unified.sha256,
             methodology='adaptive observed-clutter candidates by hold blocker count; empty only uses grazing corner pixels and real ground. Each new q is evaluated on all eight heads.',
             positives_before_world_and_map={m:int(np.any(why[:,:,k]==0,axis=1).sum()) for k,m in enumerate(MODES)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--scene',choices=('height_clutter','baseline'),required=True);p.add_argument('--seed',type=int,default=61820624)
    a=p.parse_args();run(Scene(a.workspace,a.scene),a.seed)
