"""Sample actual >=25mm optical witnesses, separating finite evidence from proofs."""
import argparse,ctypes as ct
from collections import Counter
from pathlib import Path
import numpy as np
from audit_mount_envelope import replay
from brake_start_trials import joint_limits
from round17_closure import source_inputs
from round17_protocol import stage,enabled
from round14_bootstrap import packed
from run_round8_regression import STUDY,load,save


def witnesses(root,cell,count=100000):
    enabled('CARE_ROUND17_P2');model,variants,pool=source_inputs(root);dest=stage(root)/'p2/dependency'/str(cell);dest.mkdir(parents=True,exist_ok=True)
    xyz=replay.LO+np.array(np.unravel_index(cell,replay.SHAPE))*replay.RES
    lower,upper=xyz-.025,xyz+.025;pixels=model.opt.pixels;unit=np.column_stack((pixels,np.ones(len(pixels))))
    limits=joint_limits(model.geom);rng=np.random.default_rng(62718805);seeds=[];found=[];attempted=0;blocked={'h':Counter(),'r0':Counter()};unblocked=Counter();invalid=Counter();valid_count=0
    knowns={}
    for mode in ('h','r0'):
        with np.load(root/STUDY/'612_round16/p2/closure/G1'/('P291_'+mode)/'closure.npz') as z:knowns[mode]=z['known'].copy()
    all_free=np.ones(replay.N,np.uint8);all_free[model.mask]=0
    def observe_one(body,head,visual,choices):
        pix=np.ascontiguousarray(pixels[choices]);depth,_,classes=model.opt.rays(visual,head,pix)
        R=body[:,:3,:3].transpose(0,2,1);local=np.empty((len(body),3,4));local[:,:,:3]=R@head[:3,:3];local[:,:,3]=(R@(head[:3,3]-body[:,:3,3])[:,:,None])[:,:,0]
        state=np.zeros(replay.N,np.uint8);no=state.copy();stats=np.zeros(3,np.int32)
        model.lib.closure_guarded_map(np.ascontiguousarray(head[:3]),np.ascontiguousarray(local),model.kinds,model.sizes,len(body),pix,len(depth),depth,classes,all_free,state,no,stats)
        return state[cell]!=2 and (state[cell]==1 or no[cell]!=0)
    while len(found)<count and attempted<2000000:
        n=min(1000,count-len(found)+100);q=rng.uniform(limits[:,0],limits[:,1],(n,7))
        if seeds:
            amount=int(n*.95);centers=np.array(seeds)[rng.integers(len(seeds),size=amount)]
            q[:amount]=np.clip(centers+rng.normal(0,.02,(amount,7)),limits[:,0],limits[:,1])
        visual,heads=model.opt.frames(q);body=model.body(q);visible=[]
        # Only rays crossing the whole25mm chord are cast against real visuals.
        for k in range(n):
            seen=False
            for head in heads[k]:
                direction=unit@head[:3,:3].T
                with np.errstate(divide='ignore',invalid='ignore'):
                    a=(lower-head[:3,3])/direction;b=(upper-head[:3,3])/direction
                    enter=np.maximum(np.minimum(a,b).max(axis=1),.15)
                    leave=np.minimum(np.maximum(a,b).min(axis=1),.75-.025/np.linalg.norm(unit,axis=1))
                choices=np.flatnonzero((leave-enter)*np.linalg.norm(unit,axis=1)>=.025+1e-9)
                if len(choices) and observe_one(body[k],head,visual[k],choices):seen=True;break
            if seen:visible.append(k)
        attempted+=n
        if visible:
            selected=q[visible];hard,reserve,valid=model.requirements(selected);ok=model.opt.self_clear(selected);selected=selected[ok];hard=hard[ok];reserve=reserve[ok];valid=valid[ok]
            for position in selected:
                if len(seeds)<2048:seeds.append(position.copy())
            room=count-len(found);selected=selected[:room];hard=hard[:room];reserve=reserve[:room];valid=valid[:room];found.extend(selected)
            chunks={}
            for mode,bits in (('h',hard),('r0',reserve)):
                missing=bits&~packed(knowns[mode]);unpacked=np.unpackbits(missing.view(np.uint8),axis=1,bitorder='little')[:,:replay.N].astype(bool)
                ids=np.flatnonzero(unpacked.any(axis=0));frequencies=unpacked[:,ids].sum(axis=0)
                blocked[mode].update({int(i):int(c) for i,c in zip(ids,frequencies)});eligible=(valid&(1 if mode=='h' else 2))!=0
                unblocked[mode]+=int((eligible&~unpacked.any(axis=1)).sum());invalid[mode]+=int((~eligible).sum());chunks[mode]=missing
            np.savez_compressed(dest/('chunk_%07d.npz'%len(found)),q=selected,valid=valid,**chunks)
        save(dest/'progress.json',dict(cell=cell,observational_candidates=len(found),attempted=attempted,goal=count,seed_pool=len(seeds)))
        print(cell,'observed',len(found),'attempted',attempted,flush=True)
    coordinates=np.array(found).reshape(-1,7);np.save(dest/'q.npy',coordinates)
    result=dict(cell=cell,center_m=xyz.tolist(),requested_observational_candidates=count,actual_observational_candidates=len(found),attempted=attempted,
        known_source='R16 P291 final maps, separately h/r0; dense-result dependency refresh still required',
        rejection_unknown_frequencies={mode:[dict(cell=i,observational_candidates=c) for i,c in counter.most_common()] for mode,counter in blocked.items()},
        no_unknown_at_pose=dict(unblocked),native_distance_mode_invalid=dict(invalid),unique_observational_candidates=len(np.unique(coordinates,axis=0)),direct_self_dependency_sample_counts={m:c[cell] for m,c in blocked.items()},
        structural_dependency_certificate=False,conclusion='still_uncertain',
        scope='Every kept pose is native-valid and has an actual mesh-cast ray crossing target by>=25mm, with optimistic known near-guard cells. Local jitter around verified witnesses improves count, not global coverage; sampled cycles are not a structural impossibility proof.')
    save(dest/'result.json',result)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--cell',type=int,default=18805);p.add_argument('--count',type=int,default=100000);a=p.parse_args();witnesses(a.workspace,a.cell,a.count)
